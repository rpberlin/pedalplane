"""Bounded mixed discrete/continuous thrust search with a shaft-power RPM solve.

This is a budgeted local/pattern search, not a proof of global optimality.
Only quality-approved FlexFoil fits can enter the airfoil library.
"""
from dataclasses import dataclass
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from propeller_layout import Propeller

DAE_AIRFOILS = tuple(f'dae{i}1.dat' for i in range(1, 6))


class InfeasibleDesign(ValueError):
    pass


@dataclass(frozen=True)
class AirfoilFit:
    name: str
    parameters: dict
    re_range: tuple
    cl_range: tuple
    diagnostics: dict


def load_library(path):
    data = json.loads(Path(path).read_text())
    if not data.get('complete', False):
        raise ValueError('Airfoil library build is incomplete; rebuild it before optimizing.')
    import hashlib
    import importlib.metadata
    from flexfoil_wrapper import AIRFOIL_DB
    if data['flexfoil_version'] != importlib.metadata.version('flexfoil'):
        raise ValueError('FlexFoil version changed; rebuild the fit library.')
    for name, digest in data['geometry_sha256'].items():
        if hashlib.sha256((AIRFOIL_DB/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Airfoil geometry changed for {name}; rebuild the fit library.')
    fits = []
    for entry in data['fits']:
        if entry['name'] not in DAE_AIRFOILS or entry['diagnostics'].get('warnings'):
            raise ValueError('Library must contain only quality-approved DAE fits.')
        fits.append(AirfoilFit(entry['name'], entry['parameters'], tuple(entry['re_range']),
                               tuple(entry['cl_range']), entry['diagnostics']))
    if not fits:
        raise ValueError('No accepted fits in the library; inspect rejected fits before optimizing.')
    return fits


def prepare_library(output, airfoils=DAE_AIRFOILS,
                    reynolds=(5e4,1e5,2e5,4e5,8e5,1.6e6), progress=print):
    """Solve each polar once; test operating windows without rerunning FlexFoil.

    Reuse the saved JSON explicitly on subsequent optimizer runs. Its provenance
    includes geometry hashes, solver version, settings, accepted/rejected fits.
    """
    import hashlib
    import importlib.metadata
    from flexfoil_wrapper import AIRFOIL_DB, sweep_aoa_re, fit_qprop_polars
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    re_values = sorted(set(float(r) for r in reynolds))
    if len(re_values) < 3 or min(re_values) <= 0:
        raise ValueError('Library needs >=3 positive Reynolds numbers.')
    if not set(airfoils).issubset(DAE_AIRFOILS):
        raise ValueError('Only DAE11,21,31,41,51 are supported.')
    report = dict(flexfoil_version=importlib.metadata.version('flexfoil'), n_panels=160,
                  Mach=0, Ncrit=9, max_iter=200, alpha_step_deg=.5, complete=False,
                  alpha_range=[-4,10], fits=[], rejected=[], geometry_sha256={})
    windows = [((-1,8),(0,6)), ((-2,6),(0,4)), ((0,8),(1,5)),
               ((1,9),(2,6)), ((2,10),(3,7)), ((-4,6),(-1,4))]
    for name in airfoils:
        progress(f'FlexFoil library: {name}, {len(re_values)*29} independent solves')
        report['geometry_sha256'][name] = hashlib.sha256((AIRFOIL_DB/name).read_bytes()).hexdigest()
        polar = sweep_aoa_re(name, re_values, np.arange(-4,10.01,.5), max_iter=200)
        polar.to_csv(output.with_name(output.stem+'_'+Path(name).stem+'.csv'), index=False)
        for i in range(1,len(re_values)-1):
            selected = re_values[i-1:i+2]
            subset = polar[polar.Re.isin(selected)]
            accepted = []
            errors = []
            for drag_window, lift_window in windows:
                try:
                    p,d = fit_qprop_polars(subset, re_values[i], drag_window, lift_window)
                    accepted.append(dict(name=name,parameters=p,diagnostics=d,
                                         re_range=[selected[0],selected[-1]], cl_range=d['common_cl_range']))
                except ValueError as exc:
                    errors.append(str(exc))
            if accepted:
                # Prefer the broadest CL coverage among quality-approved windows.
                report['fits'].append(max(accepted,key=lambda e: e['cl_range'][1]-e['cl_range'][0]))
            else:
                report['rejected'].append(dict(name=name,Re_ref=re_values[i],reasons=errors))
        output.write_text(json.dumps(report,indent=2)+'\n')
    report['complete'] = True
    output.write_text(json.dumps(report,indent=2)+'\n')
    return load_library(output)


def solve_shaft_rpm(propeller, power_W, velocity_m_s, rpm_bounds=(30.,3000.),
                    power_rtol=.002, evaluate=None):
    """Find every bracketed positive-power root on a log RPM scan; keep best thrust.

    Never interpolate across a failed QPROP call. Rounded QPROP torque output
    makes a final independent power-error check essential. Positive dP/dRPM is
    required (stable equilibrium under a constant-power shaft input).
    """
    low, high = rpm_bounds
    if not np.isfinite([power_W,velocity_m_s,low,high,power_rtol]).all() or power_W <= 0 or velocity_m_s < 0 or not 0 < low < high or not 0 < power_rtol < .1:
        raise ValueError('Invalid power, velocity, RPM bounds, or power tolerance.')
    evaluate = evaluate or (lambda rpm: propeller.evaluate_qprop(rpm=rpm,U_axial=velocity_m_s,retain_stdout=True))
    cache = {}
    def point(rpm):
        key = float(rpm)
        if key not in cache:
            result = evaluate(key)
            if not np.isfinite([result.T_N,result.Q_Nm,result.P_shaft_W]).all():
                raise InfeasibleDesign('Non-finite QPROP result.')
            text = result.stdout.lower()
            if any(word in text for word in ['convergence failed','not converged','nan','iteration limit']):
                raise InfeasibleDesign('QPROP reported a convergence failure.')
            cache[key] = result
        return cache[key]
    def residual(rpm):
        return point(rpm).P_shaft_W-power_W
    previous = None
    brackets = []
    for rpm in np.geomspace(low,high,16):
        try:
            value = residual(rpm)
        except (ValueError,RuntimeError,TimeoutError,subprocess.TimeoutExpired):
            previous = None
            continue
        if previous is not None and previous[1] <= 0 <= value:
            brackets.append((previous[0],rpm))
        previous = (rpm,value)
    feasible = []
    for a,b in brackets:
        try:
            rpm = brentq(residual,a,b,xtol=1e-5,rtol=1e-9,maxiter=60)
            result = point(rpm)
            slope = (point(min(high,rpm*1.001)).P_shaft_W-point(max(low,rpm*.999)).P_shaft_W)
            if abs(result.P_shaft_W-power_W) <= power_rtol*power_W and result.T_N > 0 and slope > 0:
                feasible.append(result)
        except (ValueError,RuntimeError,TimeoutError,subprocess.TimeoutExpired):
            continue
    if not feasible:
        raise InfeasibleDesign('No stable positive-thrust shaft-power root within RPM bounds.')
    return max(feasible,key=lambda r:r.T_N)


@dataclass
class OptimizerSettings:
    diameter_m: float
    hub_diameter_m: float
    power_W: float
    velocity_m_s: float
    n_profiles: int = 5
    n_blades: int = 2
    chord_bounds_m: tuple = (.04,.30)
    twist_bounds_deg: tuple = (0.,80.)
    rpm_bounds: tuple = (30.,3000.)
    max_evaluations: int = 200
    seed: int = 1
    power_rtol: float = .002
    max_mach: float = .3

    def validate(self):
        values = [self.diameter_m,self.hub_diameter_m,self.power_W,self.velocity_m_s,
                  *self.chord_bounds_m,*self.twist_bounds_deg,*self.rpm_bounds,self.max_mach]
        if not np.isfinite(values).all() or not 0 <= self.hub_diameter_m < self.diameter_m or self.power_W <= 0 or self.velocity_m_s < 0:
            raise ValueError('Require positive diameter/power, 0<=hub<diameter, and nonnegative velocity.')
        if (not isinstance(self.n_profiles, int) or not isinstance(self.n_blades, int)
                or not isinstance(self.max_evaluations, int) or not 2 <= self.n_profiles <= 81
                or self.n_blades < 1 or self.max_evaluations < 1):
            raise ValueError('Require 2..81 profiles, >=1 blades, >=1 evaluations.')
        if not 0 < self.chord_bounds_m[0] < self.chord_bounds_m[1] or not -89 <= self.twist_bounds_deg[0] < self.twist_bounds_deg[1] <= 89:
            raise ValueError('Invalid chord or twist bounds.')
        if not 0 < self.rpm_bounds[0] < self.rpm_bounds[1] or not 0 < self.max_mach <= .7:
            raise ValueError('Invalid RPM bounds or Mach limit.')
        if not 0 < self.power_rtol < .1:
            raise ValueError('Invalid power tolerance.')


class ThrustOptimizer:
    def __init__(self, settings, library, evaluator=None):
        settings.validate()
        self.settings = settings
        self.library = list(library)
        self.names = sorted({f.name for f in self.library})
        if any(f.diagnostics.get('warnings') or not np.isfinite(list(f.parameters.values())).all()
               or not 0 < f.re_range[0] < f.re_range[1] or not f.cl_range[0] < f.cl_range[1]
               for f in self.library):
            raise ValueError('Library has unapproved or invalid aerodynamic fits.')
        if not self.names or not set(self.names).issubset(DAE_AIRFOILS):
            raise ValueError('Need accepted DAE airfoil fits.')
        # QPROP rejects r=0 and r=R. Last node is just inside the physical tip.
        radius = settings.diameter_m/2
        start = max(settings.hub_diameter_m/2,radius*.001)
        end = radius*.999
        if start >= end:
            raise ValueError('Hub leaves no usable blade span.')
        self.radii = np.linspace(start,end,settings.n_profiles)
        self.evaluator = evaluator
        self.history = []
        self.best = None
        self._cache = {}

    def _select_fit(self,name,re,initial=False):
        choices = [f for f in self.library if f.name==name and f.re_range[0] <= re <= f.re_range[1]]
        if not choices and initial:
            choices = [f for f in self.library if f.name==name]
        if not choices:
            raise InfeasibleDesign(f'No approved {name} fit covers Re={re:.0f}.')
        return min(choices,key=lambda f:abs(np.log(re/f.parameters['Re_ref'])))

    def _evaluate(self,chords,twists,names):
        s = self.settings
        # Initial Reynolds estimate only; actual QPROP radial Re refines the choice.
        rpm_guess = np.sqrt(s.rpm_bounds[0]*s.rpm_bounds[1])
        re = 1.225*np.hypot(s.velocity_m_s,2*np.pi*rpm_guess/60*self.radii)*chords/1.78e-5
        previous = None
        for iteration in range(5):
            fits = [self._select_fit(name,value,initial=(iteration==0)) for name,value in zip(names,re)]
            ids = tuple((f.name,f.parameters['Re_ref']) for f in fits)
            prop = Propeller(s.diameter_m,s.hub_diameter_m,float(np.mean(chords)),s.n_blades)
            for r,c,b,f in zip(self.radii,chords,twists,fits):
                prop.add_section(r_m=r,chord_m=c,beta_deg=b,af_fit=f.parameters,airfoil_name=f.name)
            if self.evaluator:
                result = self.evaluator(prop,s)
            else:
                result = solve_shaft_rpm(prop,s.power_W,s.velocity_m_s,s.rpm_bounds,s.power_rtol)
            radial = result.radial
            radii = np.asarray(radial['radius'])
            actual_re = np.asarray(radial['Re'])
            if len(radii)<2 or np.any(np.diff(radii)<=0) or len(actual_re)!=len(radii):
                raise InfeasibleDesign('Invalid radial coordinate or Reynolds data.')
            new_re = np.interp(self.radii,radii,actual_re)
            new_ids = tuple((f.name,f.parameters['Re_ref']) for f in
                            [self._select_fit(name,value) for name,value in zip(names,new_re)])
            if new_ids == ids:
                break
            if new_ids == previous:
                raise InfeasibleDesign('Reynolds fit selection cycled.')
            previous, re = ids,new_re
        else:
            raise InfeasibleDesign('Reynolds fit selection did not converge.')
        # QPROP uses spline interpolation, which can overshoot station bounds.
        for field,bounds,tolerance in [('chord',s.chord_bounds_m,1e-4),
                                        ('beta',s.twist_bounds_deg,.002)]:
            if field in radial:
                values=np.asarray(radial[field])
                if (not np.isfinite(values).all() or np.min(values)<bounds[0]-tolerance
                        or np.max(values)>bounds[1]+tolerance):
                    raise InfeasibleDesign('Interpolated radial geometry leaves chord/twist bounds.')
        cl = np.asarray(radial['Cl'])
        mach = np.asarray(radial['Mach'])
        if len(cl)!=len(radii) or len(mach)!=len(radii):
            raise InfeasibleDesign('Incomplete radial aerodynamic data.')
        if not np.isfinite(np.r_[radii,actual_re,cl,mach]).all() or np.max(mach) > s.max_mach:
            raise InfeasibleDesign('Invalid radial data or Mach limit exceeded.')
        # QPROP interpolates station polars; require each surrounding fit to
        # support the radial operating point, avoiding hidden extrapolation.
        for r,re_value,cl_value in zip(radii,actual_re,cl):
            j = int(np.clip(np.searchsorted(self.radii,r),1,len(fits)-1))
            for fit in fits[j-1:j+1]:
                if not fit.re_range[0] <= re_value <= fit.re_range[1] or not fit.cl_range[0] <= cl_value <= fit.cl_range[1]:
                    raise InfeasibleDesign('Radial operating point leaves the approved Re/CL fit envelope.')
        return dict(thrust_N=result.T_N,rpm=result.rpm,shaft_power_W=result.P_shaft_W,
                    power_error_W=result.P_shaft_W-s.power_W,torque_Nm=result.Q_Nm,
                    radial=radial,prop_text=prop.to_qprop_prop_text(),
                    profiles=[dict(radius_m=float(r),chord_m=float(c),twist_deg=float(b),airfoil=name,
                                   fit_reference_re=f.parameters['Re_ref'])
                              for r,c,b,name,f in zip(self.radii,chords,twists,names,fits)])

    def score(self,chords,twists,indices):
        s = self.settings
        names = [self.names[int(i)] for i in indices]
        key = tuple(np.round(np.r_[chords,twists,indices],8))
        if key in self._cache:
            return self._cache[key]
        if len(self.history) >= s.max_evaluations:
            return -np.inf
        try:
            result = self._evaluate(np.asarray(chords),np.asarray(twists),names)
            score = result['thrust_N']
            if self.best is None or score > self.best['thrust_N']:
                self.best = result
            row = dict(evaluation=len(self.history)+1,thrust_N=score,rpm=result['rpm'],valid=True)
        except (ValueError,RuntimeError,TimeoutError,subprocess.TimeoutExpired) as exc:
            score = -np.inf
            row = dict(evaluation=len(self.history)+1,valid=False,error=str(exc))
        row.update(chords_m=np.asarray(chords).tolist(),twists_deg=np.asarray(twists).tolist(),airfoils=names)
        self.history.append(row)
        self._cache[key] = score
        return score

    def optimize(self,progress=print):
        s = self.settings
        rng = np.random.default_rng(s.seed)
        n = s.n_profiles
        lower,upper = s.chord_bounds_m
        blo,bhi = s.twist_bounds_deg
        best_score = -np.inf
        state = None
        # Multiple seeds explore feasibility before local chord/twist/airfoil search.
        for i in range(min(max(12,len(self.names)*3),max(1,s.max_evaluations//3))):
            chord = np.full(n,lower+(upper-lower)*(.25+.25*(i%3)))
            rpm = np.sqrt(s.rpm_bounds[0]*s.rpm_bounds[1])*(.6+.4*(i%3))
            twist = np.clip(np.rad2deg(np.arctan2(s.velocity_m_s,2*np.pi*rpm/60*self.radii))+4+3*(i//len(self.names)),blo,bhi)
            indices = np.full(n,i%len(self.names),dtype=int)
            score = self.score(chord,twist,indices)
            if score > best_score:
                best_score,state = score,(chord.copy(),twist.copy(),indices.copy())
        while state is None and len(self.history) < min(s.max_evaluations//2,60):
            chord = rng.uniform(lower,upper,n)
            twist = rng.uniform(blo,bhi,n)
            indices = rng.integers(len(self.names),size=n)
            score = self.score(chord,twist,indices)
            if score > best_score:
                best_score,state=score,(chord,twist,indices)
        if state is None:
            raise InfeasibleDesign('No feasible seed. Inspect history; expand approved fit coverage or revise geometry/RPM bounds.')
        initial = self.best.copy()
        chord_step,twist_step=(upper-lower)*.2,(bhi-blo)*.1
        rounds=0
        while len(self.history)<s.max_evaluations and (chord_step>.001 or twist_step>.1):
            improved=False
            for j in rng.permutation(n):
                candidates=[]
                for delta in [-chord_step,chord_step]:
                    c,b,a=[v.copy() for v in state]; c[j]=np.clip(c[j]+delta,lower,upper); candidates.append((c,b,a))
                for delta in [-twist_step,twist_step]:
                    c,b,a=[v.copy() for v in state]; b[j]=np.clip(b[j]+delta,blo,bhi); candidates.append((c,b,a))
                for airfoil in range(len(self.names)):
                    if airfoil!=state[2][j]:
                        c,b,a=[v.copy() for v in state]; a[j]=airfoil; candidates.append((c,b,a))
                for candidate in candidates:
                    score=self.score(*candidate)
                    if score > best_score+1e-8:
                        best_score,state,improved=score,candidate,True
            rounds+=1
            progress(f'Round {rounds}: best thrust {best_score:.4f} N, {len(self.history)} designs evaluated')
            if not improved:
                chord_step*=.5; twist_step*=.5
        return dict(best=self.best,initial=initial,history=self.history,
                    termination='evaluation_budget' if len(self.history)>=s.max_evaluations else 'step_tolerance',
                    evaluated_designs=len(self.history),available_airfoils=self.names,
                    unavailable_airfoils=sorted(set(DAE_AIRFOILS)-set(self.names)),
                    method='multi-seed mixed coordinate pattern search; no global-optimum guarantee')
