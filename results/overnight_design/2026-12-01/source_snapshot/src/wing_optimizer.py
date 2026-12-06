"""Maximize supported wing lift at a fixed aerodynamic drag-power budget.

Span, section locations, C/5 offsets and left/right wing symmetry stay
fixed. Root twist fixes the incidence reference; aircraft incidence is searched
alongside other section twists, all chords, and discrete DAE airfoil choices.
"""
from dataclasses import dataclass
import copy
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from propeller_optimizer import DAE_AIRFOILS
from wing_layout import Wing, WingSection
from wing_aerodynamics import solve_wing


class InfeasibleWing(ValueError):
    pass


def wing_definition(wing):
    return dict(schema_version=1,span_m=wing.span,alignment_fraction=.2,
                sections=[dict(span_fraction=s.span_frac,chord_m=s.chord_frac*wing.root_chord,
                               twist_deg=s.twist_deg,airfoil=s.airfoil_file.name,offset_xz_m=list(s.offset))
                          for s in wing.sections])


def wing_from_definition(definition):
    if definition.get('alignment_fraction') != .2 or definition.get('schema_version') != 1:
        raise ValueError('Require wing schema version 1 and C/5 alignment.')
    sections=definition['sections']
    wing=Wing(definition['span_m'],sections[0]['chord_m'])
    for section in sections:
        if section['airfoil'] not in DAE_AIRFOILS:
            raise ValueError('Only DAE family airfoils are supported.')
        wing.add_section(WingSection(section['airfoil'],section['span_fraction'],
                                     section['chord_m']/wing.root_chord,section['twist_deg'],
                                     tuple(section['offset_xz_m'])))
    return wing


def insert_wing_profiles(definition,fractions):
    """Insert interpolated stations without relocating any existing section."""
    result=copy.deepcopy(definition)
    original=definition['sections']
    eta=np.asarray([s['span_fraction'] for s in original])
    for value in sorted(set(float(v) for v in fractions)):
        if not 0<value<1 or np.any(np.isclose(eta,value,atol=1e-10,rtol=0)):
            raise ValueError('New profiles must lie strictly inside the half span and not duplicate stations.')
        section=dict(span_fraction=value,airfoil=original[int(np.argmin(np.abs(eta-value)))]['airfoil'])
        for field in ['chord_m','twist_deg']:
            section[field]=float(np.interp(value,eta,[s[field] for s in original]))
        section['offset_xz_m']=[float(np.interp(value,eta,[s['offset_xz_m'][i] for s in original])) for i in [0,1]]
        result['sections'].append(section)
    result['sections'].sort(key=lambda s:s['span_fraction'])
    return result


def solve_drag_power_speed(evaluate,power_W=250.,speed_bounds=(5.,15.),power_rtol=.002,
                           scan_points=9):
    """Solve P=(Dprofile+Di)*V, without bridging failed wing calculations.

    Return the highest-lift stable bracketed root, not necessarily the fastest.
    A finite scan cannot guarantee finding narrow/disconnected root branches.
    """
    low,high=speed_bounds
    if not np.isfinite([power_W,low,high,power_rtol]).all() or power_W<=0 or not 0<low<high or not 0<power_rtol<.1:
        raise ValueError('Invalid drag power, speed bounds, or power tolerance.')
    cache={}
    def point(v):
        v=float(v)
        if v not in cache:
            result=evaluate(v)
            if not np.isfinite([result['lift_N'],result['profile_drag_N'],result['induced_drag_N']]).all():
                raise InfeasibleWing('Non-finite aerodynamic result.')
            if result['lift_N']<=0 or result['profile_drag_N']<=0 or result['induced_drag_N']<0:
                raise InfeasibleWing('Need positive lift/profile drag and nonnegative induced drag.')
            result=dict(result)
            result['speed_m_s']=v
            result['drag_power_W']=(result['profile_drag_N']+result['induced_drag_N'])*v
            cache[v]=result
        return cache[v]
    def residual(v):
        return point(v)['drag_power_W']-power_W
    previous=None; brackets=[]
    for speed in np.geomspace(low,high,scan_points):
        try:
            value=residual(speed)
        except (ValueError,RuntimeError,np.linalg.LinAlgError):
            previous=None
            continue
        if previous is not None and previous[1]<=0<=value:
            brackets.append((previous[0],speed))
        previous=(speed,value)
    roots=[]
    for a,b in brackets:
        try:
            speed=brentq(residual,a,b,xtol=1e-6,rtol=1e-8,maxiter=45)
            result=point(speed)
            slope=point(min(high,speed*1.001))['drag_power_W']-point(max(low,speed*.999))['drag_power_W']
            if abs(result['drag_power_W']-power_W)<=power_rtol*power_W and slope>0:
                result['power_error_W']=result['drag_power_W']-power_W
                roots.append(result)
        except (ValueError,RuntimeError,np.linalg.LinAlgError):
            continue
    if not roots:
        raise InfeasibleWing('No supported positive-slope drag-power root within cruise-speed bounds.')
    return max(roots,key=lambda r:r['lift_N'])


@dataclass
class WingOptimizerSettings:
    power_W: float = 250.
    speed_bounds_m_s: tuple = (5.,15.)
    chord_bounds_m: tuple = (.5,1.5)
    twist_bounds_deg: tuple = (-5.,12.)
    incidence_bounds_deg: tuple = (-2.,8.)
    max_evaluations: int = 100
    seed: int = 1
    search_modes: int = 24
    verification_modes: int = 64
    rho: float = 1.22
    mu: float = 1.81e-5
    power_rtol: float = .002
    search_seconds: float | None = None

    def validate(self):
        if not np.isfinite([self.power_W,self.rho,self.mu,*self.speed_bounds_m_s,*self.chord_bounds_m,
                            *self.twist_bounds_deg,*self.incidence_bounds_deg]).all():
            raise ValueError('Optimizer inputs must be finite.')
        if min(self.power_W,self.rho,self.mu)<=0:
            raise ValueError('Power, density and viscosity must be positive.')
        for name,bounds in [('speed',self.speed_bounds_m_s),('chord',self.chord_bounds_m)]:
            if not 0<bounds[0]<bounds[1]:
                raise ValueError(f'Invalid {name} bounds.')
        if not -20<=self.twist_bounds_deg[0]<self.twist_bounds_deg[1]<=20 or not -10<=self.incidence_bounds_deg[0]<self.incidence_bounds_deg[1]<=15:
            raise ValueError('Twist/incidence bounds exceed the small-angle wing model.')
        if not isinstance(self.max_evaluations,int) or self.max_evaluations<1 or not isinstance(self.search_modes,int) or not isinstance(self.verification_modes,int) or self.search_modes<8 or self.verification_modes<self.search_modes:
            raise ValueError('Invalid evaluation budget or solver resolution.')
        if self.search_seconds is not None and (not np.isfinite(self.search_seconds) or self.search_seconds<=0):
            raise ValueError('Search duration must be finite and positive.')
        if not 0<self.power_rtol<.1:
            raise ValueError('Invalid power tolerance.')


class WingLiftOptimizer:
    def __init__(self,template,polars,settings=None,analysis=None):
        self.settings=settings or WingOptimizerSettings()
        self.settings.validate()
        self.initial_incidence=float(template.get('cruise',{}).get('aircraft_incidence_deg',2.))
        self.template=wing_definition(wing_from_definition(template))
        self.polars=polars
        self.analysis=analysis
        self.names=list(DAE_AIRFOILS)
        self.history=[];self._cache={};self.candidates=[];self.verification_rejections=[]
        self.best_search=None;self._deadline=None;self.phase='not_started'
        root=template['sections'][0]['twist_deg']
        if not self.settings.twist_bounds_deg[0]<=root<=self.settings.twist_bounds_deg[1]:
            raise ValueError('Root reference twist lies outside twist bounds.')

    def _budget_available(self):
        return (len(self.history)<self.settings.max_evaluations
                and (self._deadline is None or time.monotonic()<self._deadline))

    def _definition(self,chords,twists,indices):
        definition=copy.deepcopy(self.template)
        for section,c,t,a in zip(definition['sections'],chords,twists,indices):
            section.update(chord_m=float(c),twist_deg=float(t),airfoil=self.names[int(a)])
        return definition

    def _cruise(self,definition,incidence,modes,strict=False):
        wing=wing_from_definition(definition)
        def evaluate(speed):
            if self.analysis:
                result=self.analysis(definition,incidence,speed,modes)
            else:
                result=solve_wing(wing,self.polars,alpha_deg=incidence,speed_m_s=speed,
                                  rho=self.settings.rho,mu=self.settings.mu,n_modes=modes,
                                  integration_points=400 if strict else 160)[0]
            if result.get('negative_lift_slope_points',0):
                raise InfeasibleWing('Partly stalled section polar branch rejected.')
            if result.get('dense_cl_residual_rms',0)>.01 or result.get('max_dense_cl_residual',0)>(.05 if strict else .15):
                raise InfeasibleWing('Spanwise interpolation residual exceeds allowed resolution error.')
            if strict and result.get('warnings'):
                raise InfeasibleWing('Final wing aerodynamic quality warning: '+' '.join(result['warnings']))
            return result
        result=solve_drag_power_speed(evaluate,self.settings.power_W,self.settings.speed_bounds_m_s,
                                     self.settings.power_rtol)
        result.update(aircraft_incidence_deg=float(incidence),wing_definition=definition)
        return result

    def _score(self,chords,twists,indices,incidence):
        key=tuple(np.round(np.r_[chords,twists,indices,incidence],7))
        if key in self._cache:
            return self._cache[key]
        if not self._budget_available():
            return -np.inf
        definition=self._definition(chords,twists,indices)
        row=dict(evaluation=len(self.history)+1,aircraft_incidence_deg=float(incidence),
                 chords_m=np.asarray(chords).tolist(),twists_deg=np.asarray(twists).tolist(),
                 airfoils=[self.names[int(i)] for i in indices])
        try:
            result=self._cruise(definition,incidence,self.settings.search_modes)
            score=result['lift_N']
            row.update(valid=True,lift_N=score,cruise_speed_m_s=result['speed_m_s'],
                       drag_power_W=result['drag_power_W'])
            self.candidates.append(result)
            if self.best_search is None or score>self.best_search['lift_N']:
                self.best_search=result
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            score=-np.inf;row.update(valid=False,error=str(exc))
        self.history.append(row);self._cache[key]=score
        return score

    def optimize(self,progress=print):
        s=self.settings;rng=np.random.default_rng(s.seed)
        started=time.monotonic()
        self._deadline=None if s.search_seconds is None else started+s.search_seconds
        self.phase='searching'
        sections=self.template['sections'];count=len(sections)
        root_twist=sections[0]['twist_deg']
        chords=np.clip([v['chord_m'] for v in sections],*s.chord_bounds_m)
        twists=np.clip([v['twist_deg'] for v in sections],*s.twist_bounds_deg)
        indices=np.array([self.names.index(v['airfoil']) for v in sections])
        best_score=-np.inf;state=None
        # Include the existing wing, then a few incidence/chord/airfoil seeds.
        seeds=[(chords,twists,indices,float(np.clip(a,*s.incidence_bounds_deg))) for a in dict.fromkeys([self.initial_incidence,2.,4.,0.,6.])]
        for i in range(len(self.names)):
            c=np.clip(chords*(.8 if i%2==0 else 1.1),*s.chord_bounds_m)
            seeds.append((c,twists,np.full(count,i,dtype=int),2.))
        for candidate in seeds:
            if not self._budget_available():
                break
            score=self._score(*candidate)
            if score>best_score:
                best_score=score;state=tuple(v.copy() if isinstance(v,np.ndarray) else v for v in candidate)
            progress(f'Seed: {len(self.history)} designs; best lift '+(f'{best_score:.2f} N' if state else 'not feasible yet'))
        if state is None:
            raise InfeasibleWing('No feasible seed within speed, polar and geometry bounds; inspect trial history.')
        initial=max(self.candidates,key=lambda v:v['lift_N'])
        c_step=(s.chord_bounds_m[1]-s.chord_bounds_m[0])*.15
        t_step=2.;a_step=1.5;rounds=0;restarts=0
        while self._budget_available():
            if max(c_step/.005,t_step/.15,a_step/.15)<=1:
                if s.search_seconds is None:
                    break
                # Timed runs keep exploring after local convergence. Retain the
                # global best separately while allowing a perturbed local start.
                anchor=self.best_search
                profiles=anchor['wing_definition']['sections']
                c=np.clip(np.array([p['chord_m'] for p in profiles])+rng.normal(0,.05,count),*s.chord_bounds_m)
                t=np.clip(np.array([p['twist_deg'] for p in profiles])+rng.normal(0,.7,count),*s.twist_bounds_deg)
                t[0]=root_twist
                a=np.array([self.names.index(p['airfoil']) for p in profiles])
                if rng.random()<.5:a[rng.integers(count)]=rng.integers(len(self.names))
                inc=float(np.clip(anchor['aircraft_incidence_deg']+rng.normal(0,.5),*s.incidence_bounds_deg))
                score=self._score(c,t,a,inc)
                restarts+=1
                progress(f'Restart {restarts}: global best search lift {self.best_search["lift_N"]:.2f} N; {len(self.history)} designs')
                if not np.isfinite(score):
                    continue
                state=(c,t,a,inc);best_score=score
                c_step=.075;t_step=1.;a_step=.75
            improved=False
            for j in rng.permutation(count):
                if not self._budget_available():break
                trials=[]
                for delta in [-c_step,c_step]:
                    c,t,a,inc=state;c=c.copy();c[j]=np.clip(c[j]+delta,*s.chord_bounds_m)
                    trials.append((c,t.copy(),a.copy(),inc))
                if j!=0:  # Root twist fixes the redundant incidence reference.
                    for delta in [-t_step,t_step]:
                        c,t,a,inc=state;t=t.copy();t[j]=np.clip(t[j]+delta,*s.twist_bounds_deg)
                        trials.append((c.copy(),t,a.copy(),inc))
                for name in range(len(self.names)):
                    if name!=state[2][j]:
                        c,t,a,inc=state;a=a.copy();a[j]=name
                        trials.append((c.copy(),t.copy(),a,inc))
                for trial in trials:
                    if not self._budget_available():break
                    score=self._score(*trial)
                    if score>best_score+1e-6:
                        best_score=score;state=trial;improved=True
            for delta in [-a_step,a_step]:
                if not self._budget_available():break
                c,t,a,inc=state
                trial=(c.copy(),t.copy(),a.copy(),float(np.clip(inc+delta,*s.incidence_bounds_deg)))
                score=self._score(*trial)
                if score>best_score+1e-6:
                    best_score=score;state=trial;improved=True
            rounds+=1
            progress(f'Round {rounds}: global best search lift {self.best_search["lift_N"]:.2f} N; {len(self.history)} designs')
            if not improved:
                c_step*=.5;t_step*=.5;a_step*=.5
        search_elapsed=time.monotonic()-started
        self.phase='verifying'
        progress('Search complete; verifying finalists at finer resolution.')
        # Re-solve the power balance on a finer grid; never just relabel a coarse result.
        verified=[];rejected=self.verification_rejections
        for candidate in sorted(self.candidates,key=lambda v:v['lift_N'],reverse=True)[:8]:
            try:
                fine=self._cruise(candidate['wing_definition'],candidate['aircraft_incidence_deg'],s.verification_modes,strict=True)
                fine['search_lift_N']=candidate['lift_N']
                fine['search_to_verified_lift_relative_change']=abs(fine['lift_N']-candidate['lift_N'])/fine['lift_N']
                if fine['search_to_verified_lift_relative_change']>.02:
                    raise InfeasibleWing('Search/final resolution lift discrepancy exceeds 2%.')
                verified.append(fine)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                rejected.append(dict(search_lift_N=candidate['lift_N'],error=str(exc)))
        if not verified:
            raise InfeasibleWing('Search found candidates but none passed fine-grid cruise verification.')
        best=max(verified,key=lambda v:v['lift_N'])
        self.phase='completed'
        return dict(best=best,initial_seed_best=initial,history=self.history,
                    search_elapsed_seconds=search_elapsed,total_elapsed_seconds=time.monotonic()-started,restarts=restarts,
                    verification_rejections=rejected,verified_finalists=len(verified),
                    evaluated_designs=len(self.history),
                    termination=('time_budget' if self._deadline is not None and time.monotonic()>=self._deadline
                                 else 'evaluation_budget' if len(self.history)>=s.max_evaluations else 'step_tolerance'),
                    method='multi-seed mixed coordinate search with fixed-power cruise-speed roots; local optimum only',
                    reference_root_twist_deg=root_twist,
                    power_definition='(wing profile drag + wing induced drag) * true airspeed; no propulsive losses or other aircraft drag')
