"""Continue the 40 km/h prop search with smooth polynomial chord/pitch laws."""
import argparse
from dataclasses import asdict
import json
from math import comb
import time
import numpy as np
from scipy.optimize import lsq_linear
import matplotlib.pyplot as plt
from wing_structure import ROOT,write_csv
from overnight_design import atomic
from propeller_optimizer import OptimizerSettings,ThrustOptimizer,load_library
from propeller_structure import MomentLibrary,screen_catalogue,screen_tube,aerodynamic_cells


def bernstein(t,degree):
    t=np.asarray(t)
    return np.column_stack([comb(degree,k)*t**k*(1-t)**(degree-k) for k in range(degree+1)])


def fit_controls(values,degree,bounds):
    basis=bernstein(np.linspace(0,1,len(values)),degree)
    return lsq_linear(basis,values,bounds=bounds,tol=1e-12).x


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--seconds',type=float,default=600)
    parser.add_argument('--evaluations',type=int,default=3000)
    parser.add_argument('--output',type=lambda x:ROOT/x,default=ROOT/'results/propeller_optimizer/smooth_40kmh')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'results/overnight_design/2026-12-01/propeller/candidate_0063174/design.json').read_text())
    library_path=ROOT/'results/propeller_optimizer/dae_library.json';library=load_library(library_path);moments=MomentLibrary(library_path)
    settings=OptimizerSettings(3.,1.,250.,40/3.6,n_profiles=9,chord_bounds_m=(.10,.5),rpm_bounds=(60.,800.),max_evaluations=args.evaluations)
    engine=ThrustOptimizer(settings,library);rng=np.random.default_rng(20261204);t=np.linspace(0,1,9)
    bc=bernstein(t,3);bp=bernstein(t,4)
    cc=fit_controls([p['chord_m'] for p in old['best']['profiles']],3,(.10,.5))
    pc=fit_controls([p['twist_deg'] for p in old['best']['profiles']],4,(0,80))
    names=[p['airfoil'] for p in old['best']['profiles']]
    seeds=[(cc.copy(),pc.copy(),names.copy()),(cc.copy(),pc.copy(),['dae41.dat']*9)]
    for scale in [.9,1.1,1.2]:seeds.append((np.clip(cc*scale,.10,.5),pc.copy(),['dae41.dat']*9))
    for name in engine.names:seeds.append((cc.copy(),pc.copy(),[name]*9))
    atomic(out/'smoothed_seed.json',dict(chord_controls_m=cc.tolist(),pitch_controls_deg=pc.tolist(),
        profiles=[dict(radius_m=float(r),chord_m=float(c),twist_deg=float(b),airfoil=n) for r,c,b,n in zip(engine.radii,bc@cc,bp@pc,names)],
        chord_law='Cubic Bernstein polynomial over normalized active radius; four controls.',pitch_law='Quartic Bernstein polynomial; five controls.'))
    history=[];pool=[];seen=set();best=None;started=time.monotonic();pareto=[]
    while len(history)<args.evaluations and time.monotonic()-started<args.seconds:
        if seeds:c,p,names=seeds.pop(0)
        elif pool and rng.random()<.9:
            parent=pool[int(rng.integers(min(len(pool),16)))];c=np.array(parent['c']);p=np.array(parent['p']);names=parent['names'].copy();operation=rng.random()
            if operation<.45:c[int(rng.integers(4))]+=rng.normal(0,float(rng.choice([.003,.008,.02])))
            elif operation<.85:p[int(rng.integers(5))]+=rng.normal(0,float(rng.choice([.2,.6,1.5])))
            elif operation<.95:names[int(rng.integers(9))]=str(rng.choice(engine.names))
            else:c*=rng.uniform(.96,1.04);p+=rng.normal(0,.35)
        else:
            c=np.clip(cc*rng.uniform(.85,1.25)+rng.normal(0,.02,4),.10,.5);p=pc+rng.normal(0,1.5,5);names=[str(rng.choice(engine.names))]*9
        c=np.clip(c,.10,.5);p=np.clip(p,0,80);key=(*np.round(c,7),*np.round(p,5),*names)
        if key in seen:continue
        seen.add(key);number=len(history)+1
        try:
            aero=engine._evaluate(bc@c,bp@p,names);structure=screen_catalogue(aero,moments);passing=structure['best'] is not None
            if passing:penalty=0.
            else:
                fits=[s for s in structure['tubes'] if 'max_twist_deg' in s]
                penalty=max(.01,min((max(s['max_twist_deg']/2,s['max_deflection_m']/.05,s['peak_axial_plus_bending_stress_MPa']/100,s['peak_torsional_shear_MPa']/15)-1 for s in fits),default=100.))
            merit=aero['thrust_N']/(1+penalty);mass=structure['best']['modeled_mass_kg'] if passing else 1e6
            row=dict(evaluation=number,valid=True,screen_pass=passing,thrust_N=aero['thrust_N'],rpm=aero['rpm'],mass_kg=mass if passing else None,
                merit=merit,chord_controls_m=c.tolist(),pitch_controls_deg=p.tolist(),airfoils=names)
            pool.append(dict(c=c.tolist(),p=p.tolist(),names=names.copy(),merit=merit,mass=mass));pool=sorted(pool,key=lambda a:(-a['merit'],a['mass']))[:48]
            if passing:
                if not any(r['thrust_N']>=aero['thrust_N'] and r['mass_kg']<=mass for r in pareto):
                    pareto=[r for r in pareto if not(aero['thrust_N']>=r['thrust_N'] and mass<=r['mass_kg'])]+[row]
                    atomic(out/f'candidate_{number:05d}.json',dict(settings=asdict(settings),best=aero,structure=structure['best'],search=row))
                if best is None or (aero['thrust_N'],-mass)>(best['best']['thrust_N'],-best['structure']['modeled_mass_kg']):
                    best=dict(settings=asdict(settings),best=aero,structure=structure['best'],search=row)
                    atomic(out/'best_checkpoint.json',best)
        except Exception as exc:row=dict(evaluation=number,valid=False,error=str(exc))
        history.append(row)
        if number%10==0 or number<=10:
            atomic(out/'history.json',history);atomic(out/'status.json',dict(phase='searching',evaluated=number,elapsed_seconds=time.monotonic()-started,
                best_thrust_N=None if best is None else best['best']['thrust_N']))
            print(f"{number} evaluations; best smooth screened thrust "+('none' if best is None else f"{best['best']['thrust_N']:.3f} N"),flush=True)
    atomic(out/'history.json',history)
    if best is None:raise ValueError('No smooth design passed the existing aerodynamic and structural screens.')
    atomic(out/'status.json',dict(phase='verifying',evaluated=len(history),elapsed_seconds=time.monotonic()-started))
    verified=[]
    for row in sorted(pareto,key=lambda r:(-r['thrust_N'],r['mass_kg']))[:6]:
        saved=json.loads((out/f"candidate_{row['evaluation']:05d}.json").read_text())
        aero=engine._evaluate(bc@np.array(row['chord_controls_m']),bp@np.array(row['pitch_controls_deg']),row['airfoils'])
        cells=aerodynamic_cells(aero,moments);refined=screen_tube(aero,cells,saved['structure']['tube'],.3,.2,.05,240)
        if refined['stiffness_screen_pass'] and refined['provisional_stress_screen_pass']:
            saved.update(best=aero,structure=refined);verified.append(saved)
    if not verified:raise ValueError('No smooth finalist passed the refined structural screen.')
    best=max(verified,key=lambda r:(r['best']['thrust_N'],-r['structure']['modeled_mass_kg']))
    atomic(out/'design.json',best);(out/'best.prop').write_text(best['best']['prop_text']);write_csv(out/'profiles.csv',best['best']['profiles'])
    atomic(out/'verification.json',dict(previous_thrust_N=old['best']['thrust_N'],new_thrust_N=best['best']['thrust_N'],
        method='Smoothed original seed then bounded multistart mixed airfoil search using cubic chord and quartic pitch laws; not a global optimum guarantee.',
        verified_finalists=len(verified),settings=asdict(settings),refined_structure={k:v for k,v in best['structure'].items() if k!='spanwise'},
        polynomial_chord_controls_m=best['search']['chord_controls_m'],polynomial_pitch_controls_deg=best['search']['pitch_controls_deg']))
    dense=np.linspace(0,1,401);radii=engine.radii[0]+dense*(engine.radii[-1]-engine.radii[0]);seed=json.loads((out/'smoothed_seed.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    axes[0].plot(engine.radii,[p['chord_m'] for p in old['best']['profiles']],'o--',label='Previous jagged optimum')
    axes[0].plot(radii,bernstein(dense,3)@np.array(seed['chord_controls_m']),':',label='Smoothed seed')
    axes[0].plot(radii,bernstein(dense,3)@np.array(best['search']['chord_controls_m']),label='New smooth optimum');axes[0].legend(fontsize=8)
    axes[0].set(xlabel='Radius (m)',ylabel='Chord (m)')
    axes[1].plot(engine.radii,[p['twist_deg'] for p in old['best']['profiles']],'o--',label='Previous')
    axes[1].plot(radii,bernstein(dense,4)@np.array(best['search']['pitch_controls_deg']),label='New smooth');axes[1].set(xlabel='Radius (m)',ylabel='Pitch (degrees)');axes[1].legend()
    valid=[r for r in history if r.get('screen_pass')];axes[2].plot([r['evaluation'] for r in valid],np.maximum.accumulate([r['thrust_N'] for r in valid]))
    axes[2].set(xlabel='Evaluation',ylabel='Best screened thrust (N)')
    for ax in axes:ax.grid(alpha=.25)
    fig.suptitle(f"Smooth 3m propeller at 40 km/h and 250 W: {best['best']['thrust_N']:.2f} N at {best['best']['rpm']:.2f} RPM")
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    atomic(out/'status.json',dict(phase='completed',evaluated=len(history),elapsed_seconds=time.monotonic()-started,
        thrust_N=best['best']['thrust_N'],rpm=best['best']['rpm'],shaft_power_W=best['best']['shaft_power_W'],mass_kg=best['structure']['modeled_mass_kg']))
    print(json.dumps({k:v for k,v in best['structure'].items() if k!='spanwise'},indent=2),flush=True)


if __name__=='__main__':main()
