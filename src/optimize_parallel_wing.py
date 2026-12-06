"""Max-lift 250 W wing with monotonic chord and two straight parallel spines.

Preserves 20 m span, original seven section locations, three-degree washout,
front spine fractions, main tubes and the selected overnight guy layout.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wing_structure import ROOT,Settings,tube_layout,section_polygon,write_csv
from wing_drag_truss import make_model
from wing_aerodynamics import TabulatedPolars,solve_wing
from wing_optimizer import WingLiftOptimizer,WingOptimizerSettings,wing_from_definition
from propeller_optimizer import DAE_AIRFOILS
from parallel_wing_geometry import place_sections,locate_rear_spine,physical_section,rotation,tube_radius
from overnight_design import atomic,wing_case


def monotone(chords):
    return np.maximum.accumulate(np.clip(chords,.5,1.5)[::-1])[::-1]


def draw(wing,structure,output,baseline):
    from plot_structural_alignment import overview,panels
    tubes=tube_layout(Settings(**structure['settings']));rear=np.array(wing['spine_geometry']['rear_center_xz_m'])@rotation(wing['cruise']['aircraft_incidence_deg']).T
    def section(y):
        p,c,beta,foil=section_polygon(wing,y);n=len(p)//2;x=p[:n,0]
        physical=physical_section(wing,y,401)@rotation(wing['cruise']['aircraft_incidence_deg']).T
        cam=np.column_stack([(physical[:n,0]+physical[n:,0][::-1])/2,(physical[:n,1]+physical[n:,1][::-1])/2])
        eta=y/10;offset=np.array([np.interp(eta,[s['span_fraction'] for s in wing['sections']],[s['offset_xz_m'][k] for s in wing['sections']]) for k in [0,1]])
        ch=((np.array([[0.,0.],[1.,0.]])-[.2,0.])*c@rotation(beta).T+offset)@rotation(wing['cruise']['aircraft_incidence_deg']).T
        rings=[dict(center=[0.,0.],od=t.od_m,id=t.id_m,kind='Front',name=t.name) for t in tubes if t.start_m-1e-9<=y<=t.end_m+1e-9]
        for t in wing['spine_geometry']['rear_tubes']:
            if t['start_m']-1e-9<=y<=t['start_m']+t['length_m']+1e-9:rings.append(dict(center=rear.tolist(),od=t['od_m'],id=t['id_m'],kind='Rear',name=t['name'],clearance_m=.002))
        return dict(station_m=float(y),chord_m=c,twist_deg=beta,analysis_angle_deg=beta+wing['cruise']['aircraft_incidence_deg'],
            label=f'y={y:g} m',foil=foil,points=physical,camber=cam,chord=ch,rings=rings,rear_x_m=rear[0],rear_z_m=rear[1])
    stations=sorted([s['span_fraction']*10 for s in wing['sections']]+[9.,9.75])
    sections=[section(y) for y in stations];dense=[section(float(y)) for y in np.unique(np.r_[np.linspace(0,10,241),9.06,9.788])]
    panels(sections,output/'nine_profiles','Monotonic-chord wing · both spines straight and parallel · 2 mm aft-wall clearance','Up (mm)',True)
    overview(sections,dense,output/'spine_alignment','Reoptimized 20 m wing · constant or decreasing chord · parallel straight spines','Up (mm)',True)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for label,d in [('Previous wing',baseline),('Reoptimized',wing)]:
        axes[0].plot([s['span_fraction']*10 for s in d['sections']],[s['chord_m'] for s in d['sections']],'o-',label=label)
    axes[0].set(xlabel='Half-span (m)',ylabel='Chord (m)');axes[0].legend()
    table=pd.read_csv(output/'spanwise.csv');axes[1].plot(table.y_m,table.lift_N_per_m)
    axes[1].set(xlabel='Full-span position (m)',ylabel='Lift per unit span (N/m)')
    for ax in axes:ax.grid(alpha=.25)
    fig.suptitle(f"Verified lift {wing['cruise']['lift_N']:.1f} N at {wing['cruise']['speed_m_s']:.3f} m/s · 250 W wing drag power")
    fig.savefig(output/'comparison.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=300.)
    parser.add_argument('--evaluations',type=int,default=240)
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_design/20m_parallel_spines_monotone')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'wing.json').exists():raise ValueError('Completed output exists; choose a fresh directory.')
    baseline=json.loads((ROOT/'results/wing_design/20m_3deg_washout/wing.json').read_text())
    structure=json.loads((ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json').read_text())
    structure['source_loads']=str(ROOT/structure['source_loads'])
    old_geometry=make_model(baseline,structure,2,1.5)
    polars=TabulatedPolars({name:pd.read_csv(ROOT/'results/wing_optimizer/polars'/(name+'.csv')) for name in DAE_AIRFOILS})
    settings=WingOptimizerSettings(chord_bounds_m=(.5,1.5),max_evaluations=args.evaluations,search_modes=24,verification_modes=64)
    engine=WingLiftOptimizer(baseline,polars,settings)
    history=[];candidates=[];seen=set();start=time.monotonic();rng=np.random.default_rng(20261203)
    template=copy.deepcopy(baseline);twists=np.array([6.-3*s['span_fraction'] for s in template['sections']])
    names=[s['airfoil'] for s in template['sections']];chords=monotone([s['chord_m'] for s in template['sections']])
    best=None
    def evaluate(c,airfoils,incidence):
        nonlocal best
        c=monotone(c);incidence=float(np.clip(incidence,-2,8));key=(*np.round(c,6),*airfoils,round(incidence,5))
        if key in seen:return None
        if len(history)>=args.evaluations or time.monotonic()-start>=args.seconds:return None
        seen.add(key);definition=copy.deepcopy(template)
        for s,cc,t,name in zip(definition['sections'],c,twists,airfoils):s.update(chord_m=float(cc),twist_deg=float(t),airfoil=name)
        row=dict(evaluation=len(history)+1,chords_m=c.tolist(),airfoils=list(airfoils),incidence_deg=incidence)
        try:
            definition=place_sections(definition,old_geometry['geometry_samples_m'],old_geometry['front_fraction'])
            definition['spine_geometry']=locate_rear_spine(definition)
            result=engine._cruise(definition,incidence,24)
            row.update(valid=True,lift_N=result['lift_N'],speed_m_s=result['speed_m_s'],aft_spine_xz_m=definition['spine_geometry']['rear_center_xz_m'])
            result['evaluation']=row['evaluation'];candidates.append(result)
            if best is None or result['lift_N']>best['lift_N']:
                best=result;atomic(out/'best_search_checkpoint.json',result)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:row.update(valid=False,error=str(exc));result=None
        history.append(row);atomic(out/'history.json',history)
        atomic(out/'run_status.json',dict(phase='searching',evaluated=len(history),elapsed_seconds=time.monotonic()-start,best_lift_N=None if best is None else best['lift_N']))
        print(f"Evaluation {len(history)}: "+(f"lift {row['lift_N']:.2f} N; best {best['lift_N']:.2f} N" if row['valid'] else row['error']),flush=True)
        return result
    initial_incidence=baseline['cruise']['aircraft_incidence_deg']
    for scale,inc in [(1.,initial_incidence),(1.,0.),(.9,initial_incidence),(1.1,initial_incidence),(.9,0.),(1.1,0.)]:evaluate(chords*scale,names,inc)
    for name in ['dae31.dat','dae41.dat','dae11.dat']:evaluate(chords,[name]*len(names),initial_incidence)
    if best is None:raise ValueError('No feasible parallel-spine seed; inspect history.')
    cstep=.04;istep=.35;rounds=0
    while len(history)<args.evaluations and time.monotonic()-start<args.seconds:
        anchor=best;state=anchor['wing_definition']['sections'];cs=np.array([s['chord_m'] for s in state]);ns=[s['airfoil'] for s in state];inc=anchor['aircraft_incidence_deg'];previous=anchor['lift_N']
        for j in rng.permutation(len(cs)):
            for delta in [-cstep,cstep]:
                proposal=cs.copy();proposal[j]+=delta;evaluate(proposal,ns,inc)
            for name in DAE_AIRFOILS:
                if name!=ns[j]:
                    proposal=ns.copy();proposal[j]=name;evaluate(cs,proposal,inc)
            if time.monotonic()-start>=args.seconds or len(history)>=args.evaluations:break
        for delta in [-istep,istep]:evaluate(cs,ns,inc+delta)
        for scale in [.96,1.04]:evaluate(cs*scale,ns,inc)
        rounds+=1
        if best['lift_N']<=previous+1e-6:
            cstep*=.5;istep*=.5
            if cstep<.005:
                cstep=.025;istep=.2
                for _ in range(5):
                    proposal=monotone(cs+rng.normal(0,.025,len(cs)));an=ns.copy()
                    if rng.random()<.5:an[int(rng.integers(len(an)))]=str(rng.choice(DAE_AIRFOILS))
                    evaluate(proposal,an,inc+rng.normal(0,.25))
    atomic(out/'run_status.json',dict(phase='verifying',evaluated=len(history),elapsed_seconds=time.monotonic()-start))
    finalists=[];rejected=[]
    for candidate in sorted(candidates,key=lambda v:v['lift_N'],reverse=True)[:6]:
        try:
            definition=candidate['wing_definition'];definition['spine_geometry']=locate_rear_spine(definition,samples=501,profile_samples=401)
            fine=engine._cruise(definition,candidate['aircraft_incidence_deg'],64,strict=True)
            test,_,_=solve_wing(wing_from_definition(definition),polars,alpha_deg=fine['aircraft_incidence_deg'],speed_m_s=fine['speed_m_s'],n_modes=96,integration_points=800)
            if test['warnings'] or abs(test['lift_N']/fine['lift_N']-1)>.01 or abs(test['total_drag_N']*fine['speed_m_s']-250)>2.5:raise ValueError('96-mode verification failed.')
            fine['refined_aero']=test;finalists.append(fine)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:rejected.append(dict(search_lift_N=candidate['lift_N'],error=str(exc)))
    if not finalists:raise ValueError('No finalist passed independent geometry/aerodynamic refinement: '+str(rejected))
    best=max(finalists,key=lambda v:v['lift_N']);wing=best['wing_definition']
    wing['cruise']=dict(speed_m_s=best['speed_m_s'],aircraft_incidence_deg=best['aircraft_incidence_deg'],drag_power_W=best['drag_power_W'],lift_N=best['lift_N'],rho_kg_m3=1.22,mu_Pa_s=1.81e-5)
    _,table,_=solve_wing(wing_from_definition(wing),polars,alpha_deg=best['aircraft_incidence_deg'],speed_m_s=best['speed_m_s'],n_modes=64,integration_points=400)
    table.to_csv(out/'spanwise.csv',index=False);atomic(out/'wing.json',wing)
    atomic(out/'optimization.json',dict(best=best,evaluated=len(history),history=history,verification_rejections=rejected,
        objective='Maximum rigid-wing lift at 250 W drag power, monotonic chords, fixed 3 degree washout, DAE airfoils, parallel straight spines and >=2mm skin clearance.',
        constants=dict(span_m=20.,washout_deg=3.,power_W=250.),local_search_only=True))
    structure['source_loads']=str((out/'spanwise.csv').resolve());summary=json.loads((ROOT/'results/overnight_design/2026-12-01/summary.json').read_text());guy_design=summary['best_verified_wing_2deg']['design']
    atomic(out/'structure_input.json',structure)
    structural,rrows=wing_case(wing,structure,guy_design,3,3);atomic(out/'structure.json',structural);write_csv(out/'structural_spanwise.csv',rrows)
    refined,refrows=wing_case(wing,structure,guy_design,6,4);atomic(out/'structure_refined.json',refined);write_csv(out/'structural_spanwise_refined.csv',refrows)
    verification=dict(geometry=wing['spine_geometry'],aero_refined=best['refined_aero'],structure=structural['metrics'],structure_refined=refined['metrics'],
        monotonic_chord=bool(np.all(np.diff([s['chord_m'] for s in wing['sections']])<=1e-12)),
        previous_cruise=baseline['cruise'],lift_change_percent=100*(best['lift_N']/baseline['cruise']['lift_N']-1),
        limitations=['One-way structural screen, no elastic aerodynamic feedback, local shell/joint/hub/fatigue or flutter qualification.',
            'Retains overnight guy stations/diameters; guys were not reoptimized.',
            'Rear tube stays straight at a constant x,z; its position within the airfoil and distance from camber varies.',
            '1m rear 15/14 tip tubes engage 60mm into 20/19 parents, requiring an adapter; adapter and bond mass excluded.'])
    atomic(out/'verification.json',verification);draw(wing,structure,out,baseline)
    atomic(out/'run_status.json',dict(phase='completed',evaluated=len(history),elapsed_seconds=time.monotonic()-start,cruise=wing['cruise'],structure_refined=refined['metrics']))
    print(json.dumps(verification,indent=2),flush=True)


if __name__=='__main__':main()
