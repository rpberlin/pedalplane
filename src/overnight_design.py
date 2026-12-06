"""Checkpointed, bounded overnight wing-rigging and propeller design study.

Run the supervisor through --launch. Workers are local numeric processes, not
agents. They stop searching at the saved deadline; verification has a separate
bounded reserve. No edits to baseline designs, git, or the user's workbook.
"""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from wing_structure import ROOT,write_csv


def utc():return datetime.now(timezone.utc).isoformat()


def atomic(path,data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n'); tmp.replace(path)


def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return default


def append(path,row):
    with Path(path).open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')


def history_rows(path):
    if not Path(path).exists():return
    with Path(path).open() as f:
        for line in f:
            try:yield json.loads(line)
            except ValueError:continue  # Preserve but skip a partial crash-tail record.


def alarm_handler(signum,frame):raise TimeoutError('Per-candidate calculation time limit reached.')


def add_guy(model,spine,station,diameter):
    i=int(np.argmin(abs(model['y']-station)))
    if abs(model['y'][i]-station)>1e-8:raise ValueError('Guy attachment missing from structural mesh.')
    node=model[spine][i]; anchor=np.array([0.,0.,-1.5]); length=float(np.linalg.norm(model['xyz'][node]-anchor))
    area=np.pi*diameter**2/4; m=length*area*7850
    model['wires'].append(dict(nodes=(None,node),anchor=anchor,EA=200e9*area,L0=length,
        kind='front_guy' if spine=='front' else 'rear_guy',diameter=diameter,station=station))
    model['force'][node*6+2]-=m/2*model['settings'].gravity_m_s2
    model['mass'].append(dict(component=f'{spine} guys at {station:g}m',mass_kg=2*m))


def wing_case(wing,structure,design,subdivisions=1.5,rib_segments=2,G=3.5e9,wire_aero_forces=None):
    from wing_frame_3d import create_model,solve_model
    stations=[g['station_m'] for g in design['guys']]
    m=create_model(wing,structure,'dual_alternating',G,subdivisions,rib_segments,stations)
    for w in m['wires']:
        if w['kind']=='lift':
            mass=w['L0']*np.pi*w['diameter']**2/4*7850
            m['force'][w['nodes'][1]*6+2]+=mass/2*m['settings'].gravity_m_s2
    m['wires']=[w for w in m['wires'] if w['kind']!='lift']
    m['mass']=[r for r in m['mass'] if not r['component'].startswith('Lift wires at ')]
    for guy in design['guys']:add_guy(m,guy['spine'],guy['station_m'],guy['diameter_mm']/1000)
    for aero in wire_aero_forces or []:
        w=next(w for w in m['wires'] if w['kind']==aero['spine']+'_guy' and abs(w['station']-aero['station_m'])<1e-8)
        node=w['nodes'][1]
        # Uniform distributed load on a nearly straight taut guy: half its
        # resultant reacts at the wing attachment, half at the fixed anchor.
        m['force'][node*6:node*6+3]+=.5*np.array(aero['force_each_N'])
    r,rows=solve_model(m)
    for i,row in enumerate(rows):
        a,b=m['front'][i],m['rear'][i]; ref=m['xyz'][b]-m['xyz'][a]
        d=np.array([row['rear_aft_m']-row['main_aft_m'],0.,row['rear_up_m']-row['main_up_m']])
        row['section_twist_deg']=-float(np.rad2deg(np.arctan2((ref+d)[2],(ref+d)[0])-np.arctan2(ref[2],ref[0])))
    external=[w for w in r['wire_states'] if w['kind'].endswith('_guy')]
    maximum_twist=max(abs(row['section_twist_deg']) for row in rows)
    maximum_rise=max(abs(row['main_up_m']) for row in rows)
    maximum_spine_displacement=max(max(np.hypot(row['main_up_m'],row['main_aft_m']),np.hypot(row['rear_up_m'],row['rear_aft_m'])) for row in rows)
    maximum_stress=max(w['stress_MPa'] for w in external)
    buckling=r['frozen_state_buckling_multiplier']
    metrics=dict(mass_kg=r['modeled_mass_kg'],max_section_twist_deg=maximum_twist,
        max_main_vertical_displacement_m=maximum_rise,tip_rise_m=r['tip_up_m'],
        max_wire_stress_MPa=maximum_stress,max_wire_tension_N=max(w['tension_N'] for w in external),
        max_spine_displacement_m=float(maximum_spine_displacement),
        ideal_global_multiplier=buckling,maximum_nodal_rotation_deg=r['maximum_nodal_rotation_deg'],
        positive_tangent=r['tangent_positive_definite'],
        screen_5deg_pass=bool(maximum_twist<=5 and maximum_spine_displacement<=.5 and maximum_stress<=200 and
            r['tangent_positive_definite'] and (buckling is None or buckling>=2)),
        screen_2deg_pass=bool(maximum_twist<=2 and maximum_spine_displacement<=.5 and maximum_stress<=200 and
            r['tangent_positive_definite'] and (buckling is None or buckling>=2)))
    r.update(design=design,metrics=metrics)
    if wire_aero_forces:r['wire_aerodynamic_forces']=wire_aero_forces
    return r,rows


def wing_merit(metrics):
    penalty=max(metrics['max_section_twist_deg']/2,metrics['max_spine_displacement_m']/.5,
        metrics['max_wire_stress_MPa']/200,2/max(metrics['ideal_global_multiplier'] or 1e6,.01))
    return penalty+.05*(metrics['mass_kg']-8.5)+(0 if metrics['positive_tangent'] else 1000.)


def wing_worker(out,config):
    folder=out/'wing';folder.mkdir(exist_ok=True);rng=np.random.default_rng(815)
    wing=read(ROOT/'results/wing_design/20m_3deg_washout/wing.json')
    structure=read(ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json')
    initial=[]
    for a,b in [(5,7.5),(5,5),(7.5,7.5),(6,6),(6,7),(7,6),(5.5,6.5),(6.5,7.5)]:
        for d in [1.5,2.,2.5,3.]:
            initial.append(dict(guys=[dict(spine='front',station_m=a,diameter_mm=d),dict(spine='rear',station_m=b,diameter_mm=d)]))
    for fd,rd in [(1.5,1.5),(2,1.5),(2,2),(2.5,2),(2.5,2.5)]:
        initial.append(dict(guys=[dict(spine='front',station_m=5.,diameter_mm=fd),dict(spine='front',station_m=7.5,diameter_mm=fd),
            dict(spine='rear',station_m=5.,diameter_mm=rd),dict(spine='rear',station_m=7.5,diameter_mm=rd)]))
    previous=read(folder/'checkpoint.json',{})
    pool=previous.get('pool',[]);pareto=previous.get('pareto',[]);seen=set();count=0;failures=0
    for row in history_rows(folder/'history.jsonl'):
        count=max(count,row['evaluation']);failures+=int('error' in row)
        seen.add(json.dumps(row['design'],sort_keys=True))
    signal.signal(signal.SIGALRM,alarm_handler)
    while time.time()<config['search_deadline_epoch']:
        if initial:design=initial.pop(0)
        elif pool and rng.random()<.75:
            design=json.loads(json.dumps(pool[int(rng.integers(min(len(pool),16)))]['design']))
            g=design['guys'][int(rng.integers(len(design['guys'])))]; key='station_m' if rng.random()<.6 else 'diameter_mm'
            if key=='station_m':g[key]=float(np.clip(round((g[key]+rng.choice([-.75,-.5,-.25,.25,.5,.75]))*4)/4,3.,9.))
            else:g[key]=float(np.clip(g[key]+rng.choice([-.5,-.25,.25,.5]),1.,3.))
        else:
            two_each=rng.random()<.25;guys=[]
            for spine in ['front','rear']:
                locations=sorted(rng.choice(np.arange(3.,9.01,.25),size=2 if two_each else 1,replace=False))
                for station in locations:guys.append(dict(spine=spine,station_m=float(station),diameter_mm=float(rng.choice(np.arange(1.,3.01,.25)))))
            design=dict(guys=guys)
        design['guys']=sorted(design['guys'],key=lambda g:(g['spine'],g['station_m']))
        if len({(g['spine'],g['station_m']) for g in design['guys']})<len(design['guys']):continue
        key=json.dumps(design,sort_keys=True)
        if key in seen:continue
        seen.add(key);count+=1
        atomic(folder/'status.json',dict(phase='searching',updated_utc=utc(),evaluation=count,failed=failures,design=design))
        try:
            signal.alarm(150);r,rows=wing_case(wing,structure,design);signal.alarm(0)
            row=dict(evaluation=count,design=design,**r['metrics']);row['merit']=wing_merit(r['metrics'])
            pool.append(row);pool=sorted(pool,key=lambda p:p['merit'])[:40]
            def dominates(a,b):return all(a[k]<=b[k] for k in ['mass_kg','max_section_twist_deg','max_main_vertical_displacement_m','max_wire_stress_MPa'])
            if not any(dominates(p,row) for p in pareto):
                pareto=[p for p in pareto if not dominates(row,p)]+[row]
                pareto=sorted(pareto,key=lambda p:p['merit'])[:80]
                case=folder/f'case_{count:05d}';case.mkdir(exist_ok=True)
                atomic(case/'solution.json',r);write_csv(case/'spanwise.csv',rows)
            append(folder/'history.jsonl',row)
            atomic(folder/'checkpoint.json',dict(updated_utc=utc(),evaluated=count,failed=failures,pool=pool,pareto=pareto))
        except Exception as exc:
            signal.alarm(0);failures+=1;append(folder/'history.jsonl',dict(evaluation=count,design=design,error=str(exc)))
    atomic(folder/'status.json',dict(phase='verifying',updated_utc=utc(),evaluated=count,failed=failures))
    selected=[]
    for source in [sorted(pareto,key=lambda r:r['merit']),sorted([p for p in pareto if p['screen_5deg_pass']],key=lambda r:r['mass_kg']),
                   sorted([p for p in pareto if len(p['design']['guys'])==2],key=lambda r:r['merit'])]:
        for row in source[:3]:
            if row['evaluation'] not in [r['evaluation'] for r in selected]:selected.append(row)
    verification=[]
    for row in selected[:8]:
        if time.time()>config['deadline_epoch']-180:break
        try:
            signal.alarm(240);r,rows=wing_case(wing,structure,row['design'],3,3);signal.alarm(0)
            case=folder/f"verified_{row['evaluation']:05d}";case.mkdir(exist_ok=True)
            atomic(case/'solution.json',r);write_csv(case/'spanwise.csv',rows)
            verification.append(dict(evaluation=row['evaluation'],design=row['design'],coarse_metrics={k:row[k] for k in r['metrics']},verified_metrics=r['metrics']))
        except Exception as exc:
            signal.alarm(0);verification.append(dict(evaluation=row['evaluation'],error=str(exc)))
        atomic(folder/'verification.json',verification)
    good=[v for v in verification if 'verified_metrics' in v]
    if good and time.time()<config['deadline_epoch']-300:
        candidate=min(good,key=lambda v:wing_merit(v['verified_metrics']))
        try:
            signal.alarm(300);r,rows=wing_case(wing,structure,candidate['design'],6,4);signal.alarm(0)
            case=folder/'mesh_refined';case.mkdir(exist_ok=True);atomic(case/'solution.json',r);write_csv(case/'spanwise.csv',rows)
        except Exception as exc:signal.alarm(0);atomic(folder/'mesh_refined_failure.json',dict(error=str(exc)))
        sensitivity=[]
        for g in [1.5e9,6e9]:
            if time.time()>config['deadline_epoch']-180:break
            try:
                signal.alarm(180);r,_=wing_case(wing,structure,candidate['design'],3,3,g);signal.alarm(0)
                sensitivity.append(dict(G_GPa=g/1e9,metrics=r['metrics']))
            except Exception as exc:signal.alarm(0);sensitivity.append(dict(G_GPa=g/1e9,error=str(exc)))
        atomic(folder/'shear_modulus_sensitivity.json',sensitivity)
    atomic(folder/'status.json',dict(phase='completed',finished_utc=utc(),evaluated=count,failed=failures,verified=len(good)))


def prop_worker(out,config):
    from propeller_optimizer import OptimizerSettings,ThrustOptimizer,load_library
    from propeller_structure import MomentLibrary,screen_catalogue,screen_tube,aerodynamic_cells
    folder=out/'propeller';folder.mkdir(exist_ok=True);rng=np.random.default_rng(20261202)
    library_path=ROOT/'results/propeller_optimizer/dae_library.json';library=load_library(library_path);moments=MomentLibrary(library_path)
    optimizers={n:ThrustOptimizer(OptimizerSettings(3.,1.,250.,40/3.6,n_profiles=n,chord_bounds_m=(.10,.5),
        rpm_bounds=(60.,800.),max_evaluations=100000000),library) for n in [5,7,9]}
    old=read(ROOT/'results/propeller_optimizer/example/optimization.json')['best'];seeds=[]
    if not (folder/'baseline_at_40kmh.json').exists():
        try:
            baseline_opt=ThrustOptimizer(OptimizerSettings(3.,1.,250.,40/3.6,n_profiles=len(old['profiles']),
                chord_bounds_m=(.10,.5),rpm_bounds=(60.,800.)),library)
            baseline=baseline_opt._evaluate(np.array([p['chord_m'] for p in old['profiles']]),
                np.array([p['twist_deg'] for p in old['profiles']]),[p['airfoil'] for p in old['profiles']])
            atomic(folder/'baseline_at_40kmh.json',dict(settings=asdict(baseline_opt.settings),best=baseline,structure=screen_catalogue(baseline,moments)))
        except Exception as exc:atomic(folder/'baseline_at_40kmh.json',dict(error=str(exc),note='Unmodified prior three-profile geometry at the new speed; rejected rather than extrapolated.'))
    for n,opt in optimizers.items():
        r=opt.radii
        oldr=[p['radius_m'] for p in old['profiles']]
        oc=np.interp(r,oldr,[p['chord_m'] for p in old['profiles']]);ob=np.interp(r,oldr,[p['twist_deg'] for p in old['profiles']])
        shift=np.rad2deg(np.arctan2(40/3.6,old['rpm']*np.pi/30*r)-np.arctan2(8.,old['rpm']*np.pi/30*r))
        seeds.append((n,oc,ob+shift,[old['profiles'][0]['airfoil']]*n))
        for name in opt.names:
            for chord in [.20,.30,.40,.48]:
                rpm=140.;beta=np.rad2deg(np.arctan2(40/3.6,rpm*np.pi/30*r))+4.
                seeds.append((n,np.full(n,chord),beta,[name]*n))
    previous=read(folder/'checkpoint.json',{})
    pools={n:[] for n in optimizers};pareto=previous.get('pareto',[])
    best_aero=previous.get('best_aerodynamic');best_feasible=previous.get('best_structural')
    count=0;valid=0;feasible_count=0;errors={};seen=set()
    for row in history_rows(folder/'history.jsonl'):
        count=max(count,row['evaluation'])
        if 'error' in row:errors[row['error']]=errors.get(row['error'],0)+1;continue
        valid+=1;feasible_count+=int(row['stiffness_screen_pass']);n=row['n_profiles']
        seen.add((n,*np.round(row['chords_m'],6),*np.round(row['twists_deg'],4),*row['airfoils']))
        pools[n].append(dict(chords=row['chords_m'],twists=row['twists_deg'],names=row['airfoils'],merit=row['merit'],
            thrust_N=row['thrust_N'],mass_kg=row['mass_kg'],feasible=row['stiffness_screen_pass']))
        if len(pools[n])>80:pools[n]=sorted(pools[n],key=lambda p:(-p['merit'],p['mass_kg'] or 1e9))[:40]
    for n in pools:pools[n]=sorted(pools[n],key=lambda p:(-p['merit'],p['mass_kg'] or 1e9))[:40]
    signal.signal(signal.SIGALRM,alarm_handler)
    while time.time()<config['search_deadline_epoch']:
        if seeds:n,c,b,names=seeds.pop(0)
        else:
            n=int(rng.choice([5,7,9]));opt=optimizers[n]
            if pools[n] and rng.random()<.88:
                parent=pools[n][int(rng.integers(min(len(pools[n]),20)))];c=np.array(parent['chords']);b=np.array(parent['twists']);names=parent['names'].copy()
                scale=float(rng.choice([.25,.5,1.,2.]));j=int(rng.integers(n));operation=rng.random()
                if operation<.38:c[j]+=rng.normal(0,.015)*scale
                elif operation<.76:b[j]+=rng.normal(0,.8)*scale
                elif operation<.9:names[j]=str(rng.choice(opt.names))
                else:
                    c*=rng.uniform(.93,1.07);b+=rng.normal(0,.6)*scale
                if rng.random()<.12:
                    # Correlated moves explore pitch/chord changes across span.
                    b+=rng.normal(0,1.5)*np.linspace(-1,1,n);c+=rng.normal(0,.01)*np.linspace(1,-1,n)
            else:
                c=np.linspace(rng.uniform(.18,.48),rng.uniform(.12,.4),n)
                rpm=rng.uniform(100,300);b=np.rad2deg(np.arctan2(40/3.6,rpm*np.pi/30*opt.radii))+rng.uniform(1,7)
                names=[str(rng.choice(opt.names))]*n
        opt=optimizers[n];c=np.clip(c,.10,.5);b=np.clip(b,0,80)
        key=(n,*np.round(c,6),*np.round(b,4),*names)
        if key in seen:continue
        seen.add(key);count+=1
        if count%10==1:atomic(folder/'status.json',dict(phase='searching',updated_utc=utc(),evaluated=count,valid=valid,structurally_screened=feasible_count))
        try:
            signal.alarm(120);aero=opt._evaluate(c,b,names);signal.alarm(0);valid+=1
            if aero['thrust_N']*(40/3.6)>250.5:raise ValueError('Propulsive efficiency exceeds physical shaft-power bound.')
            axis=.3
            structure=screen_catalogue(aero,moments,axis_fraction=axis)
            selected=structure['best']
            passing=selected is not None
            if passing:feasible_count+=1;penalty=0.
            else:
                fit=[t for t in structure['tubes'] if 'max_twist_deg' in t]
                penalty=min((max(t['max_twist_deg']/2,t['max_deflection_m']/.05,
                    t['peak_axial_plus_bending_stress_MPa']/100,t['peak_torsional_shear_MPa']/15)-1 for t in fit),default=100.)
                penalty=max(.01,penalty)
            merit=aero['thrust_N']/(1+penalty)
            mass=selected['modeled_mass_kg'] if selected else None
            state=dict(chords=c.tolist(),twists=b.tolist(),names=names,merit=merit,thrust_N=aero['thrust_N'],mass_kg=mass,feasible=passing)
            pools[n].append(state);pools[n]=sorted(pools[n],key=lambda p:(-p['merit'],p['mass_kg'] or 1e9))[:40]
            row=dict(evaluation=count,n_profiles=n,thrust_N=aero['thrust_N'],rpm=aero['rpm'],shaft_power_W=aero['shaft_power_W'],
                efficiency=aero['thrust_N']*(40/3.6)/aero['shaft_power_W'],mass_kg=mass,stiffness_screen_pass=passing,merit=merit,
                chords_m=c.tolist(),twists_deg=b.tolist(),airfoils=names)
            if best_aero is None or aero['thrust_N']>best_aero['thrust_N']:
                best_aero=row;atomic(folder/'best_aerodynamic.json',dict(settings=asdict(opt.settings),best=aero,structure=structure))
            if passing:
                if not any(p['thrust_N']>=row['thrust_N'] and p['mass_kg']<=mass for p in pareto):
                    pareto=[p for p in pareto if not(row['thrust_N']>=p['thrust_N'] and mass<=p['mass_kg'])]+[row]
                    case=folder/f'candidate_{count:07d}';case.mkdir(exist_ok=True)
                    atomic(case/'design.json',dict(settings=asdict(opt.settings),best=aero,structure=selected))
                    (case/'best.prop').write_text(aero['prop_text']);write_csv(case/'profiles.csv',aero['profiles'])
                if best_feasible is None or (row['thrust_N'],-mass)>(best_feasible['thrust_N'],-best_feasible['mass_kg']):
                    best_feasible=row;atomic(folder/'best_structural.json',dict(settings=asdict(opt.settings),best=aero,structure=selected))
            append(folder/'history.jsonl',row)
            if count%10==0 or passing:atomic(folder/'checkpoint.json',dict(updated_utc=utc(),evaluated=count,valid=valid,structurally_screened=feasible_count,
                best_aerodynamic=best_aero,best_structural=best_feasible,pareto=pareto,errors=errors))
        except Exception as exc:
            signal.alarm(0);message=str(exc);errors[message]=errors.get(message,0)+1
            append(folder/'history.jsonl',dict(evaluation=count,n_profiles=n,error=message))
    atomic(folder/'status.json',dict(phase='verifying',updated_utc=utc(),evaluated=count,valid=valid,structurally_screened=feasible_count))
    verification=[]
    selected=sorted(pareto,key=lambda p:(-p['thrust_N'],p['mass_kg']))[:4]
    if pareto:
        light=min(pareto,key=lambda p:p['mass_kg'])
        if light not in selected:selected.append(light)
    for row in selected:
        if time.time()>config['deadline_epoch']-180:break
        source=folder/f"candidate_{row['evaluation']:07d}";design=read(source/'design.json');opt=optimizers[row['n_profiles']]
        try:
            signal.alarm(180)
            aero=opt._evaluate(np.array(row['chords_m']),np.array(row['twists_deg']),row['airfoils'])
            cells=aerodynamic_cells(aero,moments);scans=[]
            from propeller_structure import tube_catalogue
            for axis in [.2,.25,.3,.35,.4]:
                for spacing in [.1,.15,.2,.25]:
                    for tube in tube_catalogue():
                        if tube['od_m']>.04:continue
                        try:
                            result=screen_tube(aero,cells,tube,axis,spacing,.05,120)
                            result.pop('spanwise',None);scans.append(result)
                        except (ValueError,np.linalg.LinAlgError) as exc:scans.append(dict(tube=tube,axis_fraction=axis,rib_spacing_m=spacing,error=str(exc)))
            fine=screen_tube(aero,cells,design['structure']['tube'],.3,.2,.05,240)
            cover_sensitivity=[screen_tube(aero,cells,design['structure']['tube'],.3,.2,cover,120) for cover in [0.,.05,.10]]
            for result in cover_sensitivity:result.pop('spanwise',None)
            shear_sensitivity=[]
            for g in [1.5e9,6e9]:
                try:
                    result=screen_tube(aero,cells,design['structure']['tube'],.3,.2,.05,120,g)
                    result.pop('spanwise',None);shear_sensitivity.append(result)
                except (ValueError,np.linalg.LinAlgError) as exc:shear_sensitivity.append(dict(G_GPa=g/1e9,error=str(exc)))
            signal.alarm(0)
            report=dict(evaluation=row['evaluation'],independent_aero=aero,refined_structure=fine,
                tube_axis_rib_sweep=scans,covering_mass_sensitivity=cover_sensitivity,shear_modulus_sensitivity=shear_sensitivity)
            atomic(source/'verification.json',report)
            verification.append(dict(evaluation=row['evaluation'],thrust_N=aero['thrust_N'],rpm=aero['rpm'],
                refined_structure={k:v for k,v in fine.items() if k!='spanwise'},verification_path=str(source/'verification.json')))
        except Exception as exc:signal.alarm(0);verification.append(dict(evaluation=row['evaluation'],error=str(exc)))
        atomic(folder/'verification.json',verification)
    atomic(folder/'status.json',dict(phase='completed',finished_utc=utc(),evaluated=count,valid=valid,structurally_screened=feasible_count,verified=len([v for v in verification if 'error' not in v])))


def report(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    wing=read(out/'wing/checkpoint.json',{});prop=read(out/'propeller/checkpoint.json',{})
    wing_verify=read(out/'wing/verification.json',[]);prop_verify=read(out/'propeller/verification.json',[])
    summary=dict(generated_utc=utc(),wing_status=read(out/'wing/status.json'),propeller_status=read(out/'propeller/status.json'),
        wing_verified=wing_verify,propeller_verified=prop_verify,best_propeller_aero=prop.get('best_aerodynamic'),best_propeller_screened=prop.get('best_structural'))
    verified_prop=[v for v in prop_verify if v.get('refined_structure',{}).get('stiffness_screen_pass') and v.get('refined_structure',{}).get('provisional_stress_screen_pass')]
    summary['best_verified_propeller']=max(verified_prop,key=lambda v:(v['thrust_N'],-v['refined_structure']['modeled_mass_kg'])) if verified_prop else None
    verified_wing=[v for v in wing_verify if 'verified_metrics' in v]
    summary['best_verified_wing_2deg']=min([v for v in verified_wing if v['verified_metrics']['screen_2deg_pass']],key=lambda v:v['verified_metrics']['mass_kg'],default=None)
    summary['best_verified_wing_5deg']=min([v for v in verified_wing if v['verified_metrics']['screen_5deg_pass']],key=lambda v:v['verified_metrics']['mass_kg'],default=None)
    summary['baseline_propeller_at_40kmh']=read(out/'propeller/baseline_at_40kmh.json')
    atomic(out/'summary.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    wp=wing.get('pareto',[]); pp=prop.get('pareto',[])
    if wp:
        sc=axes[0].scatter([p['mass_kg'] for p in wp],[p['max_section_twist_deg'] for p in wp],c=[p['max_main_vertical_displacement_m'] for p in wp],cmap='viridis')
        fig.colorbar(sc,ax=axes[0],label='Maximum vertical displacement (m)')
    axes[0].set(xlabel='Wing component mass (kg)',ylabel='Maximum elastic section twist (degrees)',title='Wing rigging tradeoffs · coarse search')
    if pp:axes[1].scatter([p['mass_kg'] for p in pp],[p['thrust_N'] for p in pp])
    axes[1].set(xlabel='Prop tube + ribs + assumed covering (kg)',ylabel='Thrust at 40 km/h (N)',title='3 m propeller · 250 W shaft')
    for ax in axes:ax.grid(alpha=.25)
    fig.savefig(out/'tradeoffs.png',dpi=180);plt.close(fig)
    if verified_wing:
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for v in sorted(verified_wing,key=lambda v:wing_merit(v['verified_metrics']))[:5]:
            table=np.genfromtxt(out/'wing'/f"verified_{v['evaluation']:05d}"/'spanwise.csv',delimiter=',',names=True)
            label=f"Case {v['evaluation']}: {v['verified_metrics']['mass_kg']:.2f} kg"
            axes[0].plot(table['y_m'],table['section_twist_deg'],label=label)
            axes[1].plot(table['y_m'],table['main_up_m'],label=label)
        axes[0].set_ylabel('Elastic section twist (degrees, nose-up +)');axes[1].set_ylabel('Main-spine rise (m)')
        for ax in axes:ax.set_xlabel('Half-span (m)');ax.grid(alpha=.25);ax.legend(fontsize=8)
        fig.suptitle('Wing finalists · recomputed at 3 subdivisions/m · frozen cruise loads')
        fig.savefig(out/'wing_finalists.png',dpi=180);plt.close(fig)
    if summary['best_verified_propeller']:
        v=summary['best_verified_propeller'];source=out/'propeller'/f"candidate_{v['evaluation']:07d}"
        detailed=read(source/'verification.json');aero=detailed['independent_aero'];structure=detailed['refined_structure'];profiles=aero['profiles'];span=structure['spanwise']
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        axes[0,0].plot([p['radius_m'] for p in profiles],[p['chord_m'] for p in profiles],'o-')
        axes[0,0].set_ylabel('Chord (m)')
        axes[0,1].plot([p['radius_m'] for p in profiles],[p['twist_deg'] for p in profiles],'o-')
        axes[0,1].set_ylabel('Rigid-design pitch (degrees)')
        axes[1,0].plot(span['radius_m'],span['axial_deflection_m'],label='Axial')
        axes[1,0].plot(span['radius_m'],span['tangential_deflection_m'],label='Tangential, nominal')
        axes[1,0].set_ylabel('Elastic displacement (m)');axes[1,0].legend()
        axes[1,1].plot(span['radius_m'],span['twist_deg']);axes[1,1].set_ylabel('Elastic pitch change (degrees)')
        for ax in axes.flat:ax.set_xlabel('Radius (m)');ax.grid(alpha=.25)
        tube=structure['tube'];fig.suptitle(f"Verified-screen prop candidate {v['evaluation']} · {aero['thrust_N']:.2f} N at {aero['rpm']:.1f} RPM\n{tube['od_m']*1000:g}/{tube['id_m']*1000:g} mm tube · component mass {structure['modeled_mass_kg']:.3f} kg · one-way structural screen")
        fig.savefig(out/'propeller_finalist.png',dpi=180);plt.close(fig)
    def table(rows,fields):
        if not rows:return '<p>No completed candidates in this category.</p>'
        return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in fields)+'</tr>' for r in rows)+'</table>'
    wrows=[dict(evaluation=v['evaluation'],**v['verified_metrics'],guys=v['design']['guys']) for v in wing_verify if 'verified_metrics' in v]
    prows=[dict(evaluation=v['evaluation'],thrust_N=v['thrust_N'],rpm=v['rpm'],**v['refined_structure']) for v in prop_verify if 'refined_structure' in v]
    body='''<!doctype html><meta charset="utf-8"><title>Overnight wing and propeller study</title><style>body{font:16px system-ui;margin:32px;max-width:1450px}table{border-collapse:collapse;font-size:13px}td,th{padding:9px;border:1px solid #bbb;vertical-align:top}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>Overnight wing and propeller study</h1>'''
    body+='<p>Generated '+html.escape(utc())+'. Screening results, not verified flight hardware. Baseline designs and workbook were preserved.</p><img src="tradeoffs.png">'
    body+='<h2>Wing: independently recomputed candidates</h2>'+table(wrows,['evaluation','mass_kg','max_section_twist_deg','max_main_vertical_displacement_m','max_wire_stress_MPa','ideal_global_multiplier','screen_5deg_pass','screen_2deg_pass','guys'])
    body+='<h2>Propeller: independently recomputed candidates</h2>'+table(prows,['evaluation','thrust_N','rpm','tube','axis_fraction','rib_spacing_m','modeled_mass_kg','tube_mass_kg','ribs_mass_kg','covering_mass_kg','max_deflection_m','max_twist_deg','peak_axial_plus_bending_stress_MPa','peak_torsional_shear_MPa','stiffness_screen_pass','provisional_stress_screen_pass'])
    for image_name in ['wing_finalists.png','propeller_finalist.png']:
        if (out/image_name).exists():body+='<img src="'+image_name+'">'
    body+='<h2>Assumptions and limits</h2><pre>'+html.escape((out/'assumptions.txt').read_text())+'</pre><p>Machine-readable detail: <a href="summary.json">summary.json</a>; complete candidate histories and verification files are saved in the wing and propeller folders.</p>'
    (out/'report.html').write_text(body)


def supervise(out,config):
    children={};job=dict(phase='running',started_utc=utc(),supervisor_pid=os.getpid(),config=config)
    atomic(out/'job.json',job)
    keepawake=subprocess.Popen(['/usr/bin/caffeinate','-i','-s','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for kind in ['wing','propeller']:
        log=(out/f'{kind}.log').open('a')
        p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',kind,'--output',str(out)],cwd=ROOT,
            env={**os.environ,'MPLBACKEND':'Agg','MPLCONFIGDIR':'/private/tmp/pedalplane-mpl','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        children[kind]=p;job[kind+'_pid']=p.pid
    atomic(out/'job.json',job)
    while any(p.poll() is None for p in children.values()):
        job['updated_utc']=utc();job['worker_exit_codes']={kind:p.poll() for kind,p in children.items()};atomic(out/'job.json',job)
        if time.time()>=config['deadline_epoch']:
            for kind,p in children.items():
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    atomic(out/kind/'status.json',dict(phase='budget_stopped',finished_utc=utc(),reason='Fixed eight-hour total budget reached; checkpoint files retained.'))
            for p in children.values():
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
            break
        time.sleep(10)
    job.update(phase='reporting',updated_utc=utc());atomic(out/'job.json',job)
    try:report(out)
    except Exception as exc:job['report_error']=str(exc);(out/'report_failure.txt').write_text(traceback.format_exc())
    job.update(phase='completed' if all(p.poll()==0 for p in children.values()) and 'report_error' not in job else 'completed_with_failures',
        worker_exit_codes={kind:p.poll() for kind,p in children.items()},finished_utc=utc())
    atomic(out/'job.json',job);keepawake.terminate()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--launch',action='store_true');parser.add_argument('--worker',choices=['wing','propeller'])
    parser.add_argument('--hours',type=float,default=8.);parser.add_argument('--search-hours',type=float,default=7.)
    parser.add_argument('--report-only',action='store_true');args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.report_only:report(out);return
    if args.launch:
        if (out/'job.json').exists():raise ValueError('This output already contains a job; do not overwrite or duplicate it.')
        now=time.time();config=dict(created_utc=utc(),start_epoch=now,deadline_epoch=now+args.hours*3600,
            search_deadline_epoch=now+min(args.search_hours,args.hours-.02)*3600,total_budget_seconds=args.hours*3600,
            search_budget_seconds=min(args.search_hours,args.hours-.02)*3600,shaft_power_W=250.,cruise_speed_m_s=40/3.6,
            propeller_diameter_m=3.,hub_cutout_diameter_m=1.,seed_wing=815,seed_propeller=20261202)
        atomic(out/'config.json',config)
        snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True);hashes={}
        inputs=list((ROOT/'src').glob('*.py'))+list((ROOT/'airfoils').glob('dae*1.dat'))+list((ROOT/'results/propeller_optimizer').glob('dae_library*.csv'))
        inputs += [ROOT/'results/propeller_optimizer/dae_library.json',ROOT/'results/propeller_optimizer/example/optimization.json',
            ROOT/'data/materials/carbonwebshop_3m_tubes.csv',ROOT/'results/wing_design/20m_3deg_washout/spanwise.csv',
            ROOT/'results/wing_design/20m_3deg_washout/wing.json',ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json']
        for path in inputs:
            rel=str(path.relative_to(ROOT));hashes[rel]=hashlib.sha256(path.read_bytes()).hexdigest()
            dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        atomic(out/'input_hashes.json',hashes)
        log=(out/'supervisor.log').open('a')
        if (out/'assumptions.txt').exists():shutil.copy2(out/'assumptions.txt',snapshot/'assumptions.txt')
        import importlib.metadata
        atomic(out/'runtime_versions.json',{name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','flexfoil']})
        p=subprocess.Popen([sys.executable,str(snapshot/'src/overnight_design.py'),'--output',str(out)],cwd=snapshot,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            env={**os.environ,'MPLBACKEND':'Agg','MPLCONFIGDIR':'/private/tmp/pedalplane-mpl','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
        print(json.dumps(dict(supervisor_pid=p.pid,output=str(out),deadline_utc=datetime.fromtimestamp(config['deadline_epoch'],timezone.utc).isoformat())))
        return
    config=read(out/'config.json')
    if args.worker:
        try:
            if args.worker=='wing':wing_worker(out,config)
            else:prop_worker(out,config)
        except Exception as exc:
            (out/args.worker).mkdir(exist_ok=True)
            atomic(out/args.worker/'status.json',dict(phase='failed',finished_utc=utc(),error=str(exc)))
            traceback.print_exc();raise
    else:supervise(out,config)


if __name__=='__main__':main()
