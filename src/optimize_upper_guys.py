"""Opposing guy preload study; ideal global screens, not flight allowables."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR','/tmp/pedalplane-mpl')
import copy,contextlib,io,json,time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from wing_frame_3d import create_model,solve_model
from wing_structure import ROOT,section_polygon,write_csv
from overnight_design import add_guy
from guy_wire_aerodynamics import crossflow_drag

OUT=ROOT/'results/wing_structure/upper_guy_preload';OUT.mkdir(parents=True,exist_ok=True)
SOURCE=ROOT/'results/wing_structure/forward_shift_wire_drag/original'
WING=json.loads((SOURCE/'wing.json').read_text());STRUCT=json.loads((SOURCE/'structure_input.json').read_text())
LOWER=[('front',3.5,.002),('front',7.5,.002),('rear',4.,.0015),('rear',8.,.00175)]
def save(name,data): (OUT/name).write_text(json.dumps(data,indent=2)+'\n')

def make(x=None,ground=False,mesh=1.5):
    stations=[] if x is None else list(x[:2])
    m=create_model(WING,STRUCT,subdivisions=mesh,rib_segments=3 if mesh>=3 else 2,extra_stations=[3.5,4.,8.,*stations],aero_load_factor=0 if ground else 1)
    for w in m['wires']:
        if w['kind']=='lift':m['force'][w['nodes'][1]*6+2]+=w['L0']*np.pi*w['diameter']**2/4*7850/2*9.80665
    m['wires']=[w for w in m['wires'] if w['kind']!='lift'];m['mass']=[r for r in m['mass'] if not r['component'].startswith('Lift wires')]
    for spine,y,d in LOWER:add_guy(m,spine,y,d)
    # Covering gravity and moment are included by the shared frame builder.
    y=m['y'];area=m['covering_area_m2']
    if x is not None:
        for spine,station,pre,d in [('front',x[0],x[2],.002),('rear',x[1],x[3],.00175)]:
            node=m[spine][np.argmin(abs(y-station))];anchor=np.array([0.,0.,1.]);vec=m['xyz'][node]-anchor;L=np.linalg.norm(vec);A=np.pi*d*d/4
            m['wires'].append(dict(nodes=(None,node),anchor=anchor,EA=200e9*A,L0=L/(1+pre/(200e9*A)),kind=spine+'_upper_guy',diameter=d,station=station))
            mass=L*A*7850;m['force'][node*6+2]-=mass/2*9.80665;m['mass'].append(dict(component=spine+' upper guys',mass_kg=2*mass))
            # Distribute lower preload to balance upper vertical force AND span moment
            # in the undeformed reference shape. Actual settled tensions are solved.
            ls=[w for w in m['wires'] if w['kind']==spine+'_guy'];ys=[w['station'] for w in ls]
            for w,fraction in zip(ls,[(ys[1]-station)/(ys[1]-ys[0]),(station-ys[0])/(ys[1]-ys[0])]):
                v=m['xyz'][w['nodes'][1]]-w['anchor'];nz=v[2]/np.linalg.norm(v)
                tension=pre*(-vec[2]/L)*fraction/nz
                w['L0']/=1+tension/w['EA']
    drag=0.
    if not ground:
        for w in m['wires']:
            if 'guy' not in w['kind']:continue
            v=m['xyz'][w['nodes'][1]]-w['anchor'];L=np.linalg.norm(v)
            a=crossflow_drag(WING['cruise']['speed_m_s'],w['diameter'],L,v/L)
            m['force'][w['nodes'][1]*6:w['nodes'][1]*6+3]+=.5*np.array(a['force_each_N']);drag+=2*a['drag_each_N']
    return m,area,drag

def run(x=None,ground=False,mesh=1.5):
    m,area,drag=make(x,ground,mesh)
    with contextlib.redirect_stdout(io.StringIO()):r,rows=solve_model(m,steps=6)
    ext=[w for w in r['wire_states'] if 'guy' in w['kind']]
    twist=[]
    for i,row in enumerate(rows):
        a,b=m['front'][i],m['rear'][i];ref=m['xyz'][b]-m['xyz'][a];dx=row['rear_aft_m']-row['main_aft_m'];dz=row['rear_up_m']-row['main_up_m']
        row['section_twist_deg']=-float(np.rad2deg(np.arctan2(ref[2]+dz,ref[0]+dx)-np.arctan2(ref[2],ref[0])));twist.append(abs(row['section_twist_deg']))
    r['metrics']=dict(min_up_m=min(min(v['main_up_m'],v['rear_up_m']) for v in rows),max_up_m=max(max(v['main_up_m'],v['rear_up_m']) for v in rows),max_twist_deg=max(twist),max_wire_stress_MPa=max(w['stress_MPa'] for w in ext),upper_actual_tension_sum_N=sum(w['tension_N'] for w in ext if 'upper' in w['kind']),covering_area_m2=area,external_wire_drag_N=drag,total_drag_power_at_reference_speed_W=184.86331164599432+drag*WING['cruise']['speed_m_s'])
    return r,rows

def screens(r):
    k=r['metrics'];lam=r['frozen_state_buckling_multiplier'] or 1e6
    return [lam/2-1,200/k['max_wire_stress_MPa']-1,5/max(k['max_twist_deg'],1e-5)-1,.5/max(abs(k['min_up_m']),abs(k['max_up_m']),1e-5)-1,1 if r['tangent_positive_definite'] else -100]

cache={};records=[];best=None

def evaluate(x):
    global best
    key=tuple(np.round(x,6))
    if key in cache:return cache[key]
    try:
        g,_=run(x,True);c,_=run(x,False);margin=min(screens(g)+screens(c));pre=g['metrics']['upper_actual_tension_sum_N']
        score=-pre/200+100*max(0,-margin)**2
        rec=dict(x=list(map(float,x)),ground=g['metrics'],cruise=c['metrics'],ground_multiplier=g['frozen_state_buckling_multiplier'],cruise_multiplier=c['frozen_state_buckling_multiplier'],margin=margin,score=score)
        if margin>=0 and (best is None or pre>best['ground']['upper_actual_tension_sum_N']):best=rec;save('checkpoint.json',best)
    except Exception as e:score=1e5;rec=dict(x=list(map(float,x)),error=str(e),score=score)
    records.append(rec);cache[key]=score
    with (OUT/'search.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
    print(len(records),rec,flush=True)
    return score

def main():
    global best
    for label in ['ground','cruise']:
        r,rows=run(ground=label=='ground',mesh=3);save('baseline_'+label+'.json',r);write_csv(OUT/('baseline_'+label+'.csv'),rows)
    rng=np.random.default_rng(42)
    seeds=[np.array([6,6,100,100]),np.array([7.5,8,200,150]),np.array([4.5,5,200,200])]
    seeds += [np.r_[rng.uniform([3.5,4],[7.5,8]),rng.uniform([30,30],[350,300])] for _ in range(25)]
    for x in seeds:evaluate(x)
    starts=sorted([r for r in records if 'error' not in r],key=lambda r:r['score'])[:2]
    for s in starts:
        minimize(evaluate,s['x'],method='Nelder-Mead',bounds=[(3.5,7.5),(4,8),(0,600),(0,450)],options={'maxiter':65,'xatol':.02,'fatol':.002})
    if best is None:raise RuntimeError('No candidate passed coarse screens')
    # Refine multiple finalists; keep only independently passing candidates.
    finalists=sorted([r for r in records if r.get('margin',-1)>=0],key=lambda r:-r['ground']['upper_actual_tension_sum_N'])
    verified=[]
    for candidate in finalists[:8]:
        reports={};passed=True
        for label in ['ground','cruise']:
            r,rows=run(candidate['x'],label=='ground',mesh=6);reports[label]=r
            passed &= min(screens(r))>=0
        verified.append(dict(candidate=candidate,reports=reports,passed=bool(passed)))
        if passed:break
    save('verification.json',verified)
    passing=[r for r in verified if r['passed']]
    if not passing:raise RuntimeError('No finalist passed refined screens; preserved coarse checkpoints')
    win=passing[0];save('result.json',win)
    for label in ['ground','cruise']:
        r,rows=run(win['candidate']['x'],label=='ground',mesh=6);save('preloaded_'+label+'.json',r);write_csv(OUT/('preloaded_'+label+'.csv'),rows)
    fig,ax=plt.subplots(2,2,figsize=(13,9))
    for label,color in [('baseline','tab:blue'),('preloaded','tab:orange')]:
        for j,state in enumerate(['ground','cruise']):
            rows=np.genfromtxt(OUT/(label+'_'+state+'.csv'),delimiter=',',names=True)
            ax[0,j].plot(rows['y_m'],rows['main_up_m']*1000,color=color,label=label+' front');ax[0,j].plot(rows['y_m'],rows['rear_up_m']*1000,'--',color=color,label=label+' rear')
            ax[1,j].plot(rows['y_m'],rows['section_twist_deg'],color=color,label=label)
    for j,title in enumerate(['At rest: gravity only','Cruise: frozen aerodynamic loads']):
        ax[0,j].set(title=title,ylabel='Vertical displacement (mm)');ax[1,j].set(ylabel='Elastic section twist (deg)',xlabel='Half-span station (m)')
    for a in ax.flat:a.grid(alpha=.3);a.legend()
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180)
    save('status.json',dict(status='completed',evaluations=len(records),design=win['candidate']['x']))
if __name__=='__main__':main()
