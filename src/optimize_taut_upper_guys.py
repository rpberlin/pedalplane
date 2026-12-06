"""All-external-guys-taut refinement of the opposing guy preload study."""
import json,contextlib,io
import numpy as np
from scipy.optimize import minimize
from optimize_upper_guys import run,save,OUT,screens,write_csv
records=[];best=None;cache={}
def evaluate(x):
 global best
 key=tuple(np.round(x,5))
 if key in cache:return cache[key]
 try:
  g,_=run(x,True,mesh=1);c,_=run(x,False,mesh=1)
  min_t=min(w['tension_N'] for r in [g,c] for w in r['wire_states'] if 'guy' in w['kind'])
  margin=min(screens(g)+screens(c)+[(min_t-10)/100])
  pre=g['metrics']['upper_actual_tension_sum_N'];score=-pre/200+200*max(0,-margin)**2
  rec=dict(x=list(map(float,x)),ground=g['metrics'],cruise=c['metrics'],min_external_tension_N=min_t,ground_multiplier=g['frozen_state_buckling_multiplier'],cruise_multiplier=c['frozen_state_buckling_multiplier'],margin=margin,score=score)
  if margin>=0 and (best is None or pre>best['ground']['upper_actual_tension_sum_N']):best=rec;save('taut_checkpoint.json',best)
 except Exception as e:score=1e5;rec=dict(x=list(map(float,x)),error=str(e),score=score)
 records.append(rec);cache[key]=score
 with (OUT/'taut_search.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
 print(len(records),rec,flush=True);return score
for x in [[5,7,1000,800],[5,7,1500,1000],[4.5,7.5,1000,800],[5.5,7.5,1000,1000],[4.5,7,800,1000]]:evaluate(x)
for seed in sorted(records,key=lambda r:r['score'])[:1]:
 minimize(evaluate,seed['x'],method='Nelder-Mead',bounds=[(3.5,7.5),(4,8),(0,2000),(0,1500)],options={'maxiter':45,'xatol':.03,'fatol':.002})
if best is None:raise RuntimeError('No all-taut candidate passed coarse screens')
verified=[]
for cand in sorted([r for r in records if r.get('margin',-1)>=0],key=lambda r:-r['ground']['upper_actual_tension_sum_N'])[:8]:
 reports={};passed=True
 for label in ['ground','cruise']:
  r,rows=run(cand['x'],label=='ground',mesh=6);reports[label]=r
  passed &= min(screens(r))>=0 and min(w['tension_N'] for w in r['wire_states'] if 'guy' in w['kind'])>=10
 verified.append(dict(candidate=cand,reports=reports,passed=bool(passed)))
 if passed:break
save('taut_verification.json',verified)
passing=[r for r in verified if r['passed']]
if not passing:raise RuntimeError('No all-taut candidate passed refined screens')
win=passing[0];save('taut_result.json',win)
for label in ['ground','cruise']:
 r,rows=run(win['candidate']['x'],label=='ground',mesh=6);save('taut_'+label+'.json',r);write_csv(OUT/('taut_'+label+'.csv'),rows)
x=win['candidate']['x'][:2]+[0,0]
r,rows=run(x,True,mesh=6);save('taut_positions_zero_pretension_ground.json',r);write_csv(OUT/'taut_positions_zero_pretension_ground.csv',rows)
save('taut_status.json',dict(status='completed',evaluations=len(records),design=win['candidate']['x']))
