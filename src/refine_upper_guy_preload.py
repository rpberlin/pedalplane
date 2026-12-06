"""Reduce coarse optimum until independently refined all-taut screens pass."""
import json
from optimize_upper_guys import run,save,OUT,screens,write_csv
v=json.loads((OUT/'taut_verification.json').read_text());base=v[0]['candidate']['x'];trials=[]
def trial(scale,mesh=6):
 x=[*base[:2],base[2]*scale,base[3]*scale];reports={};passed=True
 for label in ['ground','cruise']:
  r,rows=run(x,label=='ground',mesh=mesh);reports[label]=r
  passed &= min(screens(r))>=0 and min(w['tension_N'] for w in r['wire_states'] if 'guy' in w['kind'])>=10
 t=dict(scale=scale,mesh=mesh,candidate=dict(x=x),reports=reports,passed=bool(passed));trials.append(t);save('preload_refinement.json',trials)
 print(scale,mesh,passed,{k:r['frozen_state_buckling_multiplier'] for k,r in reports.items()},flush=True);return t
lo=.8;hi=1.;best=trial(lo)
if not best['passed']:raise RuntimeError('Reduced preload still fails')
for _ in range(4):
 mid=(lo+hi)/2;t=trial(mid)
 if t['passed']:lo=mid;best=t
 else:hi=mid
# Independent further refinement and allow a modest reduction if required.
for scale in [best['scale'],best['scale']*.98,best['scale']*.95]:
 t=trial(scale,mesh=9)
 if t['passed']:best=t;break
else:raise RuntimeError('No candidate passed final mesh')
save('taut_result.json',best)
for label in ['ground','cruise']:
 r,rows=run(best['candidate']['x'],label=='ground',mesh=9);save('taut_'+label+'.json',r);write_csv(OUT/('taut_'+label+'.csv'),rows)
x=best['candidate']['x'][:2]+[0,0]
r,rows=run(x,True,mesh=9);save('taut_positions_zero_pretension_ground.json',r);write_csv(OUT/'taut_positions_zero_pretension_ground.csv',rows)
save('taut_status.json',dict(status='completed',method='Coarse search followed by fine-mesh preload bisection and independent 9/m verification',design=best['candidate']['x']))
