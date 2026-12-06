"""Render verified opposing-guy results and their assumptions."""
import json,html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from optimize_upper_guys import OUT,save,WING

def load(name):return json.loads((OUT/name).read_text())
def main():
 win=load('taut_result.json');x=win['candidate']['x'];g=load('taut_ground.json');c=load('taut_cruise.json');b=load('baseline_ground.json');z=load('taut_positions_zero_pretension_ground.json')
 cases=[('Lower guys only',b),('Upper guys, zero reference pretension',z),('Optimized all-taut preload',g)]
 wires=[]
 for wg,wc in zip([w for w in g['wire_states'] if 'guy' in w['kind']],[w for w in c['wire_states'] if 'guy' in w['kind']]):
  wires.append(dict(kind=wg['kind'],station_m=wg['station_m'],diameter_mm=wg['diameter_mm'],ground_tension_N=wg['tension_N'],cruise_tension_N=wc['tension_N'],ground_stress_MPa=wg['stress_MPa'],cruise_stress_MPa=wc['stress_MPa'],rest_length_m=wg['unstretched_length_m']))
 summary=dict(upper_stations_m=dict(front=x[0],rear=x[1]),reference_preloads_N=dict(front=x[2],rear=x[3]),actual_upper_ground_tension_sum_each_half_N=g['metrics']['upper_actual_tension_sum_N'],actual_upper_cruise_tension_sum_each_half_N=c['metrics']['upper_actual_tension_sum_N'],mass_kg=g['modeled_mass_kg'],component_mass=g['component_mass'],ground_comparison=[dict(case=n,**r['metrics'],front_tip_m=r['tip_up_m']) for n,r in cases],ground_buckling_multiplier=g['frozen_state_buckling_multiplier'],cruise_buckling_multiplier=c['frozen_state_buckling_multiplier'],ground_max_twist_deg=g['metrics']['max_twist_deg'],cruise_max_twist_deg=c['metrics']['max_twist_deg'],wire_table=wires,extra_drag_power_at_original_speed_W=c['metrics']['total_drag_power_at_reference_speed_W']-250,cruise_speed_m_s=WING['cruise']['speed_m_s'],cruise_lift_N=WING['cruise']['lift_N'],limitations=load('config.json')['limitations'])
 save('summary.json',summary)
 fig,ax=plt.subplots(2,2,figsize=(14,10))
 for label,filename,col in [('Lower only','baseline_ground.csv','tab:gray'),('Upper, no reference pretension','taut_positions_zero_pretension_ground.csv','tab:blue'),('All-taut optimized preload','taut_ground.csv','tab:orange')]:
  r=np.genfromtxt(OUT/filename,delimiter=',',names=True)
  for j,key in enumerate(['main_up_m','rear_up_m']):
   ax[0,0].plot(r['y_m'],r[key]*1000,'-' if j==0 else '--',color=col,label=label+(' front' if j==0 else ' rear'))
   if label!='Lower only':ax[0,1].plot(r['y_m'],r[key]*1000,'-' if j==0 else '--',color=col,label=label+(' front' if j==0 else ' rear'))
  if label!='Lower only':ax[1,0].plot(r['y_m'],r['section_twist_deg'],color=col,label=label+' at rest')
 cr=np.genfromtxt(OUT/'taut_cruise.csv',delimiter=',',names=True);ax[1,0].plot(cr['y_m'],cr['section_twist_deg'],'--',color='tab:orange',label='Optimized, cruise')
 ax[0,0].set(title='Ground sag including covering',ylabel='Vertical displacement (mm)',xlabel='Half-span station (m)')
 ax[0,1].set(title='Ground shape with upper guys: detail',ylabel='Vertical displacement (mm)',xlabel='Half-span station (m)')
 ax[1,0].set(title='Elastic incidence change',ylabel='Section twist (deg)',xlabel='Half-span station (m)')
 positions=np.arange(len(wires));ax[1,1].bar(positions-.18,[w['ground_stress_MPa'] for w in wires],.36,label='At rest');ax[1,1].bar(positions+.18,[w['cruise_stress_MPa'] for w in wires],.36,label='Cruise');ax[1,1].axhline(200,color='red',ls='--',label='Provisional 200 MPa screen')
 ax[1,1].set(xticks=positions,xticklabels=[w['kind'].replace('_guy','').replace('_',' ')+'\n'+f"{w['station_m']:.2f} m" for w in wires],ylabel='Wire stress (MPa)',title='One half-wing; mirrored on the other side')
 for a in ax.flat:a.grid(alpha=.25);a.legend(fontsize=8)
 fig.suptitle('Opposing guys: highest verified all-taut preload found\nIdeal one-way structural screen; no skin stiffness or mast/hardware mass',fontsize=13)
 fig.tight_layout();fig.savefig(OUT/'all_taut_comparison.png',dpi=180)
 def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
 content='<h1>Upper-guy preload study</h1><p>Highest independently mesh-refined all-taut candidate found. Local constrained optimization, not a proven global maximum or flight-qualified allowable.</p>'
 content+=f'<p>Upper anchors: midplane, z=+1 m relative to front root; existing lower anchors z=−1.5 m. Front upper: {x[0]:.3f} m, 2 mm. Rear upper: {x[1]:.3f} m, 1.75 mm. Mirrored on both sides. All external guys retain at least 10 N at rest and at the frozen cruise load. Lower positions and diameters retained.</p>'
 content+=table(['Ground case','Maximum downward sag (mm)','Maximum upward bow (mm)','Maximum elastic section twist (deg)'],[[n,f"{-r['metrics']['min_up_m']*1000:.1f}",f"{r['metrics']['max_up_m']*1000:.1f}",f"{r['metrics']['max_twist_deg']:.2f}"] for n,r in cases])
 content+='<p>The lower-only result has large rotations outside this model’s accuracy range; treat it as a support deficiency indicator, not an accurate final shape.</p>'
 content+=table(['Wire','Station m','Diameter mm','Rest tension N','Cruise tension N','Rest stress MPa','Cruise stress MPa'],[[w['kind'],f"{w['station_m']:.3f}",w['diameter_mm'],f"{w['ground_tension_N']:.1f}",f"{w['cruise_tension_N']:.1f}",f"{w['ground_stress_MPa']:.1f}",f"{w['cruise_stress_MPa']:.1f}"] for w in wires])
 content+=f"<p>Ideal frozen-state global buckling multipliers: ground {g['frozen_state_buckling_multiplier']:.3f}; cruise {c['frozen_state_buckling_multiplier']:.3f}. Required ≥2; these are not safety factors. The candidate passes the relaxed 5° twist screen, not the strict 2° screen.</p>"
 content+=table(['Mass component','kg'],[[r['component'],f"{r['mass_kg']:.4f}"] for r in g['component_mass']]+[['Total',f"{g['modeled_mass_kg']:.4f}"]])
 content+=f"<p>Study covering is {next(r['mass_kg'] for r in g['component_mass'] if 'covering' in r['component'])/g['metrics']['covering_area_m2']*1000:.0f} g/m² over both contour surfaces: {g['metrics']['covering_area_m2']:.3f} m². Its weight and gravity moment are included, stiffness excluded. Glue, fittings, adapters and anchor/mast mass are excluded.</p>"
 content+=f"<p>Cruise screening holds original speed {WING['cruise']['speed_m_s']:.4f} m/s and lift {WING['cruise']['lift_N']:.2f} N. Circular-wire Cd=1.2 drag is included as endpoint forces; total aerodynamic power at that speed is approximately {c['metrics']['total_drag_power_at_reference_speed_W']:.1f} W, rather than 250 W. No coupled aerodynamic or new power-constrained cruise solve is claimed.</p>"
 content+='<p>Reference preloads are rest-length settings calculated against the undeformed geometry, not measured ground tensions. Actual ground and cruise tensions above come from nonlinear equilibrium. Lower reference increments balance upper vertical force and spanwise moment; this is a restricted rigging parameterization.</p>'
 content+='<ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in summary['limitations'])+'</ul><img src="all_taut_comparison.png" style="width:100%;max-width:1400px">'
 (OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Upper guy preload study</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:16px}td,th{padding:9px;border:1px solid #ccc;text-align:left}table{border-collapse:collapse;margin:20px 0}</style>'+content)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
