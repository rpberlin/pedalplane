"""Overlay ground and cruise shapes for saved guy rest lengths and current covering."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from optimize_upper_guys import make,run,SOURCE,OUT,WING
from wing_structure import write_csv


def main():
    folder=OUT/'oralight_ground_cruise';folder.mkdir(exist_ok=True)
    rig=json.loads((OUT/'rigging.json').read_text())
    x=json.loads((OUT/'taut_result.json').read_text())['candidate']['x']
    # Confirm that reconstructing the reference preload reproduces the saved
    # physical wire lengths, rather than retuning tensions for the lighter skin.
    model,_,_=make(x,ground=True,mesh=9)
    for saved in rig['external_guys']:
        kind=saved['spine']+('_upper_guy' if saved['anchor_xyz_m'][2]>0 else '_guy')
        wire=next(w for w in model['wires'] if w['kind']==kind and abs(w['station']-saved['station_m'])<1e-8)
        if abs(wire['L0']-saved['unstretched_length_m'])>1e-10:raise ValueError('Saved guy rest length mismatch')
    reports={};profiles={}
    for label in ['ground','cruise']:
        report,rows=run(x,ground=label=='ground',mesh=9)
        (folder/(label+'.json')).write_text(json.dumps(report,indent=2)+'\n')
        write_csv(folder/(label+'.csv'),rows)
        reports[label]=report;profiles[label]=rows
        print(label,report['metrics'],flush=True)
    fig,ax=plt.subplots(figsize=(13,5.8))
    for state,color in [('ground','tab:blue'),('cruise','tab:orange')]:
        rows=profiles[state];y=np.array([r['y_m'] for r in rows])
        for spine,key,style in [('Front','main_up_m','-'),('Rear','rear_up_m','--')]:
            dz=np.array([r[key] for r in rows])*1000
            ax.plot(np.r_[-y[:0:-1],y],np.r_[dz[:0:-1],dz],style,color=color,lw=2,
                    label=('At rest' if state=='ground' else 'Cruise')+' — '+spine.lower()+' spine')
    ax.axhline(0,color='black',lw=.8,label='Undeformed reference')
    ax.axvline(0,color='gray',lw=.7)
    ax.set(xlabel='Spanwise position from midplane (m)',ylabel='Vertical displacement (mm; positive upward)',xlim=(-10,10),
           title='Wing deflection at rest and in cruise — same preloaded guy rest lengths\nORALIGHT opaque 48 g/m²; front upper guys ±4.06 m, rear upper guys ±7.21 m')
    ax.set_xticks(np.arange(-10,11,1));ax.grid(alpha=.25);ax.legend(loc='lower center',ncol=3,fontsize=9)
    fig.text(.5,.015,'Cruise: frozen aerodynamic loads at 10.07 m/s and 924.85 N lift; approximately 282 W including guys.\nIdeal one-way structural model; covering weight included, skin stiffness and cable catenary omitted.',ha='center',fontsize=9,color='#444444')
    fig.tight_layout(rect=(0,.08,1,1));fig.savefig(folder/'ground_cruise_overlay.png',dpi=190);fig.savefig(folder/'ground_cruise_overlay.svg')
    summary=dict(covering=reports['ground']['covering'],mass_kg=reports['ground']['modeled_mass_kg'],
        source_rigging=str((OUT/'rigging.json').resolve()),same_wire_rest_lengths_verified=True,
        cruise_speed_m_s=WING['cruise']['speed_m_s'],cruise_lift_N=WING['cruise']['lift_N'],
        states={state:dict(**report['metrics'],front_tip_vertical_m=profiles[state][-1]['main_up_m'],
            rear_tip_vertical_m=profiles[state][-1]['rear_up_m'],buckling_multiplier=report['frozen_state_buckling_multiplier'],
            all_external_guys_taut=all(not w['slack'] for w in report['wire_states'] if 'guy' in w['kind'])) for state,report in reports.items()})
    (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    current_rig=dict(rig);current_rig['covering_areal_density_kg_m2']=.048
    for wire in current_rig['external_guys']:
        kind=wire['spine']+('_upper_guy' if wire['anchor_xyz_m'][2]>0 else '_guy')
        for state,key in [('ground','actual_ground_tension_N'),('cruise','actual_cruise_tension_N')]:
            wire[key]=next(w['tension_N'] for w in reports[state]['wire_states'] if w['kind']==kind and abs(w['station_m']-wire['station_m'])<1e-8)
    (folder/'rigging.json').write_text(json.dumps(current_rig,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
