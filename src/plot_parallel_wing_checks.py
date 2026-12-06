"""Clearance and structural plots for a completed parallel-spine wing design."""
import json
import numpy as np
import matplotlib.pyplot as plt
from wing_structure import ROOT,Settings,tube_layout,write_csv,section_polygon
from parallel_wing_geometry import prepare_sections,signed_clearances,tube_radius,rotation
from optimize_parallel_wing import draw


def main():
    out=ROOT/'results/wing_design/20m_parallel_spines_monotone'
    wing=json.loads((out/'wing.json').read_text());structure=json.loads((out/'structure_input.json').read_text())
    baseline=json.loads((ROOT/'results/wing_design/20m_3deg_washout/wing.json').read_text())
    y,p=prepare_sections(wing,1001,401);geometry=wing['spine_geometry'];rear=np.array(geometry['rear_center_xz_m'])
    rear_r=np.array([tube_radius(geometry['rear_tubes'],r) for r in y]);gap=signed_clearances(p,rear)-rear_r
    rows=[]
    for r,clearance,radius in zip(y,gap,rear_r):
        _,c,beta,_=section_polygon(wing,float(r));sections=wing['sections']
        offset=np.array([np.interp(r/10,[s['span_fraction'] for s in sections],[s['offset_xz_m'][k] for s in sections]) for k in [0,1]])
        local=(rear-offset)@rotation(beta)/c+np.array([.2,0.])
        rows.append(dict(y_m=float(r),rear_x_over_c=float(local[0]),rear_z_over_c=float(local[1]),rear_tube_od_mm=radius*2000,skin_clearance_mm=clearance*1000))
    write_csv(out/'rear_clearance.csv',rows)
    if min(gap)<.002-1e-8:raise ValueError('Dense 1001-point geometric validation failed the requested 2 mm clearance.')
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    axes[0].plot(y,gap*1000);axes[0].axhline(2,color='tab:red',ls='--',label='Required 2 mm')
    axes[0].set(xlabel='Half-span (m)',ylabel='Rear tube wall to nearest skin (mm)');axes[0].legend()
    axes[1].plot(y,[r['rear_x_over_c'] for r in rows]);axes[1].set(xlabel='Half-span (m)',ylabel='Rear axis location x/c')
    for ax in axes:ax.grid(alpha=.25)
    fig.suptitle('Straight aft spine: clearance over 1001 span samples and variable local chord fraction')
    fig.savefig(out/'clearance.png',dpi=180);plt.close(fig)
    t=np.genfromtxt(out/'structural_spanwise_refined.csv',delimiter=',',names=True)
    refined=json.loads((out/'structure_refined.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    axes[0,0].plot(t['y_m'],t['main_up_m'],label='Forward');axes[0,0].plot(t['y_m'],t['rear_up_m'],label='Aft');axes[0,0].legend()
    axes[0,0].set(xlabel='Half-span (m)',ylabel='Vertical displacement (m)')
    axes[0,1].plot(t['y_m'],t['section_twist_deg']);axes[0,1].axhline(2,color='tab:red',ls='--');axes[0,1].axhline(-2,color='tab:red',ls='--')
    axes[0,1].set(xlabel='Half-span (m)',ylabel='Elastic section twist (deg)')
    tubes=tube_layout(Settings(**structure['settings']));mid=np.linspace(0,9.9999,1001)
    ei=[];rear_ei=[]
    for r in mid:
        main=[tt for tt in tubes if tt.start_m<=r<tt.end_m]
        ei.append(max([tt.I for tt in main],default=np.nan)*52e9)
        present=[tt for tt in geometry['rear_tubes'] if tt['start_m']<=r<tt['start_m']+tt['length_m']]
        tt=max(present,key=lambda a:a['od_m']);rear_ei.append(np.pi*(tt['od_m']**4-tt['id_m']**4)/64*52e9)
    axes[1,0].plot(mid,ei,label='Forward');axes[1,0].plot(mid,rear_ei,label='Aft');axes[1,0].set_yscale('log');axes[1,0].legend()
    axes[1,0].set(xlabel='Half-span (m)',ylabel='EI (N m²)')
    mass=refined['component_mass'];axes[1,1].barh([r['component'] for r in mass],[r['mass_kg'] for r in mass]);axes[1,1].set_xlabel('Both half-wings: component mass (kg)')
    for ax in axes.flat:ax.grid(alpha=.2)
    fig.suptitle('Reoptimized parallel-spine wing: refined structural screen at the new 250 W cruise point')
    fig.savefig(out/'structure.png',dpi=180);plt.close(fig)
    draw(wing,structure,out,baseline)
    check=dict(dense_samples=len(y),minimum_rear_skin_clearance_mm=float(min(gap)*1000),
        critical_span_station_m=float(y[np.argmin(gap)]),rear_chord_fraction_range=[min(r['rear_x_over_c'] for r in rows),max(r['rear_x_over_c'] for r in rows)])
    (out/'dense_geometry_verification.json').write_text(json.dumps(check,indent=2)+'\n');print(json.dumps(check,indent=2))


if __name__=='__main__':main()
