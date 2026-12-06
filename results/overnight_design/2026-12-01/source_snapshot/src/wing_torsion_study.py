"""Two-spine torsion benchmark: rear-spine guy wires and stiffness sensitivity."""
import json
import numpy as np
import matplotlib.pyplot as plt
from wing_frame_3d import create_model,solve_model,ROOT,write_csv
from wing_structure import section_polygon


def add_rear_guys(model,diameter,stations):
    area=np.pi*diameter**2/4
    mass=0.
    for station in stations:
        i=int(np.argmin(abs(model['y']-station))); node=model['rear'][i]
        anchor=np.array([0.,0.,-1.5]); length=np.linalg.norm(model['xyz'][node]-anchor)
        model['wires'].append(dict(nodes=(None,node),anchor=anchor,EA=200e9*area,L0=length,
            kind='rear_lift',diameter=diameter,station=station))
        m=length*area*7850; mass+=2*m
        model['force'][node*6+2]-=m/2*model['settings'].gravity_m_s2
    model['mass'].append(dict(component='Additional rear-spine guy wires',mass_kg=mass))


def replace_front_guys(model,diameter,station):
    """Replace both previous front stays with a single stay on each half-wing."""
    for w in model['wires']:
        if w['kind']=='lift':
            m=w['L0']*np.pi*w['diameter']**2/4*7850
            model['force'][w['nodes'][1]*6+2]+=m/2*model['settings'].gravity_m_s2
    model['wires']=[w for w in model['wires'] if w['kind']!='lift']
    model['mass']=[r for r in model['mass'] if not r['component'].startswith('Lift wires at ')]
    i=int(np.argmin(abs(model['y']-station))); node=model['front'][i]
    anchor=np.array([0.,0.,-1.5]); length=np.linalg.norm(model['xyz'][node]-anchor)
    area=np.pi*diameter**2/4; m=length*area*7850
    model['wires'].append(dict(nodes=(None,node),anchor=anchor,EA=200e9*area,L0=length,
        kind='lift',diameter=diameter,station=station))
    model['force'][node*6+2]-=m/2*model['settings'].gravity_m_s2
    model['mass'].append(dict(component='Single front guy per half-wing',mass_kg=2*m))


def main():
    root=ROOT/'results/wing_structure/torsion_study'; root.mkdir(parents=True,exist_ok=True)
    wing=json.loads((ROOT/'results/wing_design/20m_3deg_washout/wing.json').read_text())
    structure=json.loads((ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json').read_text())
    cases=[('baseline',0.,[],1.),('rear_1mm',.001,[5.,7.5],1.),
           ('rear_1p5mm',.0015,[5.,7.5],1.),('rear_2mm',.002,[5.,7.5],1.),
           ('rear_1p5mm_outer',.0015,[5.,7.5,9.],1.),
           ('pair_5m_2mm',.002,[5.],1.),('pair_7p5m_2mm',.002,[7.5],1.),
           ('pair_front5_rear7p5',.002,[7.5],1.),('pair_front7p5_rear5',.002,[5.],1.),
           ('rigid_rib_sensitivity',0.,[],100.)]
    summaries=[]; fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for name,d,stations,rib_factor in cases:
        model=create_model(wing,structure,'dual_alternating',3.5e9,3,3)
        if name.startswith('pair_'):
            front_station={'pair_front5_rear7p5':5.,'pair_front7p5_rear5':7.5}.get(name,stations[0])
            replace_front_guys(model,d,front_station)
        if d: add_rear_guys(model,d,stations)
        # Deliberately hypothetical bound, not a component proposal or mass estimate.
        for b in model['beams']:
            if b['kind']=='rib':
                for key in ['k','EA_over_L']: b[key]*=rib_factor
        folder=root/name; folder.mkdir(exist_ok=True)
        # Reuse completed cases when adding a sensitivity to this study.
        if (folder/'solution.json').exists():
            report=json.loads((folder/'solution.json').read_text())
            table=np.genfromtxt(folder/'spanwise.csv',delimiter=',',names=True)
            rows=[{key:float(row[key]) for key in table.dtype.names} for row in table]
        else:
            report,rows=solve_model(model)
        for i,row in enumerate(rows):
            a,b=model['front'][i],model['rear'][i]; ref=model['xyz'][b]-model['xyz'][a]
            delta=np.array([row['rear_aft_m']-row['main_aft_m'],0.,row['rear_up_m']-row['main_up_m']])
            deformed=ref+delta
            row['section_chord_rotation_deg']=-float(np.rad2deg(np.arctan2(deformed[2],deformed[0])-np.arctan2(ref[2],ref[0])))
        report['case']=name; report['rib_stiffness_factor']=rib_factor
        report['section_tip_rotation_deg']=rows[-1]['section_chord_rotation_deg']
        report['max_section_rotation_deg']=max(abs(r['section_chord_rotation_deg']) for r in rows)
        report['rear_wire_stresses_MPa']=[w['tension_N']/(np.pi*d*d/4)/1e6 for w in report['wire_states'] if w['kind']=='rear_lift']
        write_csv(folder/'spanwise.csv',rows); (folder/'solution.json').write_text(json.dumps(report,indent=2)+'\n')
        summary={k:report[k] for k in ['case','modeled_mass_kg','tip_up_m','tip_twist_deg','section_tip_rotation_deg','max_section_rotation_deg','tangent_positive_definite','rear_wire_stresses_MPa']}
        summary['tip_torsional_stiffness_Nm_per_degree']=1/report['tangent_tip_torsion_compliance_deg_Nm']
        summaries.append(summary); print(json.dumps(summary),flush=True)
        axes[0].plot([r['y_m'] for r in rows],[r['main_twist_y_deg'] for r in rows],label=name)
        axes[1].plot([r['y_m'] for r in rows],[r['section_chord_rotation_deg'] for r in rows],label=name)
    (root/'comparison.json').write_text(json.dumps(summaries,indent=2)+'\n')
    for ax,title in zip(axes,['Main tube material rotation','Section chord rotation from spine translations']):
        ax.set(xlabel='Half-span (m)',ylabel='Change in angle (degrees, nose-up +)',title=title); ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.suptitle('Two-spine torsion benchmark · E=52 GPa, provisional G=3.5 GPa\nFixed aerodynamic loads; rigid-rib case is a hypothetical sensitivity')
    fig.savefig(root/'comparison.png',dpi=180)
    pair_labels={'baseline':'Existing front guys: 5 + 7.5 m',
        'pair_5m_2mm':'Front 5 / rear 5 m', 'pair_7p5m_2mm':'Front 7.5 / rear 7.5 m',
        'pair_front5_rear7p5':'Front 5 / rear 7.5 m',
        'pair_front7p5_rear5':'Front 7.5 / rear 5 m'}
    fig2,ax2=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for name,label in pair_labels.items():
        table=np.genfromtxt(root/name/'spanwise.csv',delimiter=',',names=True)
        ax2[0].plot(table['y_m'],table['section_chord_rotation_deg'],label=label)
        ax2[1].plot(table['y_m'],table['main_up_m'],label=label)
    for ax in ax2:
        ax.set_xlabel('Half-span (m)'); ax.grid(alpha=.25)
    ax2[0].set_ylabel('Elastic section rotation (degrees, nose-up +)')
    ax2[1].set_ylabel('Main-spine rise (m)'); ax2[0].legend(fontsize=8)
    fig2.suptitle('One front and one rear guy per half-wing · new guys both 2 mm\nProvisional G=3.5 GPa, fixed cruise loads · large deformations are diagnostic only')
    fig2.savefig(root/'guy_pairs.png',dpi=180); plt.close(fig2)
    # Separate ideal closed-cell sizing, not a shell/beam equilibrium solution.
    model=create_model(wing,structure,'dual_alternating',3.5e9,3,3)
    y=model['y']; areas=[]; perimeters=[]; tube_gj=[]
    front_fraction=np.array([r['main_fraction'] for r in model['fit']])
    fit_y=np.array([r['y_m'] for r in model['fit']])
    for station in y:
        p,c,_,_=section_polygon(wing,station); n=len(p)//2; x=p[:n,0]
        f=float(np.interp(station,fit_y,front_fraction)); xx=np.linspace(f,.7,101)
        top=np.interp(xx,x,p[:n,1])*c; bottom=np.interp(xx,x,p[n:,1][::-1])*c
        areas.append(float(np.trapz(top-bottom,xx*c)))
        perimeter=np.sum(np.hypot(np.diff(xx*c),np.diff(top)))+np.sum(np.hypot(np.diff(xx*c),np.diff(bottom)))+top[0]-bottom[0]+top[-1]-bottom[-1]
        perimeters.append(perimeter)
        adjacent=[b for b in model['beams'] if b['kind']=='main' and b['nodes'][0]==model['front'][len(tube_gj)]]
        main_gj=adjacent[0]['k'][3,3]*adjacent[0]['length'] if adjacent else 0.
        rear_gj=3.5e9*np.pi*(.020**4-.019**4)/32
        tube_gj.append(main_gj+rear_gj)
    areas=np.array(areas); perimeters=np.array(perimeters)
    nodal=model['force'].reshape(-1,6); xyz=model['xyz']
    torque=nodal[:,4]+xyz[:,2]*nodal[:,0]-xyz[:,0]*nodal[:,2]
    internal=np.array([np.sum(torque[xyz[:,1]>station+1e-8])+.5*np.sum(torque[np.isclose(xyz[:,1],station,atol=1e-8)]) for station in y])
    box_rows=[]
    for t in [.0001,.0002,.0005,.001]:
        gj=4*areas**2/(perimeters/(3.44e9*t))
        theta=float(np.rad2deg(np.trapz(internal/(np.array(tube_gj)+gj),y)))
        box_rows.append(dict(face_and_web_thickness_mm=t*1000,added_mass_kg=float(2*np.trapz(perimeters*t*1500,y)),
            ideal_tip_twist_deg=theta,minimum_box_GJ_Nm2=float(min(gj))))
    (root/'ideal_closed_box.json').write_text(json.dumps(box_rows,indent=2)+'\n')
    print('Ideal closed-cell sizing:',json.dumps(box_rows),flush=True)


if __name__=='__main__': main()
