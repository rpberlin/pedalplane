"""Draw actual tube-centred section stacking from the selected structural models.

Unloaded geometry at the analysis pitch/incidence; no elastic deflections added.
Uses physical tube diameters, camber lines and the same section transformations
as the structural solvers, rather than a cosmetic common quarter-chord pivot.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from wing_structure import ROOT,Settings,tube_layout,section_polygon,circle_clearance,write_csv
from wing_drag_truss import make_model
from propeller_structure import geometry_at,surfaces


COLORS=plt.get_cmap('turbo')(np.linspace(.06,.94,9))


def transform(beta):
    b=np.deg2rad(beta)
    return np.array([[np.cos(b),np.sin(b)],[-np.sin(b),np.cos(b)]])


def wing_section(definition,base,tubes,r):
    p,c,twist,foil=section_polygon(definition,r)
    n=len(p)//2;x=p[:n,0];cam=(p[:n,1]+p[n:,1][::-1])/2
    f=float(np.interp(r,base['geometry_samples_m'],base['front_fraction']))
    center=np.array([f,np.interp(f,x,cam)])
    rotation=transform(twist+definition['cruise']['aircraft_incidence_deg'])
    points=(p-center)*c@rotation.T
    camber=(np.column_stack([x,cam])-center)*c@rotation.T
    chord=(np.array([[0.,0.],[1.,0.]])-center)*c@rotation.T
    rear=(np.array([.7,np.interp(.7,x,cam)])-center)*c@rotation.T
    physical=[t for t in tubes if t.start_m-1e-9<=r<=t.end_m+1e-9]
    rings=[dict(center=[0.,0.],od=t.od_m,id=t.id_m,kind='Front',name=t.name) for t in sorted(physical,key=lambda t:-t.od_m)]
    rings.append(dict(center=rear.tolist(),od=.020,id=.019,kind='Rear',name='continuous rear'))
    front_clearance=2*c*circle_clearance(p,center)
    rear_clearance=2*c*circle_clearance(p,np.array([.7,np.interp(.7,x,cam)]))
    return dict(station_m=float(r),chord_m=c,twist_deg=twist,analysis_angle_deg=twist+definition['cruise']['aircraft_incidence_deg'],
        label=f'y={r:g} m',foil=foil,front_fraction=f,rear_fraction=.7,points=points,camber=camber,chord=chord,rings=rings,
        front_available_mm=front_clearance*1000,rear_available_mm=rear_clearance*1000,rear_x_m=rear[0],rear_z_m=rear[1],
        front_axis_offset_x_m=-float((center*c@rotation.T)[0]),front_axis_offset_z_m=-float((center*c@rotation.T)[1]))


def prop_section(profiles,r,axis,tube):
    p,_,_,clearance,c,beta,j,f=geometry_at(profiles,r,axis)
    n=len(p)//2;cam=(p[:n,1]+p[n:,1][::-1])/2
    points=p*c@transform(beta).T
    camber=np.column_stack([p[:n,0],cam])*c@transform(beta).T
    # Recover the camber-line axis height in the normalized source coordinates.
    a,b=profiles[j-1:j+1]
    x,ua,la=surfaces(a['airfoil']);_,ub,lb=surfaces(b['airfoil'])
    zaxis=float(np.interp(axis,x,((1-f)*(ua+la)+f*(ub+lb))/2))
    chord=(np.array([[-axis,-zaxis],[1-axis,-zaxis]])*c)@transform(beta).T
    foil=Path(a['airfoil'] if f<.5 else b['airfoil']).stem.upper()
    if 1e-9<f<1-1e-9 and a['airfoil']!=b['airfoil']:foil=f"{Path(a['airfoil']).stem.upper()}–{Path(b['airfoil']).stem.upper()}"
    return dict(station_m=float(r),chord_m=c,twist_deg=beta,analysis_angle_deg=beta,label=f'r={r:.4f} m',foil=foil,
        front_fraction=axis,points=points,camber=camber,chord=chord,
        rings=[dict(center=[0.,0.],od=tube['od_m'],id=tube['id_m'],kind='Spine',name='continuous 3 m')],
        front_available_mm=2*clearance*c*1000,
        front_axis_offset_x_m=float(chord[0,0]),front_axis_offset_z_m=float(chord[0,1]))


def rings(ax,section,color=None):
    for ring in section['rings']:
        center=np.array(ring['center'])*1000
        col=color if color is not None else ('#202b36' if ring['kind']!='Rear' else '#c24b35')
        ax.add_patch(Circle(center,ring['od']*500,facecolor='none',edgecolor=col,lw=1.6,zorder=6))
        ax.add_patch(Circle(center,ring['id']*500,facecolor='none',edgecolor=col,lw=.8,alpha=.7,zorder=6))
        if ring.get('clearance_m'):
            ax.add_patch(Circle(center,ring['od']*500+ring['clearance_m']*1000,
                facecolor='none',edgecolor='#77964a',linestyle='--',lw=.8,zorder=5))
        ax.plot(*center,'+',color=col,ms=5,zorder=7)


def panels(sections,output,title,zlabel,wing=False):
    fig,axes=plt.subplots(3,3,figsize=(17,9),layout='constrained')
    allpoints=np.vstack([s['points']*1000 for s in sections]);lo=allpoints.min(axis=0);hi=allpoints.max(axis=0)
    margin=np.maximum((hi-lo)*.08,10.)
    for i,(ax,s) in enumerate(zip(axes.flat,sections)):
        p=s['points']*1000;cam=s['camber']*1000;ch=s['chord']*1000
        ax.fill(p[:,0],p[:,1],color=COLORS[i],alpha=.10)
        ax.plot(p[:,0],p[:,1],color=COLORS[i],lw=1.5)
        ax.plot(cam[:,0],cam[:,1],'--',color='#14856c',lw=1.)
        ax.plot(ch[:,0],ch[:,1],':',color='#7d8790',lw=.8)
        rings(ax,s)
        front=[r for r in s['rings'] if r['kind']!='Rear']
        tube_text=' + '.join(f"{r['od']*1000:g}/{r['id']*1000:g}" for r in front) if front else 'rigid tip collector; no front tube'
        if wing:
            rear_rings=[r for r in s['rings'] if r['kind']=='Rear']
            tube_text+='; rear '+' + '.join(f"{r['od']*1000:g}/{r['id']*1000:g}" for r in rear_rings)+' mm'
        else:tube_text+=' mm'
        name=s['foil'] if not wing else s['foil'].replace('.dat','').upper()
        if wing and '→' in name:
            name=name.split(' (')[0]
        ax.set_title(f"{s['label']} · c={s['chord_m']*1000:.1f} mm · β={s['analysis_angle_deg']:.2f}°\n{tube_text}",fontsize=9)
        ax.set(xlim=(lo[0]-margin[0],hi[0]+margin[0]),ylim=(lo[1]-margin[1],hi[1]+margin[1]),
            xlabel='Aft of primary spine (mm)',ylabel=zlabel)
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.18);ax.tick_params(labelsize=8)
    handles=[Line2D([0],[0],color='#14856c',ls='--',label='Camber line'),Line2D([0],[0],color='#7d8790',ls=':',label='Chord line'),
        Line2D([0],[0],color='#202b36',label='Primary tube outer / inner walls')]
    if wing:handles.append(Line2D([0],[0],color='#c24b35',label='Rear tube outer / inner walls'))
    if any(r.get('clearance_m') for s in sections for r in s['rings']):
        handles.append(Line2D([0],[0],color='#77964a',ls='--',label='2 mm skin-clearance envelope'))
    fig.legend(handles=handles,loc='outside lower center',ncol=len(handles),fontsize=9)
    fig.suptitle(title+'\nUnloaded structural-model stacking · every panel has the same millimetre scales',fontsize=13)
    for ext in ['png','svg']:fig.savefig(output.with_suffix('.'+ext),dpi=180)
    plt.close(fig)


def overview(sections,dense,output,title,zlabel,wing=False):
    fig,(ax,plan)=plt.subplots(1,2,figsize=(16,7),layout='constrained',gridspec_kw={'width_ratios':[1.1,1.]})
    for i,s in enumerate(sections):
        p=s['points']*1000;cam=s['camber']*1000
        foil=s['foil'] if not wing else ''
        label=' · '.join([s['label']]+([foil] if foil else [])+[f"c={s['chord_m']*1000:.0f} mm",f"β={s['analysis_angle_deg']:.1f}°"])
        ax.plot(p[:,0],p[:,1],color=COLORS[i],lw=1.3,label=label)
        ax.plot(cam[:,0],cam[:,1],'--',color=COLORS[i],lw=.7,alpha=.5)
        if wing:rings(ax,s,color=COLORS[i])
    if not wing:rings(ax,sections[0])
    ax.set(xlabel='Aft of primary spine (mm)',ylabel=zlabel,title='Sections viewed along the primary spine')
    ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.2)
    ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.55 if wing else -.13),ncol=2)
    y=np.array([s['station_m'] for s in dense]);leading=np.array([s['points'][:,0].min()*1000 for s in dense]);trailing=np.array([s['points'][:,0].max()*1000 for s in dense])
    if wing:
        plan.fill_between(y,leading,trailing,color='#e7eef4');plan.plot(y,leading,color='#496b83',lw=1);plan.plot(y,trailing,color='#496b83',lw=1)
        diam=np.array([max([r['od'] for r in s['rings'] if r['kind']=='Front'],default=0.) for s in dense])*1000
        plan.fill_between(y,-diam/2,diam/2,color='#202b36',alpha=.8,label='Front tube, physical OD')
        rear=np.array([s['rear_x_m']*1000 for s in dense])
        rear_radius=np.array([max(r['od'] for r in s['rings'] if r['kind']=='Rear')*500 for s in dense])
        plan.fill_between(y,rear-rear_radius,rear+rear_radius,color='#c24b35',alpha=.8,label='Rear tube, physical OD')
        plan.plot(y[diam==0],np.zeros(np.sum(diam==0)),':',color='#202b36',lw=2,label='Rigid tip collector; no front tube')
        for i,s in enumerate(sections):
            plan.plot([s['station_m']]*2,[s['points'][:,0].min()*1000,s['points'][:,0].max()*1000],color=COLORS[i],lw=.8)
        plan.set_xlabel('Half-span (m; opposite half is mirrored)')
    else:
        for sign in [1,-1]:
            yy=sign*y;plan.fill_between(yy,sign*leading,sign*trailing,color='#e7eef4')
            plan.plot(yy,sign*leading,color='#496b83',lw=1);plan.plot(yy,sign*trailing,color='#496b83',lw=1)
            for i,s in enumerate(sections):plan.plot([sign*s['station_m']]*2,[sign*s['points'][:,0].min()*1000,sign*s['points'][:,0].max()*1000],color=COLORS[i],lw=.8)
        radius=sections[0]['rings'][0]['od']*500
        plan.fill_between([-1.5,1.5],-radius,radius,color='#202b36',alpha=.8,label='Continuous 22/20 × 3000 mm tube')
        plan.axvspan(-.5,.5,color='#ae966e',alpha=.12,label='1 m aerodynamic hub cutout')
        plan.set_xlabel('Signed radius from shaft axis (m)')
    plan.set(ylabel='Aft coordinate in plan view (mm)',title='Plan view · span and chord use separate scales')
    plan.grid(alpha=.2);plan.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.13))
    fig.suptitle(title+'\nSolid outlines: actual chord and analysis pitch · dashed curves: camber lines · unloaded geometry',fontsize=13)
    for ext in ['png','svg']:fig.savefig(output.with_suffix('.'+ext),dpi=180)
    plt.close(fig)


def serial_rows(sections):
    rows=[]
    for s in sections:
        row={k:v for k,v in s.items() if k not in ['points','camber','chord','rings']}
        row['physical_tubes']='; '.join(f"{r['kind']} {r['od']*1000:g}/{r['id']*1000:g} mm" for r in s['rings'])
        row['rear_center_x_mm']=s.get('rear_x_m',0.)*1000;row['rear_center_z_mm']=s.get('rear_z_m',0.)*1000
        rows.append(row)
    return rows


def main():
    base=ROOT/'results/overnight_design/2026-12-01';out=base/'spine_alignment';out.mkdir(exist_ok=True)
    summary=json.loads((base/'summary.json').read_text());winning=summary['best_verified_propeller']
    design_path=Path(winning['verification_path']).with_name('design.json');prop=json.loads(design_path.read_text())
    tube=winning['refined_structure']['tube'];profiles=prop['best']['profiles'];axis=winning['refined_structure']['axis_fraction']
    prop_sections=[prop_section(profiles,p['radius_m'],axis,tube) for p in profiles]
    prop_dense=[prop_section(profiles,float(r),axis,tube) for r in np.linspace(.5,1.5,161)]
    panels(prop_sections,out/'propeller_sections','Selected 3 m propeller · 22/20 mm spine at 0.30c on the camber line','Axial toward thrust + (mm)')
    overview(prop_sections,prop_dense,out/'propeller_alignment','Propeller · nine design profiles on one continuous 3 m spine','Axial toward thrust + (mm)')
    snapshot=base/'source_snapshot';wing=json.loads((snapshot/'results/wing_design/20m_3deg_washout/wing.json').read_text())
    structural=json.loads((snapshot/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json').read_text())
    structural['source_loads']=str(snapshot/structural['source_loads'])
    geometry=make_model(wing,structural,2,1.5);tubes=tube_layout(Settings(**structural['settings']))
    stations=sorted([s['span_fraction']*wing['span_m']/2 for s in wing['sections']]+[9.,9.75])
    wing_sections=[wing_section(wing,geometry,tubes,r) for r in stations]
    wing_dense=[wing_section(wing,geometry,tubes,float(r)) for r in np.unique(np.r_[np.linspace(0,10,241),[t.end_m for t in tubes],[t.start_m for t in tubes]])]
    panels(wing_sections,out/'wing_sections','Selected two-spine wing · straight front spine; rear 20/19 mm spine at 0.70c','Up (mm)',True)
    overview(wing_sections,wing_dense,out/'wing_alignment','Wing · nine display sections on the two-spine structural stacking','Up (mm)',True)
    write_csv(out/'propeller_profiles.csv',serial_rows(prop_sections));write_csv(out/'wing_profiles.csv',serial_rows(wing_sections))
    meta=dict(propeller_source=str(design_path),wing_source=str(snapshot/'results/wing_design/20m_3deg_washout/wing.json'),
        wing_structure_source=summary['best_verified_wing_2deg']['source'],
        conventions=['Unloaded geometry: elastic cruise displacement and twist are not included.',
            'Prop pitch and wing twist plus aircraft incidence use the structural solvers rotation about +radial/span axis.',
            'Prop tube centre is at 0.3c on the camber line; wing rear at 0.7c on camber.',
            'Wing front fractions reproduce the prior 0.1c forward shift used in the two-spine structural solver.',
            'Profile translations align the front tube centres; original C/5 offset fields are not applied again by the structural model.',
            'Wing rear centreline follows profile camber, chord and pitch and is not constrained to a single straight line.',
            'Physical nested front tubes are drawn at overlap sections; solver does not add their stiffness.',
            'The wing front tube ends at 9.788m; its last 212mm is the assumed rigid load collector.',
            'Cross-section axes have equal physical scales; plan-view span/chord axes have different labelled scales.'],
        wing_front_fit_failures=[s['station_m'] for s in wing_sections if any(r['od']*1000>s['front_available_mm']+1e-6 for r in s['rings'] if r['kind']=='Front')],
        wing_rear_fit_failures=[s['station_m'] for s in wing_sections if s['rear_available_mm']<20],
        prop_min_available_diameter_mm=min(s['front_available_mm'] for s in prop_dense),
        wing_rear_x_range_mm=[min(s['rear_x_m'] for s in wing_dense)*1000,max(s['rear_x_m'] for s in wing_dense)*1000],
        wing_rear_z_range_mm=[min(s['rear_z_m'] for s in wing_dense)*1000,max(s['rear_z_m'] for s in wing_dense)*1000])
    (out/'geometry_notes.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
