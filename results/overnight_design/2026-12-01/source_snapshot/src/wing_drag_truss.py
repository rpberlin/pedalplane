"""Two-spine chord-plane frame with tension-only steel drag/anti-drag wires.

Planar screening, ideal bonded spar joints and axial-only carbon rib ties.
Not a vertical bending, torsion, aeroelastic or bond-strength solution.
FAA AC65-15A: https://www.faa.gov/documentlibrary/media/advisory_circular/ac_65-15a.pdf
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from wing_structure import (ROOT,Settings,tube_layout,section_polygon,
                            force_axis_center,circle_clearance,write_csv)
from wing_buckling import element_matrices,first_buckling_mode


def frame_element(a,b,EA,EI):
    delta=b-a; L=np.linalg.norm(delta); c,s=delta/L
    R=np.array([[c,s,0],[-s,c,0],[0,0,1.]])
    transform=np.zeros((6,6)); transform[:3,:3]=R; transform[3:,3:]=R
    k=np.zeros((6,6)); bending,_=element_matrices(L,EI,0.)
    k[np.ix_([1,2,4,5],[1,2,4,5])]=bending
    k[np.ix_([0,3],[0,3])]=EA/L*np.array([[1.,-1],[-1,1.]])
    return transform.T@k@transform,transform,L


def tension_equilibrium(K,rows,stiffness,force,fixed):
    """Convex, small-strain tension-only equilibrium with energy line search."""
    free=np.setdiff1d(np.arange(len(K)),fixed)
    k=K[np.ix_(free,free)]; B=rows[:,free]; load=force[free]
    u=np.zeros(len(free))
    def energy(x): return .5*x@k@x+.5*np.sum(stiffness*np.maximum(B@x,0)**2)-load@x
    for iteration in range(150):
        extension=B@u
        tension=stiffness*np.maximum(extension,0)
        gradient=k@u+B.T@tension-load
        if np.max(abs(gradient))<1e-6:
            break
        active=extension>=-1e-14
        tangent=k+B[active].T@(stiffness[active,None]*B[active])
        step=solve(tangent,-gradient,assume_a='pos')
        old=energy(u); length=1.
        for _ in range(40):
            trial=u+length*step
            if energy(trial)<=old+1e-4*length*(gradient@step)+1e-12:
                u=trial; break
            length*=.5
        else: raise ValueError('Tension-only line search failed.')
    else: raise ValueError('Tension-only equilibrium failed to converge.')
    full=np.zeros(len(K)); full[free]=u
    extension=rows@full; tension=stiffness*np.maximum(extension,0)
    return full,tension,float(np.max(abs(gradient))),iteration


def make_model(wing,structure,subdivisions=4,diagonal_diameter_mm=1.):
    settings=Settings(**structure['settings']); tubes=tube_layout(settings)
    half=wing['span_m']/2; end=tubes[-1].end_m
    ribs=np.arange(0,np.floor(end)+.001,1.)
    aero=np.genfromtxt(structure['source_loads'],delimiter=',',names=True)
    order=np.argsort(aero['y_m']); ay=aero['y_m'][order]
    def value(key,y): return .5*(np.interp(y,ay,aero[key][order])+np.interp(-y,ay,aero[key][order]))
    samples=np.unique(np.r_[ribs,np.linspace(0,end,81),end])
    front_fraction=[]; rear_distance=[]; fit=[]; rib_area=[]
    previous=.25
    for y in samples:
        p,c,twist,_=section_polygon(wing,y); n=len(p)//2; x=p[:n,0]
        camber=(p[:n,1]+p[n:,1][::-1])/2
        beta=np.deg2rad(twist+wing['cruise']['aircraft_incidence_deg'])
        present=[t for t in tubes if t.start_m-1e-10<=y<=t.end_m+1e-10]
        od=max([t.od_m for t in present],default=0.)
        center,valid=force_axis_center(p,c,beta,value('lift_N_per_m',y),
            value('profile_drag_N_per_m',y)+value('induced_drag_N_per_m',y),
            value('section_moment_Nm_per_m',y),od/2)
        u=float(center[0]-.1) if valid else previous
        if not 0<u<.7: raise ValueError('Forward spine conflicts with rear spine.')
        previous=u; front_fraction.append(u)
        front=np.array([u,np.interp(u,x,camber)])
        rear=np.array([.7,np.interp(.7,x,camber)])
        separation=c*((rear[0]-front[0])*np.cos(beta)+(rear[1]-front[1])*np.sin(beta))
        rear_distance.append(separation)
        mask=(x>=u)&(x<=.7)
        depth=float(np.min(p[:n,1][mask]-p[n:,1][::-1][mask])*c)
        rib_area.append(.001*depth)
        if np.any(np.isclose(ribs,y)):
            fit.append(dict(y_m=float(y),front_x_over_c=u,rear_x_over_c=.7,
                front_od_mm=od*1000,front_available_diameter_mm=2*c*circle_clearance(p,front)*1000,
                rear_od_mm=20.,rear_available_diameter_mm=2*c*circle_clearance(p,rear)*1000,
                rib_min_depth_m=depth,spar_spacing_m=separation))
    boundaries=sorted(set([0.,end]+list(ribs)+[t.end_m for t in tubes]+[t.start_m for t in tubes]+
                          [w['settings']['attach_y_m'] for w in structure['wires']]))
    locations=np.unique(np.concatenate([np.linspace(a,b,max(2,int(np.ceil((b-a)*subdivisions))+1))
                                       for a,b in zip(boundaries[:-1],boundaries[1:])]))
    count=len(locations)
    rear_x=np.interp(locations,samples,rear_distance)
    coords=np.vstack([np.column_stack([locations,np.zeros(count)]),np.column_stack([locations,rear_x])])
    ndof=len(coords)*3; K=np.zeros((ndof,ndof)); beams=[]; ties=[]
    rear_area=np.pi*(.020**2-.019**2)/4; rear_I=np.pi*(.020**4-.019**4)/64
    rear_length=0.
    for spar in [0,1]:
        for i in range(count-1):
            middle=(locations[i]+locations[i+1])/2
            if spar==0:
                t=max([t for t in tubes if t.start_m<=middle<t.end_m],key=lambda t:t.od_m)
                area,I=t.area,t.I
            else: area,I=rear_area,rear_I
            ni=spar*count+i; nj=ni+1
            k,transform,L=frame_element(coords[ni],coords[nj],settings.E_Pa*area,settings.E_Pa*I)
            dof=np.r_[np.arange(ni*3,ni*3+3),np.arange(nj*3,nj*3+3)]
            K[np.ix_(dof,dof)]+=k
            beams.append(dict(nodes=(ni,nj),dof=dof,transform=transform,length=L,EA=settings.E_Pa*area,EI=settings.E_Pa*I,spar=spar))
            if spar: rear_length+=L
    for y in ribs:
        i=int(np.argmin(abs(locations-y))); j=i+count
        delta=coords[j]-coords[i]; L=np.linalg.norm(delta); direction=delta/L
        B=np.zeros(ndof); B[i*3:i*3+2]=-direction; B[j*3:j*3+2]=direction
        area=float(np.interp(y,samples,rib_area)); stiffness=settings.E_Pa*area/L
        K+=stiffness*np.outer(B,B)
        ties.append(dict(y=float(y),nodes=(i,j),B=B,k=stiffness,length=L,area=area))
    # Both spines tied into a rigid center frame; no joint rotational releases.
    fixed=np.r_[np.arange(3),np.arange(count*3,count*3+3)]
    force=np.zeros(ndof); grounded=np.zeros_like(K)
    for w in structure['wires']:
        i=int(np.argmin(abs(locations-w['settings']['attach_y_m'])))
        force[i*3]-=w['spanwise_compression_N']
        grounded[i*3+1,i*3+1]+=w['tension_N']/w['loaded_length_each_m']
    weights=np.r_[np.diff(locations)[0]/2,(locations[2:]-locations[:-2])/2,np.diff(locations)[-1]/2]
    drag=value('profile_drag_N_per_m',locations)+value('induced_drag_N_per_m',locations)
    drag_force=np.zeros(ndof)
    drag_force[np.arange(count)*3+1]=drag*weights/2
    drag_force[(np.arange(count)+count)*3+1]=drag*weights/2
    return dict(K=K,coords=coords,locations=locations,count=count,beams=beams,ties=ties,
        fixed=fixed,force=force,drag=drag_force,grounded=grounded,ribs=ribs,
        fit=fit,settings=settings,rear_mass_kg=(rear_length+half-end)*rear_area*settings.density_kg_m3*2,
        rear_length_each_m=rear_length+half-end,
        diagonal_area_m2=np.pi*(diagonal_diameter_mm/1000)**2/4,diagonal_diameter_mm=diagonal_diameter_mm,
        geometry_samples_m=samples,front_fraction=np.array(front_fraction))


def geometric_bar(G,coords,i,j,tension):
    delta=coords[j]-coords[i]; L=np.linalg.norm(delta); n=delta/L
    # Positive tension stabilizes, so subtract it from destabilizing G.
    k=-tension/L*(np.eye(2)-np.outer(n,n))
    dof=np.r_[np.arange(i*3,i*3+2),np.arange(j*3,j*3+2)]
    G[np.ix_(dof,dof)]+=np.block([[k,-k],[-k,k]])


def evaluate(model,pattern,drag_sign=1.):
    m=model; coords=m['coords']; ndof=len(coords)*3; count=m['count']
    bars=[]; rows=[]; stiffness=[]
    for bay,(a,b) in enumerate(zip(m['ribs'][:-1],m['ribs'][1:])):
        i=int(np.argmin(abs(m['locations']-a))); j=int(np.argmin(abs(m['locations']-b)))
        pairs=[] if pattern=='none' else [(i,j+count),(i+count,j)] if pattern=='crossed' else [(i,j+count)] if bay%2==0 else [(i+count,j)]
        for ni,nj in pairs:
            delta=coords[nj]-coords[ni]; L=np.linalg.norm(delta); n=delta/L
            B=np.zeros(ndof); B[ni*3:ni*3+2]=-n; B[nj*3:nj*3+2]=n
            rows.append(B); stiffness.append(200e9*m['diagonal_area_m2']/L)
            bars.append(dict(bay=bay,nodes=(ni,nj),length=L,B=B))
    B=np.asarray(rows).reshape(-1,ndof); stiffness=np.array(stiffness)
    load=m['force']+drag_sign*m['drag']
    displacement,tensions,residual,iterations=tension_equilibrium(m['K'],B,stiffness,load,m['fixed'])
    active=tensions>1e-5
    tangent=m['K']+B[active].T@(stiffness[active,None]*B[active])
    G=-m['grounded'].copy(); beam_forces=[]; wire_rows=[]; rib_rows=[]
    for beam in m['beams']:
        local=beam['transform']@displacement[beam['dof']]
        compression=beam['EA']/beam['length']*(local[0]-local[3])
        _,g=element_matrices(beam['length'],beam['EI'],compression)
        local_g=np.zeros((6,6)); local_g[np.ix_([1,2,4,5],[1,2,4,5])]=g
        G[np.ix_(beam['dof'],beam['dof'])]+=beam['transform'].T@local_g@beam['transform']
        beam_forces.append(dict(y_m=float(np.mean(coords[list(beam['nodes']),0])),spar=beam['spar'],compression_N=float(compression)))
    for tie in m['ties']:
        tension=tie['k']*(tie['B']@displacement)
        geometric_bar(G,coords,*tie['nodes'],tension)
        # A crude pin-ended flat-strip weak-axis check, without printed edge support.
        depth=tie['area']/.001
        critical=np.pi**2*m['settings'].E_Pa*depth*.001**3/12/tie['length']**2
        rib_rows.append(dict(y_m=tie['y'],compression_N=float(max(0.,-tension)),
            pin_ended_strip_buckling_N=float(critical),ratio=float(critical/-tension) if tension<0 else None))
    for bar,tension in zip(bars,tensions):
        geometric_bar(G,coords,*bar['nodes'],tension)
        wire_rows.append(dict(bay=bar['bay'],tension_N=float(tension),
            stress_MPa=float(tension/m['diagonal_area_m2']/1e6),slack=bool(tension<=1e-5),
            length_m=bar['length']))
    # Generic three-DOF frame: first_buckling_mode normalizes every other entry;
    # use its eigenvalue only, then renormalize frame modes for plotting.
    factor,mode,eigen_residual=first_buckling_mode(tangent,G,m['fixed'])
    translations=mode.reshape(-1,3)[:,:2]
    mode/=np.max(np.linalg.norm(translations,axis=1))
    diagonal_mass=sum(b['length'] for b in bars)*m['diagonal_area_m2']*7850*2
    ratios=[r['ratio'] for r in rib_rows if r['ratio'] is not None]
    report=dict(pattern=pattern,drag_sign=drag_sign,critical_load_multiplier=factor,
        below_linear_global_threshold=bool(factor is None or factor>1),
        active_diagonals=int(np.sum(active)),total_diagonals_per_halfspan=len(bars),
        max_diagonal_tension_N=float(np.max(tensions,initial=0)),
        max_diagonal_stress_MPa=float(np.max(tensions,initial=0)/m['diagonal_area_m2']/1e6),
        diagonal_mass_total_kg=diagonal_mass,
        max_foreaft_displacement_m=float(np.max(abs(displacement.reshape(-1,3)[:,1]))),
        minimum_rib_strip_buckling_ratio=min(ratios) if ratios else None,
        static_force_residual_N=residual,eigen_equation_relative_residual=eigen_residual,newton_iterations=iterations)
    return report,displacement,mode,beam_forces,wire_rows,rib_rows,bars


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagonal-mm',type=float,default=1.)
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_structure/two_spine_drag_truss')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    structure=json.loads((ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json').read_text())
    wing=json.loads((ROOT/'results/wing_design/20m_3deg_washout/wing.json').read_text())
    model=make_model(wing,structure,4,args.diagonal_mm)
    reports=[]; drawings={}
    for pattern in ['none','alternating','crossed']:
        for sign in [1.,-1.,0.]:
            result=evaluate(model,pattern,sign); report,u,mode,forces,wires,ribs,bars=result
            key=pattern+('_drag' if sign==1 else '_reverse' if sign==-1 else '_compression_only')
            path=args.output/key; path.mkdir(exist_ok=True)
            (path/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
            write_csv(path/'spar_forces.csv',forces); write_csv(path/'rib_compression.csv',ribs)
            if wires: write_csv(path/'diagonals.csv',wires)
            reports.append(dict(case=key,**report))
            drawings[key]=result
            print(json.dumps(reports[-1]),flush=True)
    # Refine the positive-drag alternatives independently.
    finer=make_model(wing,structure,8,args.diagonal_mm)
    refinement={p:evaluate(finer,p,1.)[0] for p in ['none','alternating','crossed']}
    write_csv(args.output/'rib_fit.csv',model['fit'])
    write_csv(args.output/'comparison.csv',reports)
    summary=dict(cases=reports,refinement=refinement,rear_spine_od_mm=20,rear_spine_id_mm=19,
        rear_spine_length_each_m=model['rear_length_each_m'],rear_spine_mass_total_kg=model['rear_mass_kg'],
        existing_modeled_mass_kg=structure['total_mass_kg'],diagonal_diameter_mm=args.diagonal_mm,
        alternating_total_mass_kg=structure['total_mass_kg']+model['rear_mass_kg']+drawings['alternating_drag'][0]['diagonal_mass_total_kg'],
        crossed_total_mass_kg=structure['total_mass_kg']+model['rear_mass_kg']+drawings['crossed_drag'][0]['diagonal_mass_total_kg'],
        minimum_checked_multiplier={p:min(r['critical_load_multiplier'] for r in reports if r['pattern']==p) for p in ['none','alternating','crossed']},
        fit_failures_y_m=[r['y_m'] for r in model['fit'] if r['front_available_diameter_mm']<r['front_od_mm'] or r['rear_available_diameter_mm']<r['rear_od_mm']],
        assumptions=['50/38 mm existing main spine shifted forward 0.1 chord from prior rear-wall placement; rear at 0.7 chord on camber.',
            'Both spine roots fixed to a rigid center frame; rear tube joints carry bending and axial force perfectly. No joint overlap mass or bond qualification.',
            '1 m rib spacing; ribs modeled as finite axial ties with E=52 GPa and 1 mm sheet times minimum profile depth between spines. No rib bending restraint credited.',
            'Internal steel diagonals are tension-only, initially just taut, zero pretension. Frozen tangent buckling modes require taut wires to remain taut under small perturbations.',
            'Current vertical lift-wire compression and prestress reused, without redistribution from a 3D vertical/torsional solve or the added mass.',
            'Planar chordwise drag and reversed drag tested; compression in both spines, rib ties and internal wires included in geometric stiffness.',
            'Internal diagonals span complete 1 m rib bays to 9 m. Model ends at 9.788 m; rear tube tip stub mass to 10 m is included but no tip-cap stiffness credited.',
            'No out-of-plane web/skin torsion, composite allowables, joints, root attachments, printed outlines or local shell failure analysis. Rib strip Euler ratios are only crude unbraced estimates.'])
    (args.output/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    coords=model['coords']; count=model['count']
    for pattern,ax in zip(['alternating','crossed'],axes[0]):
        result=drawings[pattern+'_drag']; report,u,mode,forces,wires,ribs,bars=result
        for spar in [0,1]:
            xy=coords[spar*count:(spar+1)*count]; ax.plot(xy[:,0],xy[:,1],lw=2)
        for tie in model['ties']:
            xy=coords[list(tie['nodes'])]; ax.plot(xy[:,0],xy[:,1],color='gray',lw=.8)
        for bar,w in zip(bars,wires):
            xy=coords[list(bar['nodes'])]
            ax.plot(xy[:,0],xy[:,1],color='#c45436' if not w['slack'] else '#bbbbbb',ls='-' if not w['slack'] else '--',lw=1)
        ax.set_title(f"{pattern.capitalize()} · {report['active_diagonals']}/{len(bars)} taut · λ={report['critical_load_multiplier']:.2f}")
        ax.set_xlabel('Half-span (m)'); ax.set_ylabel('Aft of main spine (m)')
    positions=np.arange(3)
    for offset,sign,label in [(-.25,1.,'Cruise drag'),(0.,-1.,'Reversed drag'),(.25,0.,'Compression only')]:
        factors=[next(r['critical_load_multiplier'] for r in reports if r['pattern']==p and r['drag_sign']==sign) for p in ['none','alternating','crossed']]
        axes[1,0].bar(positions+offset,factors,width=.25,label=label)
    axes[1,0].set_xticks(positions,['No diagonals','Alternating','Crossed']); axes[1,0].legend(fontsize=8)
    axes[1,0].axhline(1,color='black',ls='--'); axes[1,0].set_ylabel('Linear global buckling multiplier')
    for pattern in ['none','alternating','crossed']:
        mode=drawings[pattern+'_drag'][2].reshape(-1,3)
        axes[1,1].plot(coords[:count,0],mode[:count,1],label=pattern+' main')
        axes[1,1].plot(coords[count:,0],mode[count:,1],ls='--',label=pattern+' rear')
    axes[1,1].set_xlabel('Half-span (m)'); axes[1,1].set_ylabel('Normalized buckling-mode chordwise displacement'); axes[1,1].legend(fontsize=8)
    for ax in axes.flat: ax.grid(alpha=.2)
    fig.suptitle('Two-spine drag-truss screening · red diagonals taut, gray diagonals slack\nIdeal bonded joints and rigid root frame; planar stability only')
    fig.savefig(args.output/'drag_truss.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(17,8),layout='constrained')
    stations=sorted([s['span_fraction']*wing['span_m']/2 for s in wing['sections']]+[9.,9.75])
    fit_rows=[]
    tubes=tube_layout(model['settings'])
    for ax,y in zip(axes.flat,stations):
        p,c,twist,_=section_polygon(wing,y); n=len(p)//2; x=p[:n,0]
        camber=(p[:n,1]+p[n:,1][::-1])/2
        u=float(np.interp(y,model['geometry_samples_m'],model['front_fraction']))
        front=np.array([u,np.interp(u,x,camber)]); rear=np.array([.7,np.interp(.7,x,camber)])
        beta=np.deg2rad(twist+wing['cruise']['aircraft_incidence_deg'])
        rot=np.array([[np.cos(beta),np.sin(beta)],[-np.sin(beta),np.cos(beta)]])
        points=(p-front)*c@rot.T*1000
        meanline=(np.column_stack([x,camber])-front)*c@rot.T*1000
        rear_point=(rear-front)*c@rot.T*1000
        od=max([t.od_m for t in tubes if t.start_m-1e-10<=y<=t.end_m+1e-10],default=0.)
        ax.fill(points[:,0],points[:,1],color='#e4edf4'); ax.plot(points[:,0],points[:,1],color='#23455e')
        ax.plot(meanline[:,0],meanline[:,1],'--',color='#16836d',lw=.8)
        if od: ax.add_patch(plt.Circle((0,0),od*500,fill=False,color='#23455e'))
        ax.add_patch(plt.Circle(rear_point,10,fill=False,color='#c76b2c'))
        ax.plot(0,0,'k+',ms=5); ax.plot(*rear_point,'+',color='#c76b2c',ms=5)
        ax.set_title(f'y={y:g} m · main {100*u:.1f}%c · rear 70%c',fontsize=10)
        ax.set(xlim=(-350,650),ylim=(-125,125),xlabel='Aft of main spine (mm)',ylabel='Up (mm)')
        ax.set_aspect('equal'); ax.grid(alpha=.15); ax.tick_params(labelsize=8)
        fit_rows.append(dict(y_m=y,main_fraction=u,rear_fraction=.7,
            main_od_mm=od*1000,main_available_diameter_mm=2*c*circle_clearance(p,front)*1000,
            rear_od_mm=20,rear_available_diameter_mm=2*c*circle_clearance(p,rear)*1000))
    fig.suptitle('Two-spine profile placement · blue = main, orange = 20/19 mm rear\nMain shifted forward 0.1c; both centers on camber; original chord and washout retained')
    fig.savefig(args.output/'profiles.png',dpi=180); plt.close(fig)
    write_csv(args.output/'profile_placement.csv',fit_rows)


if __name__=='__main__': main()
