"""Three-dimensional beam/wire wing comparison with independent E and G.

Small-strain von Karman beam stretching, finite-length tension-only wires,
Timoshenko rib shear compliance and ideal bonded joints. Not a co-rotational
large-rotation or aeroelastic model. No local shell, bond or material allowables.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve,eigh
from wing_structure import (ROOT,Settings,Tube,tube_layout,section_polygon,
                            polygon_properties,circle_clearance,write_csv)
from wing_buckling import element_matrices
from wing_drag_truss import make_model


def bending_matrix(L,EI,shear=np.inf):
    phi=0. if np.isinf(shear) else 12*EI/(shear*L*L)
    return EI/(L**3*(1+phi))*np.array([[12,6*L,-12,6*L],
        [6*L,(4+phi)*L*L,-6*L,(2-phi)*L*L],[-12,-6*L,12,-6*L],
        [6*L,(2-phi)*L*L,-6*L,(4+phi)*L*L]])


def beam_3d(a,b,EA,EI_y,EI_z,GJ,reference=np.array([1.,0.,0.]),shear_y=np.inf,shear_z=np.inf):
    e1=(b-a)/np.linalg.norm(b-a); L=float(np.linalg.norm(b-a))
    e2=reference-e1*(e1@reference)
    if np.linalg.norm(e2)<1e-8: raise ValueError('Invalid beam reference direction.')
    e2/=np.linalg.norm(e2); e3=np.cross(e1,e2)
    R=np.array([e1,e2,e3]); T=np.zeros((12,12))
    for i in [0,3,6,9]: T[i:i+3,i:i+3]=R
    k=np.zeros((12,12)); H=k.copy()
    v=[1,5,7,11]; w=[2,4,8,10]
    signs=np.diag([1.,-1.,1.,-1.])
    k[np.ix_(v,v)]=bending_matrix(L,EI_z,shear_y)
    k[np.ix_(w,w)]=signs@bending_matrix(L,EI_y,shear_z)@signs
    k[np.ix_([3,9],[3,9])]=GJ/L*np.array([[1.,-1],[-1,1.]])
    _,g=element_matrices(L,1.,1.)
    H[np.ix_(v,v)]=g; H[np.ix_(w,w)]=signs@g@signs
    axial=np.zeros(12); axial[0]=-1.; axial[6]=1.
    return dict(T=T,k=k,H=H,axial=axial,EA_over_L=EA/L,length=L)


def beam_response(beam,global_displacement):
    u=beam['T']@global_displacement
    strain_length=beam['axial']@u+.5*u@beam['H']@u
    d=beam['axial']+beam['H']@u
    N=beam['EA_over_L']*strain_length  # positive tension
    f=beam['k']@u+N*d
    material=beam['k']+beam['EA_over_L']*np.outer(d,d)
    geometric=N*beam['H']
    energy=.5*u@beam['k']@u+.5*beam['EA_over_L']*strain_length**2
    T=beam['T']
    return energy,T.T@f,T.T@(material+geometric)@T,T.T@material@T,N


def wire_response(a,b,u_a,u_b,EA,L0):
    delta=b+u_b-a-u_a; L=np.linalg.norm(delta); direction=delta/L
    extension=max(0.,L-L0); tension=EA/L0*extension
    active=extension>0
    material=EA/L0*np.outer(direction,direction) if active else np.zeros((3,3))
    geometric=tension/L*(np.eye(3)-np.outer(direction,direction))
    force=np.r_[-tension*direction,tension*direction]
    tangent=np.block([[material+geometric,-material-geometric],[-material-geometric,material+geometric]])
    mat=np.block([[material,-material],[-material,material]])
    return .5*EA/L0*extension**2,force,tangent,mat,tension,L


def main_tubes(settings,architecture):
    if architecture!='single80': return tube_layout(settings)
    # Equal diameters cannot nest. Benchmark ideal externally sleeved butt joints
    # at +/-3 m, keeping all three physical 6 m tubes and excluding unknown sleeve mass.
    return [Tube('center_half',0.,3.,.080,.076),Tube('intermediate',3.,6.,.080,.076),
            Tube('outer',8.94,1.,.015,.014)]


def create_model(wing,structure,architecture='dual_alternating',G=3.5e9,subdivisions=3,rib_segments=3,extra_stations=(),aero_load_factor=1.):
    settings=Settings(**structure['settings']); tubes=main_tubes(settings,architecture)
    dual=architecture.startswith('dual'); half=wing['span_m']/2
    straight=wing.get('spine_geometry')
    rear_tubes=[Tube(**t) for t in straight['rear_tubes']] if straight else []
    # Keep identical aerodynamic profile placement in all architectures.
    old_geometry=None if straight else make_model(wing,structure,2,1.5)
    base=np.unique(np.r_[np.arange(0,half+.001,1.),[t.start_m for t in tubes],
                         [t.end_m for t in tubes],[t.start_m for t in rear_tubes],
                         [t.end_m for t in rear_tubes],5.,7.5,extra_stations])
    y=np.unique(np.concatenate([np.linspace(a,b,max(2,int(np.ceil((b-a)*subdivisions))+1))
                               for a,b in zip(base[:-1],base[1:])]))
    xyz=[]; front=[]; rear=[]; profile={}; fit=[]; ribdata=[]
    for station in y:
        p,c,twist,_=section_polygon(wing,station); n=len(p)//2; x=p[:n,0]
        cam=(p[:n,1]+p[n:,1][::-1])/2
        if straight:
            eta=station/half
            offset=np.array([np.interp(eta,[s['span_fraction'] for s in wing['sections']],
                [s['offset_xz_m'][k] for s in wing['sections']]) for k in [0,1]])
            b=np.deg2rad(twist);body_rotation=np.array([[np.cos(b),np.sin(b)],[-np.sin(b),np.cos(b)]])
            center=np.array([.2,0.])-offset@body_rotation/c
            fraction=float(center[0])
        else:
            fraction=float(np.interp(station,old_geometry['geometry_samples_m'],old_geometry['front_fraction']))
            center=np.array([fraction,np.interp(fraction,x,cam)])
        beta=np.deg2rad(twist+wing['cruise']['aircraft_incidence_deg'])
        R=np.array([[np.cos(beta),np.sin(beta)],[-np.sin(beta),np.cos(beta)]])
        if straight:
            incidence=np.deg2rad(wing['cruise']['aircraft_incidence_deg'])
            rearpoint=np.array(straight['rear_center_xz_m'])@np.array([[np.cos(incidence),np.sin(incidence)],[-np.sin(incidence),np.cos(incidence)]]).T
            rear_fraction=float((rearpoint@R/c+center)[0])
        else:
            rearpoint=(np.array([.7,np.interp(.7,x,cam)])-center)*c@R.T
            rear_fraction=.7
        quarter=(np.array([.25,0.])-center)*c@R.T
        area,centroid=polygon_properties(p); cg=(centroid-center)*c@R.T
        closed=np.vstack([p,p[0]]); ds=np.linalg.norm(np.diff(closed,axis=0),axis=1)
        skin_centroid=(((closed[1:]+closed[:-1])/2)*ds[:,None]).sum(axis=0)/ds.sum()
        profile[float(station)]=dict(p=p,chord=c,center=center,quarter=quarter,cg=cg,area=area*c*c,
            skin_perimeter_m=float(ds.sum()*c),skin_cg=(skin_centroid-center)*c@R.T)
        front.append(len(xyz)); xyz.append([0.,station,0.])
        if dual:
            rear.append(len(xyz)); xyz.append([rearpoint[0],station,rearpoint[1]])
        if np.any(np.isclose(np.arange(0,half+.001),station,atol=1e-9)):
            present=[t for t in tubes if t.start_m-1e-10<=station<=t.end_m+1e-10]
            od=max([t.od_m for t in present],default=0.)
            clearance=2*c*circle_clearance(p,center)
            fit.append(dict(y_m=float(station),chord_m=c,main_fraction=fraction,main_od_mm=od*1000,
                available_diameter_mm=clearance*1000,fits=bool(clearance>=od),
                required_chord_m=c*od/clearance if od else c))
            mask=(x>=fraction)&(x<=rear_fraction)
            if not np.any(mask):raise ValueError('Rear spine must lie aft of the front spine inside the profile.')
            depth=float(np.min(p[:n,1][mask]-p[n:,1][::-1][mask])*c)
            sandwich=round(station)%2==1
            ribdata.append(dict(y=float(station),depth=depth,sandwich=sandwich,profile=profile[float(station)]))
    xyz=np.array(xyz)
    beams=[]; wires=[]; weights=[]; mass=[]
    def add_beam(ni,nj,EA,Iy,Iz,GJ,reference,kind,mass_density=0.,sy=np.inf,sz=np.inf):
        b=beam_3d(xyz[ni],xyz[nj],EA,Iy,Iz,GJ,reference,sy,sz)
        b.update(nodes=(ni,nj),dof=np.r_[np.arange(ni*6,ni*6+6),np.arange(nj*6,nj*6+6)],kind=kind)
        beams.append(b)
        if mass_density:
            m=mass_density*b['length']; weights.extend([(ni,m/2),(nj,m/2)])
    E=settings.E_Pa; rho=settings.density_kg_m3
    for i in range(len(y)-1):
        middle=(y[i]+y[i+1])/2
        present=[t for t in tubes if t.start_m<=middle<t.end_m]
        if present:
            t=max(present,key=lambda t:t.od_m)
            add_beam(front[i],front[i+1],E*t.area,E*t.I,E*t.I,G*2*t.I,np.array([1.,0.,0.]),'main')
            # Physical overlap mass is counted for every tube present.
            density=sum(t.area*rho for t in present)
            m=density*(y[i+1]-y[i]); weights.extend([(front[i],m/2),(front[i+1],m/2)])
        if dual:
            if straight:
                active=[t for t in rear_tubes if t.start_m<=middle<t.end_m]
                if not active:raise ValueError('Rear tube schedule contains a structural gap.')
                rear_tube=max(active,key=lambda t:t.od_m);a=rear_tube.area;I=rear_tube.I
                mass_density=sum(t.area for t in active)*rho
            else:
                a=np.pi*(.020**2-.019**2)/4; I=np.pi*(.020**4-.019**4)/64;mass_density=a*rho
            add_beam(rear[i],rear[i+1],E*a,E*I,E*I,G*2*I,np.array([1.,0.,0.]),'rear',mass_density)
    for t in tubes:
        mass.append(dict(component='Main '+t.name,mass_kg=2*t.length_m*t.area*rho))
    if dual:
        rear_mass=sum(2*m for node,m in weights if node in set(rear))
        mass.append(dict(component='Rear 20/19 + 15/14 spine' if straight else 'Rear 20/19 spine',mass_kg=rear_mass))
    # Rib beam sections have a conservative constant depth between the spines.
    rib_mass=0.
    for r in ribdata:
        station=r['y']; i=int(np.argmin(abs(y-station))); ni=front[i]
        thickness=.005 if r['sandwich'] else .001
        areal=2.14 if r['sandwich'] else settings.sheet_areal_density_kg_m2
        m=r['profile']['area']*areal; rib_mass+=m*(1 if station==0 else 2)
        weights.append((ni,m))
        if dual:
            # Extend nodes only after the spar coordinates have been finalized.
            nj=rear[i]; chain=[ni]
            for f in np.linspace(0,1,rib_segments+1)[1:-1]:
                chain.append(len(xyz)); xyz=np.vstack([xyz,(1-f)*xyz[ni]+f*xyz[nj]])
            chain.append(nj)
            h=r['depth']; tf=.0005; tc=.004
            face_I=2*(tf**3/12+tf*((.005-tf)/2)**2)
            EIweak=E*h*(face_I if r['sandwich'] else .001**3/12)
            EIstrong=E*.001*h**3/12
            GJ=4*3.44e9*h*(face_I if r['sandwich'] else .001**3/12)
            sy=10e6*tc*h if r['sandwich'] else 3.44e9*.001*h*5/6
            sz=3.44e9*.001*h*5/6
            for a,b in zip(chain[:-1],chain[1:]):
                add_beam(a,b,E*.001*h,EIstrong,EIweak,GJ,np.array([0.,1.,0.]),'rib',sy=sy,sz=sz)
    mass.append(dict(component='Hybrid rib blanks',mass_kg=rib_mass))
    for a,d in [(5.,.002),(7.5,.0015)]:
        i=int(np.argmin(abs(y-a))); anchor=np.array([0.,0.,-1.5]); L0=np.linalg.norm(xyz[front[i]]-anchor)
        area=np.pi*d*d/4; m=L0*area*7850
        wires.append(dict(nodes=(None,front[i]),anchor=anchor,EA=200e9*area,L0=L0,kind='lift',diameter=d,station=a))
        weights.append((front[i],m/2)); mass.append(dict(component=f'Lift wires at {a:g}m',mass_kg=2*m))
    if dual:
        internal_mass=0.
        for bay in range(9):
            # Preserve the prior internal-wire layout: complete bays to 9 m.
            i=int(np.argmin(abs(y-bay))); j=int(np.argmin(abs(y-bay-1)))
            pairs=[(front[i],rear[j]),(rear[i],front[j])] if architecture=='dual_crossed' else [(front[i],rear[j])] if bay%2==0 else [(rear[i],front[j])]
            for a,b in pairs:
                L0=np.linalg.norm(xyz[b]-xyz[a]); area=np.pi*.0015**2/4
                wires.append(dict(nodes=(a,b),EA=200e9*area,L0=L0,kind='internal',diameter=.0015,station=bay))
                internal_mass+=2*L0*area*7850
                weights.extend([(a,L0*area*7850/2),(b,L0*area*7850/2)])
        mass.append(dict(component='Internal 1.5mm diagonals',mass_kg=internal_mass))
    ndof=len(xyz)*6
    force=np.zeros(ndof)
    for node,m in weights: force[node*6+2]-=m*settings.gravity_m_s2
    # Correct rib self-weight's pitching moment about the main spine.
    for r in ribdata:
        i=int(np.argmin(abs(y-r['y']))); node=front[i]
        areal=2.14 if r['sandwich'] else settings.sheet_areal_density_kg_m2
        force[node*6+4]+=r['profile']['cg'][0]*r['profile']['area']*areal*settings.gravity_m_s2
    # Shared current covering default; explicit wing definitions may override it.
    covering=wing.get('covering',json.loads((ROOT/'data/materials/wing_covering.json').read_text()))
    density=covering['areal_density_kg_m2']
    skin_q=np.r_[np.diff(y)[0]/2,(y[2:]-y[:-2])/2,np.diff(y)[-1]/2]
    skin_area=0.
    for i,node in enumerate(front):
        section=profile[float(y[i])]; area=section['skin_perimeter_m']*skin_q[i]
        weight=area*density*settings.gravity_m_s2
        force[node*6+2]-=weight
        force[node*6+4]+=section['skin_cg'][0]*weight
        skin_area+=2*area
    mass.append(dict(component=covering['material']+' covering, both surfaces',mass_kg=skin_area*density))
    aero=np.genfromtxt(structure['source_loads'],delimiter=',',names=True)
    order=np.argsort(aero['y_m']); ay=aero['y_m'][order]
    def val(key): return .5*(np.interp(y,ay,aero[key][order])+np.interp(-y,ay,aero[key][order]))
    lift=val('lift_N_per_m'); drag=val('profile_drag_N_per_m')+val('induced_drag_N_per_m'); moment=val('section_moment_Nm_per_m')
    lift[-1]=0.; drag[-1]=val('profile_drag_N_per_m')[-1]
    quadrature=np.r_[np.diff(y)[0]/2,(y[2:]-y[:-2])/2,np.diff(y)[-1]/2]
    # Equal total aerodynamic loads despite architecture-specific mesh breakpoints.
    lift*=wing['cruise']['lift_N']/(2*quadrature@lift)
    drag*=(wing['cruise']['drag_power_W']/wing['cruise']['speed_m_s'])/(2*quadrature@drag)
    reference_y=np.r_[-half,ay,half]
    reference_m=np.r_[aero['section_moment_Nm_per_m'][order][0],aero['section_moment_Nm_per_m'][order],aero['section_moment_Nm_per_m'][order][-1]]
    moment*=float(np.trapz(reference_m,reference_y))/(2*quadrature@moment)
    for i,node in enumerate(front):
        arm=profile[float(y[i])]['quarter']
        force[node*6]+=aero_load_factor*drag[i]*quadrature[i]; force[node*6+2]+=aero_load_factor*lift[i]*quadrature[i]
        force[node*6+4]+=aero_load_factor*(moment[i]+arm[1]*drag[i]-arm[0]*lift[i])*quadrature[i]
    # Eliminate dependent cap nodes with exact rigid-link kinematics.
    end_index=int(np.argmin(abs(y-tubes[-1].end_m))); master=front[end_index]
    dependent={front[i]:master for i in range(end_index+1,len(y))}
    fixed_nodes=[front[0]]+([rear[0]] if dual else [])
    independent=[i for i in range(len(xyz)) if i not in dependent and i not in fixed_nodes]
    column={node:6*i for i,node in enumerate(independent)}
    P=np.zeros((ndof,len(independent)*6))
    for node,c in column.items(): P[node*6:node*6+6,c:c+6]=np.eye(6)
    for node,master in dependent.items():
        c=column[master]; r=xyz[node]-xyz[master]
        skew=np.array([[0,-r[2],r[1]],[r[2],0,-r[0]],[-r[1],r[0],0]])
        P[node*6:node*6+3,c:c+3]=np.eye(3); P[node*6:node*6+3,c+3:c+6]=-skew
        P[node*6+3:node*6+6,c+3:c+6]=np.eye(3)
    return dict(xyz=xyz,y=y,front=front,rear=rear,beams=beams,wires=wires,force=force,P=P,
        mass=mass,fit=fit,architecture=architecture,G_Pa=G,lift_N=float(aero_load_factor*2*quadrature@lift),
        settings=settings,source=structure,covering=covering,covering_area_m2=skin_area)


def response(model,q):
    P=model['P']; u=P@q; ndof=len(u)
    f=np.zeros(ndof); K=np.zeros((ndof,ndof)); material=np.zeros_like(K); energy=0.
    beam_forces=[]; wire_states=[]
    for b in model['beams']:
        dof=b['dof']; e,internal,k,km,N=beam_response(b,u[dof]); energy+=e
        f[dof]+=internal; K[np.ix_(dof,dof)]+=k; material[np.ix_(dof,dof)]+=km
        beam_forces.append(N)
    for w in model['wires']:
        a,b=w['nodes']; ub=u[b*6:b*6+3]
        if a is None:
            pa=w['anchor']; ua=np.zeros(3)
        else: pa=model['xyz'][a]; ua=u[a*6:a*6+3]
        e,internal,k,km,T,L=wire_response(pa,model['xyz'][b],ua,ub,w['EA'],w['L0']); energy+=e
        if a is None:
            dof=np.arange(b*6,b*6+3); f[dof]+=internal[3:]
            K[np.ix_(dof,dof)]+=k[3:,3:]; material[np.ix_(dof,dof)]+=km[3:,3:]
        else:
            dof=np.r_[np.arange(a*6,a*6+3),np.arange(b*6,b*6+3)]
            f[dof]+=internal; K[np.ix_(dof,dof)]+=k; material[np.ix_(dof,dof)]+=km
        wire_states.append(dict(kind=w['kind'],station_m=w['station'],diameter_mm=w['diameter']*1000,
            tension_N=float(T),stress_MPa=float(T/(np.pi*w['diameter']**2/4)/1e6),slack=bool(T<1e-5),loaded_length_m=float(L),
            unstretched_length_m=float(w['L0']),loaded_direction_xyz=((model['xyz'][b]+ub-pa-ua)/L).tolist()))
    return energy,P.T@f,P.T@K@P,P.T@material@P,beam_forces,wire_states


def solve_model(model,steps=12):
    P=model['P']; F=P.T@model['force']; q=np.zeros(P.shape[1]); history=[]
    for load_factor in np.linspace(1/steps,1,steps):
        target=F*load_factor
        for iteration in range(100):
            energy,f,K,km,bf,ws=response(model,q); residual=f-target
            norm=float(np.max(abs(residual)))
            if norm<2e-5: break
            try: step=solve(K,-residual,assume_a='sym')
            except Exception as exc: raise ValueError(f'Tangent solve failed at {load_factor}: {exc}')
            if residual@step>=0:
                # Negative tangent curvature signals a potential instability;
                # use a positive regularization to continue only if energy falls.
                minimum=float(eigh(K,subset_by_index=[0,0],driver='evr')[0][0])
                step=solve(K+np.eye(len(K))*(max(0.,-minimum)+1.),-residual,assume_a='pos')
            objective=energy-target@q; length=1.
            for _ in range(35):
                trial=q+length*step
                new_energy=response(model,trial)[0]-target@trial
                if new_energy<=objective+1e-4*length*(residual@step)+1e-10:
                    q=trial; break
                length*=.5
            else: raise ValueError(f'Energy line search failed at load {load_factor}, residual {norm}.')
        else: raise ValueError(f'Equilibrium did not converge at load {load_factor}, residual {norm}.')
        history.append(dict(load_factor=float(load_factor),iterations=iteration,residual_N=norm))
        print(f"{model['architecture']} G={model['G_Pa']/1e9:g} load={load_factor:.2f} residual={norm:.3g}",flush=True)
    energy,f,K,km,bf,ws=response(model,q)
    minimum=float(eigh(K,subset_by_index=[0,0],driver='evr')[0][0])
    geometric=K-km
    values,vectors=eigh(-geometric,km,subset_by_index=[len(K)-1,len(K)-1],driver='gvx')
    critical=1/values[0] if values[0]>1e-12 else None
    u=(P@q).reshape(-1,6); tip=model['front'][-1]
    unit_z=np.zeros(len(u)*6); unit_z[tip*6+2]=1
    unit_torque=np.zeros_like(unit_z); unit_torque[tip*6+4]=1
    unit_aft=np.zeros_like(unit_z); unit_aft[tip*6]=1
    compliance_z=float((P@solve(K,P.T@unit_z,assume_a='sym'))[tip*6+2])
    compliance_t=float((P@solve(K,P.T@unit_torque,assume_a='sym'))[tip*6+4])
    compliance_aft=float((P@solve(K,P.T@unit_aft,assume_a='sym'))[tip*6])
    section_compliance=None
    if model['rear']:
        rear_tip=model['rear'][-1]
        chord_vector=model['xyz'][rear_tip]+u[rear_tip,:3]-model['xyz'][tip]-u[tip,:3]
        dx,dz=chord_vector[[0,2]];squared=dx*dx+dz*dz
        # Virtual-work-consistent unit force couple, M_y=1 Nm, measures the
        # section angle from the two spine centres rather than main-tube twist.
        angle_gradient=np.zeros_like(unit_z)
        angle_gradient[rear_tip*6]=dz/squared;angle_gradient[rear_tip*6+2]=-dx/squared
        angle_gradient[tip*6]=-dz/squared;angle_gradient[tip*6+2]=dx/squared
        response_couple=P@solve(K,P.T@angle_gradient,assume_a='sym')
        section_compliance=float(np.rad2deg(angle_gradient@response_couple))
    # Translation secant over final beam/cap nodes: geometric tip tangent estimate.
    actual=model['xyz']+u[:,:3]
    a,b=model['front'][-2:]; tangent=actual[b]-actual[a]
    tip_angle=float(np.rad2deg(np.arctan2(tangent[2],np.hypot(tangent[0],tangent[1]))))
    rows=[]
    for i,node in enumerate(model['front']):
        r=dict(y_m=float(model['y'][i]),main_up_m=float(u[node,2]),main_aft_m=float(u[node,0]),
               main_spanwise_m=float(u[node,1]),main_rotation_x_deg=float(np.rad2deg(u[node,3])),
               main_twist_y_deg=float(np.rad2deg(u[node,4])))
        if model['rear']:
            rear=model['rear'][i]; r.update(rear_up_m=float(u[rear,2]),rear_aft_m=float(u[rear,0]),
                rear_twist_y_deg=float(np.rad2deg(u[rear,4])))
        rows.append(r)
    summary=dict(architecture=model['architecture'],E_GPa=52.,G_GPa=model['G_Pa']/1e9,
        modeled_mass_kg=sum(r['mass_kg'] for r in model['mass']),component_mass=model['mass'],
        covering=model['covering'],covering_area_m2=model['covering_area_m2'],
        aerodynamic_lift_N=model['lift_N'],tip_up_m=float(u[tip,2]),tip_aft_m=float(u[tip,0]),
        tip_local_dihedral_deg=tip_angle,tip_spine_rotation_x_deg=float(np.rad2deg(u[tip,3])),
        tip_twist_deg=float(np.rad2deg(u[tip,4])),
        root_to_tip_angle_deg=float(np.rad2deg(np.arctan2(u[tip,2],actual[tip,1]))),
        tangent_tip_vertical_compliance_m_N=compliance_z,
        tangent_tip_foreaft_compliance_m_N=compliance_aft,
        tangent_tip_torsion_compliance_deg_Nm=float(np.rad2deg(compliance_t)),
        tangent_section_tip_torsion_compliance_deg_Nm=section_compliance,
        tangent_positive_definite=bool(minimum>0),minimum_tangent_eigenvalue=minimum,
        frozen_state_buckling_multiplier=float(critical) if critical is not None else None,
        maximum_nodal_rotation_deg=float(np.rad2deg(np.max(np.linalg.norm(u[:,3:],axis=1)))),
        wire_states=ws,history=history,
        fit_failures_y_m=[r['y_m'] for r in model['fit'] if not r['fits']],
        limitations=['Same rigid-wing cruise aerodynamic loads; no aeroelastic load redistribution.',
            'Small-strain von Karman beams and finite-geometry cables, not a fully co-rotational large-rotation model.',
            'G=3.5 GPa is an independent sensitivity assumption suggested by the uploaded laminate data, not a measurement of these tubes.',
            'Hybrid sandwich ribs assume 0.5 mm faces, 4 mm core, face E=52 GPa, shear proxy3.44 GPa, core G=10 MPa; product properties unverified.',
            'Both spine roots fixed, ideal fully bonded joints and ideal rigid main-spine tip cap; covering weight included, but no coupling sleeve/hardware/additional adhesive mass or skin stiffness.',
            'The internal wire pattern preserves the nine complete bays per half-wing ending at 9 m; the unfinished tip-cap bay has no diagonal.',
            'The 80/76 main tubes use ideal external butt joints at +/-3 m; no impossible same-diameter nesting. Fits and added joint mass remain unresolved.',
            'Buckling multiplier is a frozen-state ideal global estimate, not a safety factor. Material, local shell, bond and attachment failure unchecked.'])
    return summary,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subdivisions',type=int,default=3)
    parser.add_argument('--rib-segments',type=int,default=3)
    parser.add_argument('--G-GPa',type=float,default=3.5)
    parser.add_argument('--case',choices=['dual_alternating','dual_crossed','single80','all'],default='all')
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_structure/three_d_comparison')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    wing=json.loads((ROOT/'results/wing_design/20m_3deg_washout/wing.json').read_text())
    structure=json.loads((ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json').read_text())
    cases=['dual_alternating','dual_crossed','single80'] if args.case=='all' else [args.case]
    reports=[]
    for case in cases:
        folder=args.output/case; folder.mkdir(exist_ok=True)
        model=create_model(wing,structure,case,args.G_GPa*1e9,args.subdivisions,args.rib_segments)
        write_csv(folder/'fit.csv',model['fit'])
        try:
            report,rows=solve_model(model)
            write_csv(folder/'spanwise.csv',rows)
            reports.append(report)
            (folder/'solution.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({k:v for k,v in report.items() if k not in ['history','wire_states','limitations']},indent=2),flush=True)
        except Exception as exc:
            failure=dict(case=case,error=str(exc)); reports.append(failure)
            (folder/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
            print(failure,flush=True)
    (args.output/'comparison.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__': main()
