"""One-way rotating tube-and-rib propeller screening, with independent E/G.

Fixed-centre continuous 3 m tube; no hub/joint/local-shell/fatigue allowables.
Axial centrifugal preload, bending geometric stiffness, in-plane spin softening,
and centrifugal pitching moment/stiffness are retained. Aerodynamics are frozen.
"""
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from wing_structure import ROOT,circle_clearance,polygon_properties
from wing_buckling import element_matrices


@lru_cache(maxsize=32)
def surfaces(name):
    a=np.loadtxt(ROOT/'airfoils'/name,skiprows=1); split=np.argmin(a[:,0])
    x=np.linspace(0,1,201)
    return x,np.interp(x,a[:split+1,0][::-1],a[:split+1,1][::-1]),np.interp(x,a[split:,0],a[split:,1])


@lru_cache(maxsize=20000)
def normalized_geometry(name_a,name_b,fraction,axis_fraction):
    x,ua,la=surfaces(name_a); _,ub,lb=surfaces(name_b)
    up=(1-fraction)*ua+fraction*ub; low=(1-fraction)*la+fraction*lb
    center=np.array([axis_fraction,np.interp(axis_fraction,x,(up+low)/2)])
    polygon=np.vstack([np.column_stack([x,up]),np.column_stack([x[::-1],low[::-1]])])
    clearance=circle_clearance(polygon,center)
    area,cg=polygon_properties(polygon)
    return polygon-center,area,cg-center,clearance


def geometry_at(profiles,r,axis_fraction=.3):
    radii=np.array([p['radius_m'] for p in profiles]); j=int(np.clip(np.searchsorted(radii,r),1,len(radii)-1))
    f=float(np.clip((r-radii[j-1])/(radii[j]-radii[j-1]),0,1))
    a,b=profiles[j-1:j+1]
    polygon,area,cg,clearance=normalized_geometry(a['airfoil'],b['airfoil'],round(f,10),axis_fraction)
    chord=(1-f)*a['chord_m']+f*b['chord_m']; beta=(1-f)*a['twist_deg']+f*b['twist_deg']
    return polygon,area,cg,clearance,chord,beta,j,f


def section_integrals(points):
    """Area, first and second area moments about the supplied origin."""
    a=points; b=np.roll(a,-1,axis=0); cross=a[:,0]*b[:,1]-b[:,0]*a[:,1]
    sign=np.sign(np.sum(cross)); area=sign*np.sum(cross)/2
    first=sign*np.sum((a+b)*cross[:,None],axis=0)/6
    xx=sign*np.sum((a[:,0]**2+a[:,0]*b[:,0]+b[:,0]**2)*cross)/12
    zz=sign*np.sum((a[:,1]**2+a[:,1]*b[:,1]+b[:,1]**2)*cross)/12
    xz=sign*np.sum((2*a[:,0]*a[:,1]+a[:,0]*b[:,1]+b[:,0]*a[:,1]+2*b[:,0]*b[:,1])*cross)/24
    return area,first,xx,zz,xz


class MomentLibrary:
    """CM(CL, log Re) from converged raw FlexFoil samples in approved windows."""
    def __init__(self,library_path):
        import json
        path=Path(library_path); data=json.loads(path.read_text()); self.groups={}
        for fit in data['fits']:
            name=fit['name']; table=pd.read_csv(path.with_name(path.stem+'_'+Path(name).stem+'.csv'))
            lo,hi=fit['diagnostics']['fit_alpha_range']; groups=[]
            for re in fit['diagnostics']['reynolds_numbers']:
                g=table[(table.Re==re)&table.converged.eq(True)&table.alpha_deg.between(lo,hi)].sort_values('alpha_deg')
                if len(g)<2 or np.any(np.diff(g.Cl)<=0): raise ValueError('Non-monotonic moment source window.')
                groups.append((float(re),g.Cl.to_numpy(),g.Cm.to_numpy()))
            self.groups[(name,float(fit['parameters']['Re_ref']))]=groups

    def cm(self,name,reference,re,cl):
        groups=self.groups[(name,float(reference))]; refs=np.array([g[0] for g in groups])
        if not refs[0]<=re<=refs[-1]: raise ValueError('Moment Reynolds extrapolation.')
        j=int(np.clip(np.searchsorted(refs,re),1,len(refs)-1)); values=[]
        for _,cls,cms in groups[j-1:j+1]:
            if not cls[0]-1e-5<=cl<=cls[-1]+1e-5: raise ValueError('Moment CL extrapolation.')
            values.append(float(np.interp(cl,cls,cms)))
        return float(np.interp(np.log(re),np.log(refs[j-1:j+1]),values))


def aerodynamic_cells(best,moments,rho=1.225):
    d=best['radial']; r=np.array(d['radius']); c=np.array(d['chord']); wa=np.array(d['Wa_m_per_s'])
    wt=best['rpm']*np.pi/30*r-wa*np.tan(np.deg2rad(d['Aswirl'])); speed=np.hypot(wa,wt)
    cl=np.array(d['Cl']); cd=np.array(d['Cd']); q=.5*rho*speed**2
    ft=.5*rho*c*speed*(cl*wt-cd*wa); fq=.5*rho*c*speed*(cl*wa+cd*wt)
    profiles=best['profiles']; dr=(profiles[-1]['radius_m']-profiles[0]['radius_m'])/len(r)
    expected=profiles[0]['radius_m']+(np.arange(len(r))+.5)*dr
    if not np.allclose(r,expected,atol=5.1e-5,rtol=0): raise ValueError('Unexpected QPROP integration grid.')
    thrust=float(2*np.sum(ft)*dr); torque=float(2*np.sum(fq*r)*dr)
    if abs(thrust-best['thrust_N'])>max(.005*abs(best['thrust_N']),.02): raise ValueError('Thrust reconstruction failed.')
    if abs(torque-best['torque_Nm'])>max(.005*abs(best['torque_Nm']),.02): raise ValueError('Torque reconstruction failed.')
    cms=[]
    for rr,re,cc in zip(r,d['Re'],cl):
        *_,j,f=geometry_at(profiles,rr)
        a,b=profiles[j-1:j+1]
        cms.append((1-f)*moments.cm(a['airfoil'],a['fit_reference_re'],re,cc)+f*moments.cm(b['airfoil'],b['fit_reference_re'],re,cc))
    return dict(radius=r,chord=c,beta=np.array(d['beta']),thrust=ft*dr,tangential=fq*dr,
                pitching=q*c*c*np.array(cms)*dr,cell_width_m=dr,
                reconstructed_thrust_N=thrust,reconstructed_torque_Nm=torque)


def tube_catalogue():
    rows=[]
    for r in csv.DictReader((ROOT/'data/materials/carbonwebshop_3m_tubes.csv').open()):
        if r['availability_as_displayed']=='out_of_stock': continue
        rows.append(dict(od_m=float(r['outer_diameter_mm'])/1000,id_m=float(r['inner_diameter_mm'])/1000,
            length_m=3.,source_url=r['source_url'],availability=r['availability_as_displayed']))
    return rows


def fit_diameter(best,axis_fraction=.3):
    rs=np.unique(np.r_[np.linspace(.5,1.4985,61),[p['radius_m'] for p in best['profiles']]])
    values=[]
    for r in rs:
        *_,clearance,chord,beta,j,f=geometry_at(best['profiles'],float(r),axis_fraction)
        # QPROP's actual spline chord is available at integration midpoints.
        radial=best['radial']; actual_c=float(np.interp(r,radial['radius'],radial['chord']))
        c=min(chord,actual_c)  # conservative between retained spline samples
        values.append(2*clearance*c)
    k=int(np.argmin(values))
    return float(values[k]),float(rs[k])


def solve_beam(nodes,EI,normal_force,mass_nodes,omega,forces,spin_softening=False):
    count=len(nodes); K=np.zeros((2*count,2*count)); elastic=[]
    for i,L in enumerate(np.diff(nodes)):
        k,g=element_matrices(L,EI,-normal_force[i]); ix=np.arange(2*i,2*i+4)
        K[np.ix_(ix,ix)]+=k-g; elastic.append(k)
    if spin_softening: K[np.arange(count)*2,np.arange(count)*2]-=omega**2*mass_nodes
    factor=cho_factor(K[2:,2:],check_finite=False)
    u=np.zeros_like(forces); u[2:]=cho_solve(factor,forces[2:],check_finite=False)
    return u,elastic


def screen_tube(best,cells,tube,axis_fraction=.3,rib_spacing_m=.2,covering_kg_m2=0.,n_elements=60,G=3.5e9):
    E=52e9; density=1500.; sheet_areal=.089/(.2*.3); R=1.5; omega=best['rpm']*np.pi/30
    od=tube['od_m']; inner=tube['id_m']; A=np.pi*(od**2-inner**2)/4; I=np.pi*(od**4-inner**4)/64; J=2*I
    diameter,critical_r=fit_diameter(best,axis_fraction)
    if diameter<od+.0005: return dict(tube=tube,axis_fraction=axis_fraction,fits=False,available_diameter_m=diameter,critical_radius_m=critical_r)
    ribs=np.linspace(.5,R,max(2,int(np.ceil(1./rib_spacing_m))+1))
    nodes=np.unique(np.round(np.r_[np.linspace(0,R,n_elements+1),ribs],12)); n=len(nodes); L=np.diff(nodes); mid=(nodes[:-1]+nodes[1:])/2
    mass_nodes=np.zeros(n); f=np.zeros((2*n,3)); torque=np.zeros(n); pitch_k=np.zeros(n)
    rib_mass=0.; covering_mass=0.
    def point(r,weight,force_x=0.,force_z=0.,pitch=0.,pitch_stiffness=0.):
        j=int(np.clip(np.searchsorted(nodes,r),1,n-1)); t=(r-nodes[j-1])/(nodes[j]-nodes[j-1])
        for i,w in [(j-1,1-t),(j,t)]:
            mass_nodes[i]+=weight*w; f[2*i,0]+=force_x*w; f[2*i,1]+=force_z*w
            f[2*i,2]+=weight*9.80665*w; torque[i]+=pitch*w; pitch_k[i]+=pitch_stiffness*w
    # Tube body mass, including the aerodynamically unloaded inner half-metre.
    for r,ll in zip(mid,L): point(float(r),A*density*ll)
    def profile_mass(r,areal,line=False):
        polygon,_,_,_,c,beta,_,_=geometry_at(best['profiles'],float(r),axis_fraction)
        angle=np.deg2rad(beta); rot=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
        polygon=polygon*c@rot.T
        if line:
            a=polygon; b=np.roll(a,-1,axis=0); ds=np.linalg.norm(b-a,axis=1)
            mass=areal*np.sum(ds); first=areal*np.sum(ds[:,None]*(a+b)/2,axis=0)
            xx=areal*np.sum(ds*(a[:,0]**2+a[:,0]*b[:,0]+b[:,0]**2)/3)
            zz=areal*np.sum(ds*(a[:,1]**2+a[:,1]*b[:,1]+b[:,1]**2)/3)
            xz=areal*np.sum(ds*(2*a[:,0]*a[:,1]+a[:,0]*b[:,1]+b[:,0]*a[:,1]+2*b[:,0]*b[:,1])/6)
        else:
            area,first,xx,zz,xz=section_integrals(polygon)
            mass=areal*area; first*=areal; xx*=areal; zz*=areal; xz*=areal
        point(float(r),float(mass),force_x=omega**2*first[0],pitch=omega**2*xz,pitch_stiffness=omega**2*(xx-zz))
        return float(mass)
    for r in ribs: rib_mass+=profile_mass(r,sheet_areal)
    if covering_kg_m2:
        for r,ll in zip(mid,L):
            if r>=.5: covering_mass+=profile_mass(r,covering_kg_m2*ll,line=True)
    for r,ft,fq,mq,beta,c in zip(cells['radius'],cells['thrust'],cells['tangential'],cells['pitching'],cells['beta'],cells['chord']):
        _,_,_,_,_,_,j,blend=geometry_at(best['profiles'],float(r),axis_fraction)
        # Quarter-chord relative to the camber-line tube axis.
        polygon,_,_,_,_,_,_,_=geometry_at(best['profiles'],float(r),axis_fraction)
        # Recover camber-axis height from normalized section ordinates.
        ps=best['profiles']; aa,bb=ps[j-1:j+1]; x,ua,la=surfaces(aa['airfoil']); _,ub,lb=surfaces(bb['airfoil'])
        zaxis=np.interp(axis_fraction,x,((1-blend)*(ua+la)+blend*(ub+lb))/2)
        q=np.array([.25-axis_fraction,-zaxis])*c
        angle=np.deg2rad(beta); q=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])@q
        point(float(r),0.,force_x=float(fq),force_z=float(ft),pitch=float(mq+q[1]*fq-q[0]*ft))
    # Each mass station contributes to every element inboard of it.
    cf=mass_nodes*omega**2*nodes
    normal=np.array([np.sum(cf[i+1:]) for i in range(n-1)])
    ux,elastic=solve_beam(nodes,E*I,normal,mass_nodes,omega,f[:,[0,2]],True)
    uz,_=solve_beam(nodes,E*I,normal,mass_nodes,omega,f[:,[1]],False)
    Kt=np.diag(pitch_k)
    for i,ll in enumerate(L): Kt[i:i+2,i:i+2]+=G*J/ll*np.array([[1.,-1],[-1,1.]])
    theta=np.zeros(n); theta[1:]=cho_solve(cho_factor(Kt[1:,1:],check_finite=False),torque[1:],check_finite=False)
    worst_deflection=max(float(np.max(np.hypot(ux[::2,0]+s*ux[::2,1],uz[::2,0]))) for s in [-1,1])
    bending=[]
    for i,k in enumerate(elastic):
        ex=k@ux[2*i:2*i+4]; ez=k@uz[2*i:2*i+4,0]
        mx=np.maximum(abs(ex[[1,3],0]+ex[[1,3],1]),abs(ex[[1,3],0]-ex[[1,3],1]))
        bending.append(float(np.max(np.hypot(mx,ez[[1,3]])))*od/(2*I))
    stresses=normal/A+np.array(bending)
    shear=np.abs(G*J*np.diff(theta)/L)*od/(2*J)
    max_twist=float(np.max(abs(np.rad2deg(theta)))); max_stress=float(max(stresses)/1e6); max_shear=float(max(shear)/1e6)
    mass=3*A*density+2*(rib_mass+covering_mass)
    return dict(tube=tube,axis_fraction=axis_fraction,rib_spacing_m=rib_spacing_m,covering_kg_m2=covering_kg_m2,
        fits=True,available_diameter_m=diameter,fit_margin_mm=(diameter-od)*1000,
        modeled_mass_kg=mass,tube_mass_kg=3*A*density,ribs_mass_kg=2*rib_mass,covering_mass_kg=2*covering_mass,
        ribs_per_blade=len(ribs),max_deflection_m=worst_deflection,max_twist_deg=max_twist,
        peak_axial_plus_bending_stress_MPa=max_stress,peak_torsional_shear_MPa=max_shear,
        root_centrifugal_N=float(sum(cf)),tip_axial_extension_m=float(np.sum(normal*L/(E*A))),
        stiffness_screen_pass=bool(worst_deflection<=.05 and max_twist<=2),
        provisional_stress_screen_pass=bool(max_stress<=100 and max_shear<=15),
        n_elements=len(L),G_GPa=G/1e9,
        spanwise=dict(radius_m=nodes.tolist(),axial_deflection_m=uz[::2,0].tolist(),
            tangential_deflection_m=ux[::2,0].tolist(),twist_deg=np.rad2deg(theta).tolist()))


def screen_catalogue(best,moments,axis_fraction=.3,rib_spacing_m=.2,covering_kg_m2=.05,n_elements=60):
    cells=aerodynamic_cells(best,moments); rows=[]
    for tube in tube_catalogue():
        try: rows.append(screen_tube(best,cells,tube,axis_fraction,rib_spacing_m,covering_kg_m2,n_elements))
        except (ValueError,np.linalg.LinAlgError) as exc: rows.append(dict(tube=tube,fits=True,error=str(exc),stiffness_screen_pass=False))
    viable=[r for r in rows if r.get('stiffness_screen_pass') and r.get('provisional_stress_screen_pass')]
    best_structure=min(viable,key=lambda r:r['modeled_mass_kg']) if viable else None
    return dict(best=best_structure,tubes=rows,reconstructed_thrust_N=cells['reconstructed_thrust_N'],
        reconstructed_torque_Nm=cells['reconstructed_torque_Nm'],
        note='Provisional stiffness/stress screen only; no verified laminate, local shell, attachment, hub, fatigue or aeroelastic qualification. Covering mass counted, covering stiffness ignored.')
