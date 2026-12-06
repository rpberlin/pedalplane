"""Physical wing placement with two parallel straight tube axes.

Control profiles retain the selected forward camber-line stacking fractions.
C/5 offsets are derived from that placement and used by aerodynamics as well as
structures. The aft circle may leave the camber line to follow a straight axis.
"""
import copy
import numpy as np
from scipy.optimize import minimize
from wing_structure import Settings,tube_layout,section_polygon


def rotation(beta):
    b=np.deg2rad(beta);return np.array([[np.cos(b),np.sin(b)],[-np.sin(b),np.cos(b)]])


def rear_schedule():
    # One metre at each tip; 4*15 mm engagement into the 20/19 parent.
    return [dict(name='rear_inner_half',start_m=0.,length_m=9.06,od_m=.020,id_m=.019),
            dict(name='rear_outer',start_m=9.,length_m=1.,od_m=.015,id_m=.014)]


def tube_radius(schedule,y):
    return max([t['od_m']/2 for t in schedule if t['start_m']-1e-9<=y<=t['start_m']+t['length_m']+1e-9],default=0.)


def place_sections(definition,forward_y,forward_fractions):
    result=copy.deepcopy(definition);result.pop('cruise',None);result.pop('spine_geometry',None)
    half=result['span_m']/2
    for section in result['sections']:
        y=section['span_fraction']*half;p,c,beta,_=section_polygon(result,y)
        n=len(p)//2;x=p[:n,0];cam=(p[:n,1]+p[n:,1][::-1])/2
        f=float(np.interp(y,forward_y,forward_fractions));center=np.array([f,np.interp(f,x,cam)])
        section['offset_xz_m']=((np.array([.2,0.])-center)*c@rotation(beta).T).tolist()
    return result


def physical_section(definition,y,samples=201):
    p,c,beta,_=section_polygon(definition,y,samples)
    eta=y/(definition['span_m']/2);sections=definition['sections']
    offset=np.array([np.interp(eta,[s['span_fraction'] for s in sections],[s['offset_xz_m'][k] for s in sections]) for k in [0,1]])
    return (p-np.array([.2,0.]))*c@rotation(beta).T+offset


def signed_clearances(polygons,point,return_gradient=False):
    """Vectorized exact distance to closed polylines, signed by ray crossing."""
    a=np.asarray(polygons);edge=np.roll(a,-1,axis=1)-a
    delta=np.asarray(point)-a;den=np.sum(edge*edge,axis=2)
    t=np.clip(np.divide(np.sum(delta*edge,axis=2),den,out=np.zeros_like(den),where=den>0),0,1)
    closest=a+t[:,:,None]*edge
    distances=np.linalg.norm(closest-np.asarray(point),axis=2)
    nearest=np.argmin(distances,axis=1);distance=distances[np.arange(len(a)),nearest]
    b=a+edge;z=point[1];cross=(a[:,:,1]>z)!=(b[:,:,1]>z)
    xcross=a[:,:,0]+np.divide((z-a[:,:,1])*edge[:,:,0],edge[:,:,1],out=np.zeros_like(den),where=np.abs(edge[:,:,1])>1e-20)
    inside=np.sum(cross&(point[0]<xcross),axis=1)%2==1
    signs=np.where(inside,1.,-1.);values=signs*distance
    if return_gradient:
        delta=np.asarray(point)-closest[np.arange(len(a)),nearest]
        gradient=np.divide(delta,distance[:,None],out=np.zeros_like(delta),where=distance[:,None]>1e-15)*signs[:,None]
        return values,gradient
    return values


def prepare_sections(definition,samples=81,profile_samples=201):
    half=definition['span_m']/2
    y=np.unique(np.r_[np.linspace(0,half,samples),[s['span_fraction']*half for s in definition['sections']],
        2.848,3.,8.788,8.848,9.,9.06,9.060001,9.788])
    polygons=np.array([physical_section(definition,float(v),profile_samples) for v in y])
    return y,polygons


def locate_rear_spine(definition,settings=None,samples=81,margin=.002,numerical_allowance=.00005,profile_samples=201):
    settings=settings or Settings(central_od_m=.05,central_id_m=.0465,intermediate_od_m=.038,intermediate_id_m=.0345)
    y,polygons=prepare_sections(definition,samples,profile_samples)
    main=tube_layout(settings)
    front_r=np.array([max([t.od_m/2 for t in main if t.start_m-1e-9<=v<=t.end_m+1e-9],default=0.) for v in y])
    front_clear=signed_clearances(polygons,np.zeros(2))-front_r
    if np.min(front_clear[front_r>0])<margin:
        raise ValueError('Forward spine does not fit the restacked profiles with 2 mm skin clearance.')
    schedule=rear_schedule();radii=np.array([tube_radius(schedule,v) for v in y])
    required=radii+margin+numerical_allowance
    def constraint(point):return signed_clearances(polygons,point)-required
    candidates=[]
    for start in [[.10,-.01],[.18,-.02],[.25,-.025]]:
        solved=minimize(lambda q:-q[0],start,jac=lambda q:np.array([-1.,0.]),
            method='SLSQP',bounds=[(.025,.7),(-.12,.08)],constraints=[dict(type='ineq',fun=constraint,
                jac=lambda q:signed_clearances(polygons,q,True)[1])],
            options=dict(ftol=1e-11,maxiter=70))
        if np.min(constraint(solved.x))>=-1e-7:candidates.append(solved)
        if solved.success:break
    if not candidates:raise ValueError('No common aft-spine circle fits all profiles with 2 mm clearance.')
    best=max(candidates,key=lambda s:s.x[0]);skin=signed_clearances(polygons,best.x)-radii
    critical=int(np.argmin(skin))
    return dict(front_axis_xz_m=[0.,0.],rear_center_xz_m=best.x.tolist(),rear_tubes=schedule,
        minimum_skin_clearance_m=float(min(skin)),required_skin_clearance_m=margin,
        critical_span_station_m=float(y[critical]),numerical_clearance_allowance_m=numerical_allowance,
        minimum_front_skin_clearance_m=float(min(front_clear[front_r>0])),
        fit_samples=len(y),aft_optimization_success=bool(best.success),
        aft_optimization_message=str(best.message),
        placement_rule='Two constant x,z tube axes in the aircraft geometry frame. Aft axis maximizes its x coordinate subject to exact circle-to-polyline clearance. Profiles follow exported C/5 offsets.',
        rear_outer_note='One 1m 15/14 tube per tip at y=9..10m, with 60mm overlap; 20/19 parent ends at 9.06m. Adapter and bond mass excluded.')
