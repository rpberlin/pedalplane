"""One-way, small-deflection segmented Euler–Bernoulli wing screening model.

SI units. Symmetric center-supported wing, perfect joints, no overlap stiffness
addition. Both physical tubes contribute mass in overlaps. Aerodynamic loads are
read from a saved rigid-wing solution, never recomputed on the deformed shape.
Theory: https://lwlin.me.berkeley.edu/me128/BeamDeflection.pdf
        https://mechref.engr.illinois.edu/sol/torsion.html
"""
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.optimize import brentq
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Tube:
    name: str
    start_m: float
    length_m: float
    od_m: float
    id_m: float

    @property
    def end_m(self):
        return self.start_m + self.length_m

    @property
    def area(self):
        return np.pi * (self.od_m**2 - self.id_m**2) / 4

    @property
    def I(self):
        return np.pi * (self.od_m**4 - self.id_m**4) / 64


@dataclass(frozen=True)
class Settings:
    E_Pa: float = 52e9
    density_kg_m3: float = 1500.
    poisson_ratio: float = .30
    sheet_areal_density_kg_m2: float = .089 / (.2 * .3)
    rib_spacing_m: float = 1.
    central_od_m: float = .040
    central_id_m: float = .036
    central_length_m: float = 6.
    intermediate_od_m: float = .030
    intermediate_id_m: float = .027
    intermediate_length_m: float = 6.
    outer_od_m: float = .015
    outer_id_m: float = .014
    outer_length_m: float = 1.
    overlap_diameters: float = 4.
    gravity_m_s2: float = 9.80665
    cells_per_m: int = 100

    @property
    def G_Pa(self):
        return self.E_Pa / (2 * (1 + self.poisson_ratio))


@dataclass(frozen=True)
class WireSettings:
    attach_y_m: float = 5.
    anchor_drop_m: float = 1.5
    diameter_m: float = .002
    E_Pa: float = 200e9
    density_kg_m3: float = 7850.


def solve_wire(free_displacement_m,compliance_m_N,wire):
    """Elastic solid wire, initially just taut with zero pretension.

    Beam remains linear; cable length/direction use displaced anchor height.
    Attachment's spanwise coordinate is fixed; axial beam shortening is omitted.
    """
    if min(wire.attach_y_m,wire.anchor_drop_m,wire.diameter_m,wire.E_Pa,
           wire.density_kg_m3,compliance_m_N)<=0:
        raise ValueError('Wire geometry/material and beam compliance must be positive.')
    a,h=wire.attach_y_m,wire.anchor_drop_m
    area=np.pi*wire.diameter_m**2/4
    length0=np.hypot(a,h)
    def loads(w):
        length=np.hypot(a,h+w)
        tension=wire.E_Pa*area*max(0.,length/length0-1)
        return tension*(h+w)/length,tension*a/length,tension,length
    def equilibrium(w): return w-free_displacement_m+compliance_m_N*loads(w)[0]
    if free_displacement_m<=0:
        w=free_displacement_m
        if loads(w)[2]>0: raise ValueError('Downward large-motion cable branch is outside this model.')
    else:
        w=brentq(equilibrium,0,free_displacement_m,xtol=1e-12)
    vertical,horizontal,tension,length=loads(w)
    return dict(attachment_deflection_m=float(w),vertical_point_load_down_N=float(vertical),
        spanwise_compression_N=float(horizontal),tension_N=float(tension),
        tensile_stress_MPa=float(tension/area/1e6),strain=float(length/length0-1),
        unstretched_length_each_m=float(length0),loaded_length_each_m=float(length),
        extension_mm=float((length-length0)*1000),area_m2=float(area),
        mass_each_kg=float(area*length0*wire.density_kg_m3),
        point_torque_Nm=0.,equilibrium_residual_m=float(equilibrium(w)))


def solve_wires(free,compliance,wires):
    """Simultaneous tension-only wire compatibility, including mutual influence."""
    free=np.asarray(free); compliance=np.asarray(compliance)
    a=np.array([w.attach_y_m for w in wires]); h=np.array([w.anchor_drop_m for w in wires])
    area=np.array([np.pi*w.diameter_m**2/4 for w in wires])
    modulus=np.array([w.E_Pa for w in wires]); length0=np.hypot(a,h)
    if np.any(np.r_[a,h,area,modulus]<=0): raise ValueError('Wire properties must be positive.')
    def loads(displacement):
        z=h+displacement; length=np.hypot(a,z)
        tension=modulus*area*np.maximum(0.,length/length0-1)
        force=tension*z/length
        derivative=np.where(length>length0,modulus*area/length0*(z*z/length**2+(length-length0)*a*a/length**3),0.)
        return force,tension,length,derivative
    def residual(displacement):
        return displacement-free+compliance@loads(displacement)[0]
    def jacobian(displacement):
        return np.eye(len(wires))+compliance*loads(displacement)[3][None,:]
    fit=least_squares(residual,np.full(len(wires),.02),jac=jacobian,
        bounds=(-h+1e-8,np.full(len(wires),max(1.,float(np.max(free))+1))),
        xtol=1e-13,ftol=1e-13,gtol=1e-13,max_nfev=300)
    if not fit.success or np.max(abs(residual(fit.x)))>1e-8:
        raise ValueError('Coupled wire compatibility did not converge.')
    force,tension,length,_=loads(fit.x)
    result=[]
    for i,w in enumerate(wires):
        result.append(dict(attachment_deflection_m=float(fit.x[i]),
            vertical_point_load_down_N=float(force[i]),spanwise_compression_N=float(tension[i]*a[i]/length[i]),
            tension_N=float(tension[i]),tensile_stress_MPa=float(tension[i]/area[i]/1e6),
            strain=float(length[i]/length0[i]-1),unstretched_length_each_m=float(length0[i]),
            loaded_length_each_m=float(length[i]),extension_mm=float((length[i]-length0[i])*1000),
            area_m2=float(area[i]),mass_each_kg=float(area[i]*length0[i]*w.density_kg_m3),
            point_torque_Nm=0.,equilibrium_residual_m=float(residual(fit.x)[i]),
            slack=bool(tension[i]<1e-6)))
    return result


def tube_layout(settings):
    s = settings
    if not (s.E_Pa > 0 and s.density_kg_m3 > 0 and -1 < s.poisson_ratio < .5
            and s.rib_spacing_m > 0 and s.cells_per_m >= 2 and s.overlap_diameters > 0):
        raise ValueError('Invalid material, rib spacing or integration settings.')
    center = Tube('center_half', 0., s.central_length_m / 2, s.central_od_m, s.central_id_m)
    intermediate = Tube('intermediate', center.end_m - s.overlap_diameters*s.intermediate_od_m,
                        s.intermediate_length_m, s.intermediate_od_m, s.intermediate_id_m)
    outer = Tube('outer', intermediate.end_m - s.overlap_diameters*s.outer_od_m,
                 s.outer_length_m, s.outer_od_m, s.outer_id_m)
    tubes = [center, intermediate, outer]
    if any(not (0 < t.id_m < t.od_m and t.length_m > 0 and t.start_m >= 0) for t in tubes):
        raise ValueError('Invalid tube dimensions or overlap length.')
    if intermediate.od_m > center.id_m or outer.od_m > intermediate.id_m:
        raise ValueError('Nested tube OD exceeds parent bore.')
    if not (center.end_m < intermediate.end_m < outer.end_m):
        raise ValueError('Overlaps consume the tube lengths.')
    return tubes


def section_polygon(definition, y, samples=401):
    """Linear blend of normalized airfoil ordinates, matching aero interpolation."""
    sections = definition['sections']
    eta = abs(y)/(definition['span_m']/2)
    fractions = np.array([s['span_fraction'] for s in sections])
    j = int(np.clip(np.searchsorted(fractions, eta), 1, len(sections)-1))
    f = (eta-fractions[j-1])/(fractions[j]-fractions[j-1])
    x = np.linspace(0, 1, samples)
    surfaces = []
    for spec in sections[j-1:j+1]:
        a = np.loadtxt(ROOT/'airfoils'/spec['airfoil'], skiprows=1)
        split = np.argmin(a[:, 0])
        upper = a[:split+1][::-1]
        lower = a[split:]
        surfaces.append((np.interp(x, upper[:, 0], upper[:, 1]),
                         np.interp(x, lower[:, 0], lower[:, 1])))
    up, low = [(1-f)*surfaces[0][i]+f*surfaces[1][i] for i in [0, 1]]
    chord = float(np.interp(eta, fractions, [s['chord_m'] for s in sections]))
    twist = float(np.interp(eta, fractions, [s['twist_deg'] for s in sections]))
    polygon = np.vstack([np.column_stack([x, up]), np.column_stack([x[::-1], low[::-1]])])
    return polygon, chord, twist, f"{sections[j-1]['airfoil']} → {sections[j]['airfoil']} ({f:.3f})"


def polygon_properties(points):
    following = np.roll(points, -1, axis=0)
    cross = points[:, 0]*following[:, 1]-following[:, 0]*points[:, 1]
    area = np.sum(cross)/2
    centroid = np.sum((points+following)*cross[:, None], axis=0)/(6*area)
    return abs(float(area)), centroid


def circle_clearance(polygon, center):
    """Exact distance to polyline segments, signed negative outside polygon."""
    a = polygon
    edge = np.roll(a, -1, axis=0)-a
    denominator = np.sum(edge*edge, axis=1)
    u = np.clip(np.divide(np.sum((center-a)*edge, axis=1), denominator,
                          out=np.zeros(len(a)), where=denominator>0), 0, 1)
    distance = np.min(np.linalg.norm(a+u[:, None]*edge-center, axis=1))
    x, z = center
    b = a+edge
    crossing = (a[:, 1]>z)!=(b[:, 1]>z)
    intersections = a[crossing, 0]+(z-a[crossing, 1])*edge[crossing, 0]/edge[crossing, 1]
    inside = np.count_nonzero(x < intersections)%2 == 1
    return float(distance if inside else -distance)


def rib_definition(definition, y, tubes, settings):
    polygon, chord, twist, foil = section_polygon(definition, y)
    area, centroid = polygon_properties(polygon)
    present = [t for t in tubes if t.start_m-1e-10 <= y <= t.end_m+1e-10]
    od = max([t.od_m for t in present], default=0.)
    radius = circle_clearance(polygon, np.array([.2, 0.]))
    # Also report a feasible vertical tube repositioning at fixed 20%-chord x.
    upper = polygon[:len(polygon)//2]
    lower = polygon[len(polygon)//2:][::-1]
    zlo = np.interp(.2, lower[:, 0], lower[:, 1])
    zhi = np.interp(.2, upper[:, 0], upper[:, 1])
    optimal = minimize_scalar(lambda z:-circle_clearance(polygon, np.array([.2, z])),
                              bounds=(zlo, zhi), method='bounded', options={'xatol':1e-12})
    maxradius = -optimal.fun
    required = od/(2*radius) if od and radius>0 else (None if od else 0.)
    beta = np.deg2rad(twist+definition.get('cruise', {}).get('aircraft_incidence_deg', 0))
    cx = chord*((centroid[0]-.2)*np.cos(beta)+centroid[1]*np.sin(beta))
    return dict(y_m=float(y), multiplicity=1 if y==0 else 2, airfoil_blend=foil,
                chord_m=chord, twist_deg=twist, solid_area_m2=area*chord**2,
                mass_each_kg=area*chord**2*settings.sheet_areal_density_kg_m2,
                centroid_aft_of_axis_m=float(cx), tube_od_mm=od*1000,
                available_circle_diameter_at_chordline_mm=2*radius*chord*1000,
                fits_chordline_axis=bool(2*radius*chord >= od),
                required_chord_at_chordline_m=required,
                available_circle_diameter_recentered_mm=2*maxradius*chord*1000,
                fits_recentered_axis=bool(2*maxradius*chord >= od),
                required_chord_recentered_m=od/(2*maxradius) if od else 0.,
                recommended_axis_height_above_chord_mm=float(optimal.x*chord*1000))


def integrate_beam(edges, cell_force_N, cell_torque_Nm, EI, GJ,
                   point_y=(), point_force_N=(), point_torque_Nm=()):
    """Mid-cell distributed resultants + exact point-load moments; ideal rigid gaps.

    Positive force bends upward; positive torque is nose-up. All inputs refer to
    one half-wing. Root displacement, slope, twist are zero by symmetry/support.
    """
    y = (edges[:-1]+edges[1:])/2
    dy = np.diff(edges)
    force = np.asarray(cell_force_N)
    torque = np.asarray(cell_torque_Nm)
    # In each cell, include half its resultant at the midpoint and its triangular
    # local bending contribution. This is exact there for uniform cell loading.
    shear = np.cumsum(force[::-1])[::-1]-.5*force
    moment = np.cumsum((force*y)[::-1])[::-1]-y*np.cumsum(force[::-1])[::-1]+force*dy/8
    internal_torque = np.cumsum(torque[::-1])[::-1]-.5*torque
    for py, pf, pt in zip(point_y, point_force_N, point_torque_Nm):
        active = py > y
        shear += np.where(active, pf, 0)
        moment += np.maximum(py-y, 0)*pf
        internal_torque += np.where(active, pt, 0)
    curvature = moment/np.asarray(EI)
    twist_rate = internal_torque/np.asarray(GJ)
    slope = np.r_[0., np.cumsum(curvature*dy)]
    displacement = np.r_[0., np.cumsum(slope[:-1]*dy+.5*curvature*dy**2)]
    twist = np.r_[0., np.cumsum(twist_rate*dy)]
    return dict(y_m=edges, bending_deflection_m=displacement,
                bending_slope_deg=np.rad2deg(slope), torsional_twist_deg=np.rad2deg(twist),
                cell_y_m=y, shear_N=shear, bending_moment_Nm=moment,
                internal_torque_Nm=internal_torque)


def write_csv(path, rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def camber_wall_center(x,camber,intersection,chord,radius,direction):
    """Center on camber, ahead (-1) or aft (+1), with point on tube wall."""
    if radius<=0: return intersection.copy()
    if direction not in [-1,1]: raise ValueError('Center direction must be -1 or +1.')
    def residual(u):
        delta=np.array([u,np.interp(u,x,camber)])-intersection
        return chord*np.linalg.norm(delta)-radius
    candidates=x[x>intersection[0]] if direction==1 else x[x<intersection[0]][::-1]
    left=float(intersection[0])
    for right in candidates:
        if residual(right)>=0:
            u=brentq(residual,min(left,right),max(left,right),xtol=1e-14)
            return np.array([u,np.interp(u,x,camber)])
        left=right
    raise ValueError('Insufficient camber length to place tube at requested wall crossing.')


def force_axis_center(polygon,chord,beta,lift,drag,moment,wall_radius_m=0.):
    """Camber/resultant intersection; C/5-camber fallback if none exists."""
    n=len(polygon)//2
    x=polygon[:n,0]
    z=(polygon[:n,1]+polygon[n:,1][::-1])/2
    px=chord*((x-.25)*np.cos(beta)+z*np.sin(beta))
    pz=chord*(-(x-.25)*np.sin(beta)+z*np.cos(beta))
    residual=moment+px*lift-pz*drag
    crossing=np.flatnonzero(residual[:-1]*residual[1:]<=0)
    if len(crossing):
        j=crossing[0]
        fraction=-residual[j]/(residual[j+1]-residual[j])
        center=np.array([x[j]+fraction*(x[j+1]-x[j]),z[j]+fraction*(z[j+1]-z[j])])
        if wall_radius_m:
            center=camber_wall_center(x,z,center,chord,wall_radius_m,-1)
        return center,True
    return np.array([.2,np.interp(.2,x,z)]),False


def analyze(definition, aero_csv, settings=Settings(), spine_alignment='chordline',wire=None):
    wires=[] if wire is None else list(wire) if isinstance(wire,(list,tuple)) else [wire]
    if spine_alignment not in ['chordline','resultant-camber','resultant-rear-wall']:
        raise ValueError('Unknown spine alignment.')
    tubes = tube_layout(settings)
    half = definition['span_m']/2
    if half < tubes[-1].end_m:
        raise ValueError('Wing half-span shorter than untrimmed tube assembly; change tube lengths explicitly.')
    rib_y = np.unique(np.r_[np.arange(0, half, settings.rib_spacing_m), half])
    ribs = [rib_definition(definition, y, tubes, settings) for y in rib_y]
    tube_masses = [dict(name=t.name, count=1 if i==0 else 2,
                        physical_length_each_m=t.length_m*2 if i==0 else t.length_m,
                        od_mm=t.od_m*1000, id_mm=t.id_m*1000,
                        mass_total_kg=2*t.length_m*t.area*settings.density_kg_m3,
                        half_start_m=t.start_m, half_end_m=t.end_m,
                        EI_Nm2=settings.E_Pa*t.I, GJ_Nm2=settings.G_Pa*2*t.I)
                   for i,t in enumerate(tubes)]
    if any(not 0<w.attach_y_m<tubes[-1].end_m for w in wires):
        raise ValueError('Wire must attach to a tube strictly outboard of the root.')
    boundaries = np.r_[0, half, rib_y, [v for t in tubes for v in [t.start_m, t.end_m]],
                       [w.attach_y_m for w in wires]]
    base = np.unique(boundaries)
    edges = np.unique(np.concatenate([np.linspace(a, b, max(2, int(np.ceil((b-a)*settings.cells_per_m))+1))
                                     for a,b in zip(base[:-1], base[1:])]))
    y=(edges[:-1]+edges[1:])/2; dy=np.diff(edges)
    EI=np.full(len(y), np.inf); GJ=EI.copy(); diameter=np.zeros(len(y))
    # Smaller tubes first, largest OD wins in overlaps: no stiffness summation.
    for t in sorted(tubes, key=lambda t:t.od_m):
        active=(y>=t.start_m)&(y<t.end_m)
        EI[active]=settings.E_Pa*t.I; GJ[active]=settings.G_Pa*2*t.I
        diameter[active]=t.od_m
    mass_per_m=sum(t.area*settings.density_kg_m3*((y>=t.start_m)&(y<t.end_m)) for t in tubes)
    aero=np.genfromtxt(aero_csv, delimiter=',', names=True)
    # Use both sides to impose the specified symmetric structural load case.
    order=np.argsort(aero['y_m']); ay=aero['y_m'][order]
    def interpolate(column):
        vals=aero[column][order]
        return .5*(np.interp(y,ay,vals)+np.interp(-y,ay,vals))
    lift=interpolate('lift_N_per_m')
    drag=interpolate('profile_drag_N_per_m')+interpolate('induced_drag_N_per_m')
    cm=interpolate('section_moment_Nm_per_m')
    chord=interpolate('chord_m'); twist=interpolate('twist_deg')
    incidence=definition.get('cruise',{}).get('aircraft_incidence_deg',0.)
    beta=np.deg2rad(twist+incidence)
    # CM is supplied about quarter chord; translate to the C/5 chord-line axis.
    lever_x=.05*chord*np.cos(beta); lever_z=-.05*chord*np.sin(beta)
    pitching_torque=cm-lever_x*lift+lever_z*drag
    rib_force=[-r['mass_each_kg']*settings.gravity_m_s2 if r['y_m']>0 else 0. for r in ribs]
    rib_torque=[-f*r['centroid_aft_of_axis_m'] for f,r in zip(rib_force,ribs)]
    fallback_y=[]
    if spine_alignment in ['resultant-camber','resultant-rear-wall']:
        for i,station in enumerate(y):
            polygon,c,_,_=section_polygon(definition,station)
            radius=diameter[i]/2 if spine_alignment=='resultant-rear-wall' else 0.
            center,valid=force_axis_center(polygon,c,beta[i],lift[i],drag[i],cm[i],radius)
            if not valid: fallback_y.append(float(station))
            shift_x=c*((center[0]-.2)*np.cos(beta[i])+center[1]*np.sin(beta[i]))
            shift_z=c*(-(center[0]-.2)*np.sin(beta[i])+center[1]*np.cos(beta[i]))
            pitching_torque[i]+=shift_x*lift[i]-shift_z*drag[i]
        for i,r in enumerate(ribs):
            station=r['y_m']
            polygon,c,twist,_=section_polygon(definition,station)
            angle=np.deg2rad(twist+incidence)
            center,valid=force_axis_center(polygon,c,angle,np.interp(station,y,lift),
                                          np.interp(station,y,drag),np.interp(station,y,cm),
                                          r['tube_od_mm']/2000 if spine_alignment=='resultant-rear-wall' else 0.)
            shift_x=c*((center[0]-.2)*np.cos(angle)+center[1]*np.sin(angle))
            rib_torque[i]=-rib_force[i]*(r['centroid_aft_of_axis_m']-shift_x)
            r['aligned_spine_x_over_c']=float(center[0])
            r['aligned_spine_z_over_c']=float(center[1])
            r['aligned_spine_has_intersection']=bool(valid)
            clearance=circle_clearance(polygon,center)*c*2*1000
            r['aligned_available_circle_diameter_mm']=clearance
            r['aligned_tube_fits']=bool(clearance>=r['tube_od_mm'])
    net_force=(lift-mass_per_m*settings.gravity_m_s2)*dy
    solution=integrate_beam(edges, net_force, pitching_torque*dy, EI,GJ,
                            rib_y,rib_force,rib_torque)
    unbraced=solution
    wire_results=[]
    point_y=list(rib_y); point_force=list(rib_force); point_torque=list(rib_torque)
    if wires:
        # Half of each straight wire's self-weight is carried by each endpoint.
        masses=[np.pi*w.diameter_m**2/4*np.hypot(w.attach_y_m,w.anchor_drop_m)*w.density_kg_m3 for w in wires]
        endpoint_weights=np.array(masses)*settings.gravity_m_s2/2
        locations=[w.attach_y_m for w in wires]
        with_weight=integrate_beam(edges,net_force,pitching_torque*dy,EI,GJ,
            point_y+locations,point_force+list(-endpoint_weights),point_torque+[0.]*len(wires))
        influence=[]
        for location in locations:
            unit=integrate_beam(edges,np.zeros(len(y)),np.zeros(len(y)),EI,GJ,[location],[1.],[0.])
            influence.append(np.interp(locations,edges,unit['bending_deflection_m']))
        compliance=np.asarray(influence).T
        free=np.interp(locations,edges,with_weight['bending_deflection_m'])
        wire_results=solve_wires(free,compliance,wires)
        for i,(w,r) in enumerate(zip(wires,wire_results)):
            r.update(settings=asdict(w),endpoint_weight_down_N=float(endpoint_weights[i]),count=2,mass_total_kg=2*masses[i])
            point_y.append(w.attach_y_m)
            point_force.append(-r['vertical_point_load_down_N']-endpoint_weights[i]); point_torque.append(0.)
        solution=integrate_beam(edges,net_force,pitching_torque*dy,EI,GJ,point_y,point_force,point_torque)
    aero_only=integrate_beam(edges,lift*dy,pitching_torque*dy,EI,GJ)
    drag_solution=integrate_beam(edges,drag*dy,np.zeros(len(y)),EI,GJ)
    I=EI/settings.E_Pa
    stress=np.divide(solution['bending_moment_Nm']*diameter/2,I,
                     out=np.zeros(len(y)),where=np.isfinite(I))
    mass_tubes=sum(t['mass_total_kg'] for t in tube_masses)
    mass_ribs=sum(r['mass_each_kg']*r['multiplicity'] for r in ribs)
    end_index=int(np.argmin(abs(edges-tubes[-1].end_m)))
    summary=dict(settings=asdict(settings), G_Pa=settings.G_Pa, span_m=2*half,
        spine_alignment=spine_alignment,
        alignment_fallback_cell_range_m=[min(fallback_y),max(fallback_y)] if fallback_y else None,
        tube_end_halfspan_m=tubes[-1].end_m, rigid_tip_extension_each_m=half-tubes[-1].end_m,
        overlaps_m=[settings.overlap_diameters*t.od_m for t in tubes[1:]],
        adapter_radial_gaps_mm=[(a.id_m-b.od_m)*500 for a,b in zip(tubes[:-1],tubes[1:])],
        tube_mass_kg=mass_tubes, rib_mass_kg=mass_ribs,
        wire_mass_kg=sum(r['mass_total_kg'] for r in wire_results),
        total_mass_kg=mass_tubes+mass_ribs+sum(r['mass_total_kg'] for r in wire_results),
        rib_count=int(sum(r['multiplicity'] for r in ribs)),
        aerodynamic_lift_N=float(2*np.sum(lift*dy)),
        root_vertical_shear_N=float(np.sum(net_force)+sum(point_force)),
        root_bending_moment_Nm=float(net_force@y+np.dot(point_y,point_force)),
        root_torque_Nm=float(np.sum(pitching_torque*dy)+sum(rib_torque)),
        root_aerodynamic_torque_Nm=float(np.sum(pitching_torque*dy)),
        root_rib_weight_torque_Nm=float(sum(rib_torque)),
        tube_end_deflection_m=float(solution['bending_deflection_m'][end_index]),
        tip_deflection_rigid_extension_m=float(solution['bending_deflection_m'][-1]),
        tip_bending_slope_deg=float(solution['bending_slope_deg'][-1]),
        tip_twist_deg=float(solution['torsional_twist_deg'][-1]),
        tip_dragwise_deflection_m=float(drag_solution['bending_deflection_m'][-1]),
        tip_deflection_aero_only_m=float(aero_only['bending_deflection_m'][-1]),
        max_nominal_bending_stress_MPa=float(np.max(abs(stress))/1e6),
        profiles_needing_larger_chord_at_literal_C5=[r['y_m'] for r in ribs if not r['fits_chordline_axis']],
        profiles_needing_larger_chord_with_vertical_recentering=[r['y_m'] for r in ribs if not r['fits_recentered_axis']],
        warnings=[
            'Linear undeformed-load screening only; not a geometrically nonlinear or coupled aeroelastic solution.',
            'Root held at zero displacement, slope and twist; no fuselage mount compliance or bracing.',
            'C/5 is the chord-line axis. Prior section offsets are removed for the straight backbone layout; stored rigid-wing aerodynamic loads are reused.',
            'Last tip segment is an ideal rigid load collector with unknown additional flex, torsion and mass.',
            'Tube mass includes overlap material; stiffness uses only the largest OD present.',
            'Ribs are complete solid 1 mm sheet outlines with no holes, including no tube holes; masses are gross blanks.',
            'Sleeves, adhesive, adapters, covering, mounts and tip structure are excluded from mass and stiffness.',
            'No strength allowables, local buckling or joint failure model; bending stress is nominal only.'
        ])
    if spine_alignment in ['resultant-camber','resultant-rear-wall']:
        summary['warnings'][2]='Profiles are geometrically restacked to a straight cruise-resultant/camber spine using saved aerodynamic loads, without an aerodynamic rerun. Where no intersection exists, use C/5 camber fallback.'
        if spine_alignment=='resultant-rear-wall':
            summary['warnings'][2]+=' Spine center is ahead of the crossing; the crossing lies on its rear circumference.'
        summary['aligned_tube_fit_failures_y_m']=[r['y_m'] for r in ribs if not r['aligned_tube_fits']]
    if np.max(abs(solution['bending_slope_deg']))>5 or abs(summary['tip_twist_deg'])>5:
        summary['warnings'].append('Large rotations invalidate small-deflection accuracy; reported deformation is a flexibility diagnostic, not a physical final shape.')
    fields={k:v for k,v in solution.items() if not k.startswith('cell_') and len(v)==len(edges)}
    fields['dragwise_deflection_m']=drag_solution['bending_deflection_m']
    if wires:
        summary['wires']=wire_results
        if len(wire_results)==1: summary['wire']=wire_results[0]
        summary['wire_compliance_matrix_m_N']=compliance.tolist()
        summary['unbraced_tip_deflection_m']=float(unbraced['bending_deflection_m'][-1])
        summary['warnings'][1]='Root held at zero displacement, slope and twist; elastic tension-only wires solved simultaneously, zero pretension and rigid lower anchor.'
        summary['warnings'].extend([
            'Wire is a solid circular steel section, E=200 GPa and density 7850 kg/m³; stranded cable needs actual metallic area and effective modulus.',
            'Wire spanwise force is reported as tube compression, but axial shortening, beam-column effects, buckling, sag and anchor flexibility are omitted.',
            'Half wire weight is carried at each endpoint; fittings and lower-anchor structure are excluded. Steel grade and termination allowables are unspecified.'
        ])
        fields['unbraced_bending_deflection_m']=unbraced['bending_deflection_m']
    solution['EI_Nm2']=EI
    return summary, ribs, tube_masses, fields, solution


def plot_results(output,summary,ribs,fields,solution):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    y=fields['y_m']
    axes[0,0].plot(y,fields['bending_deflection_m']); axes[0,0].set_ylabel('Linear upward deflection (m)')
    axes[0,1].plot(y,fields['bending_slope_deg'],label='Bending slope')
    axes[0,1].plot(y,fields['torsional_twist_deg'],label='Torsional twist, nose-up +')
    axes[0,1].set_ylabel('Rotation (degrees)'); axes[0,1].legend()
    axes[1,0].plot(solution['cell_y_m'],solution['bending_moment_Nm']); axes[1,0].set_ylabel('Bending moment (N m)')
    axes[1,1].plot([r['y_m'] for r in ribs],[r['tube_od_mm'] for r in ribs],'o-',label='Tube OD')
    axes[1,1].plot([r['y_m'] for r in ribs],[r['available_circle_diameter_at_chordline_mm'] for r in ribs],'o-',label='Fits at C/5 chord line')
    axes[1,1].plot([r['y_m'] for r in ribs],[r['available_circle_diameter_recentered_mm'] for r in ribs],'o-',label='Fits at C/5, shifted vertically')
    axes[1,1].set_ylabel('Tube / available circle diameter (mm)'); axes[1,1].legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel('Distance from centerline (m)'); ax.grid(alpha=.25)
        for boundary in [3,8.88,9.82]: ax.axvline(boundary,color='grey',ls=':',alpha=.5)
    fig.suptitle('20 m wing · unbraced tube backbone · linear flexibility screening\nLarge predicted rotations: deformation is outside the linear model’s valid range')
    fig.savefig(output/'structure.png',dpi=180); plt.close(fig)
    if 'wires' in summary:
        fig,axes=plt.subplots(3,2,figsize=(12,11),layout='constrained')
        axes[0,0].plot(y,fields['unbraced_bending_deflection_m'],label='Without wire')
        axes[0,0].plot(y,fields['bending_deflection_m'],label='With wire'); axes[0,0].legend()
        axes[0,0].set_ylabel('Upward deflection (m)')
        axes[0,1].plot(y,fields['bending_deflection_m'],color='tab:orange')
        for w in summary['wires']:
            attach=w['settings']['attach_y_m']; drop=w['settings']['anchor_drop_m']
            axes[0,1].plot([0,attach],[-drop,w['attachment_deflection_m']],'--',label=f"{w['settings']['diameter_m']*1000:g} mm wire at {attach:g} m")
            axes[0,1].plot(attach,w['attachment_deflection_m'],'ko')
        axes[0,1].legend(fontsize=8)
        axes[0,1].set_ylabel('Braced deflection / anchor height (m)')
        axes[1,0].plot(solution['cell_y_m'],solution['bending_moment_Nm'])
        axes[1,0].set_ylabel('Bending moment (N m)')
        axes[1,1].plot(y,fields['bending_slope_deg'],label='Bending slope')
        axes[1,1].plot(y,fields['torsional_twist_deg'],label='Torsional twist'); axes[1,1].legend()
        axes[1,1].set_ylabel('Rotation (degrees)')
        finite=np.isfinite(solution['EI_Nm2'])
        axes[2,0].step(solution['cell_y_m'][finite],solution['EI_Nm2'][finite],where='mid')
        axes[2,0].set_ylabel('EI (N m²)')
        axes[2,0].axvspan(summary['tube_end_halfspan_m'],summary['span_m']/2,color='grey',alpha=.15)
        axes[2,0].text(.98,.9,'Tip extension: ideal rigid\nEI not specified',transform=axes[2,0].transAxes,ha='right',fontsize=8)
        axes[2,1].plot(y,fields['bending_deflection_m'],color='tab:orange')
        axes[2,1].axhline(0,color='gray',ls=':',lw=.8)
        axes[2,1].set_ylabel('Upward deflection (m)')
        axes[2,1].set_aspect('equal',adjustable='box')
        axes[2,1].set_title('Equal horizontal and vertical scales',fontsize=10)
        for ax in axes.flat:
            ax.set_xlabel('Distance from centerline (m)'); ax.grid(alpha=.2)
            for w in summary['wires']: ax.axvline(w['settings']['attach_y_m'],color='grey',ls=':')
        wire_label=' + '.join(f"{w['settings']['diameter_m']*1000:g} mm at {w['settings']['attach_y_m']:g} m" for w in summary['wires'])
        fig.suptitle(f'20 m wing · {wire_label} per side · anchor 1.5 m below spine\nLinear beam + coupled elastic wires; beam-column effects remain unresolved')
        fig.savefig(output/'wire_deflection.png',dpi=180); plt.close(fig)


def plot_rib_fit(output,definition,ribs):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,3,figsize=(14,10),layout='constrained')
    for ax,r in zip(axes.flat,ribs):
        polygon,chord,twist,_=section_polygon(definition,r['y_m'])
        points=polygon*chord*1000
        ax.fill(points[:,0],points[:,1],color='#e4edf3')
        ax.plot(points[:,0],points[:,1],color='#253e53',lw=1)
        x=.2*chord*1000; radius=r['tube_od_mm']/2
        if radius:
            ax.add_patch(plt.Circle((x,0),radius,fill=False,color='#c14c41',label='Chord-line axis'))
            ax.add_patch(plt.Circle((x,r['recommended_axis_height_above_chord_mm']),radius,fill=False,color='#24866b',label='Recentered vertically'))
        ax.set_title(f"y={r['y_m']:g} m · c={chord:.3f} m · tube {r['tube_od_mm']:g} mm",fontsize=9)
        ax.set_aspect('equal'); ax.set_xlabel('Chordwise (mm)',fontsize=8)
        ax.set_ylabel('Height (mm)',fontsize=8); ax.grid(alpha=.2)
    axes.flat[-1].axis('off')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles,labels,loc='center')
    fig.suptitle('Solid rib blanks and tube fit at 20% chord\nLocal untwisted coordinates; no sleeve allowance or holes removed')
    fig.savefig(output/'rib_fit.png',dpi=180); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    default=ROOT/'results/wing_optimizer/span20m_250W_7profiles_30min'
    parser.add_argument('--wing',type=Path,default=default/'wing.json')
    parser.add_argument('--loads',type=Path,default=default/'spanwise.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_structure/20m_tube_backbone')
    parser.add_argument('--cells-per-m',type=int,default=100)
    parser.add_argument('--settings',type=Path,help='JSON overrides for Settings fields (tube sizes, lengths, material, rib spacing).')
    parser.add_argument('--spine-alignment',choices=['chordline','resultant-camber','resultant-rear-wall'],default='chordline')
    parser.add_argument('--wire-attach',type=float,help='Wire attachment half-span distance in m; enables one wire per side.')
    parser.add_argument('--wire-drop',type=float,default=1.5)
    parser.add_argument('--wire-diameter-mm',type=float,default=2.)
    parser.add_argument('--second-wire-attach',type=float)
    parser.add_argument('--second-wire-diameter-mm',type=float,default=1.5)
    args=parser.parse_args()
    definition=json.loads(args.wing.read_text())
    overrides=json.loads(args.settings.read_text()) if args.settings else {}
    overrides.setdefault('cells_per_m',args.cells_per_m)
    settings=Settings(**overrides)
    wire=WireSettings(attach_y_m=args.wire_attach,anchor_drop_m=args.wire_drop,
                      diameter_m=args.wire_diameter_mm/1000) if args.wire_attach is not None else None
    if args.second_wire_attach is not None:
        if wire is None: parser.error('Second wire requires --wire-attach.')
        wire=[wire,WireSettings(attach_y_m=args.second_wire_attach,anchor_drop_m=args.wire_drop,
                               diameter_m=args.second_wire_diameter_mm/1000)]
    summary,ribs,tubes,fields,solution=analyze(definition,args.loads,settings,args.spine_alignment,wire)
    summary['source_wing']=str(args.wing); summary['source_loads']=str(args.loads)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'structure.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_csv(args.output/'ribs.csv',ribs); write_csv(args.output/'tubes.csv',tubes)
    mass_items=[dict(component=t['name'],quantity=t['count'],mass_kg=t['mass_total_kg']) for t in tubes]
    mass_items.append(dict(component='Solid 1 mm carbon ribs',quantity=summary['rib_count'],mass_kg=summary['rib_mass_kg']))
    for w in summary.get('wires',[]):
        mass_items.append(dict(component=f"Steel wires {w['settings']['diameter_m']*1000:g} mm at {w['settings']['attach_y_m']:g} m",quantity=2,mass_kg=w['mass_total_kg']))
    write_csv(args.output/'weight_breakdown.csv',mass_items)
    profiles=[rib_definition(definition,s['span_fraction']*definition['span_m']/2,
                             tube_layout(settings),settings) for s in definition['sections']]
    write_csv(args.output/'design_profiles.csv',profiles)
    write_csv(args.output/'deflections.csv',[dict(zip(fields,values)) for values in zip(*fields.values())])
    write_csv(args.output/'internal_loads.csv',[dict(zip(['y_m','shear_N','bending_moment_Nm','internal_torque_Nm'],values)) for values in zip(solution['cell_y_m'],solution['shear_N'],solution['bending_moment_Nm'],solution['internal_torque_Nm'])])
    write_csv(args.output/'stiffness.csv',[dict(y_m=float(y),EI_Nm2=float(ei) if np.isfinite(ei) else None,
        ideal_rigid_tip_extension=bool(not np.isfinite(ei))) for y,ei in zip(solution['cell_y_m'],solution['EI_Nm2'])])
    plot_results(args.output,summary,ribs,fields,solution)
    plot_rib_fit(args.output,definition,ribs)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
