"""Cruise resultant at the forward tube wall, tube center on the camber line.

This is a geometry preview using saved rigid-wing loads, not a stability or
coupled aeroelastic calculation. Forward wall means the upstream intersection
of the circular tube wall with the camber line (not necessarily its x minimum).
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from wing_structure import (ROOT,Settings,tube_layout,section_polygon,
                            circle_clearance,write_csv,camber_wall_center)
from stack_wing_resultants import resultant_intersection


def aft_camber_center(x,camber,intersection,chord,radius):
    """Center lies aft on camber, at exactly radius from the force-line point."""
    if radius<=0: return intersection.copy()
    def residual(u):
        delta=np.array([u,np.interp(u,x,camber)])-intersection
        return chord*np.linalg.norm(delta)-radius
    candidates=x[x>intersection[0]]
    left=float(intersection[0])
    for right in candidates:
        if residual(right)>=0:
            u=brentq(residual,left,right,xtol=1e-14)
            return np.array([u,np.interp(u,x,camber)])
        left=right
    raise ValueError('Insufficient camber length aft of resultant to place the tube center.')


def generate(definition,loads,settings,stations,wall='forward'):
    raw=np.genfromtxt(loads,delimiter=',',names=True)
    order=np.argsort(raw['y_m']); ay=raw['y_m'][order]
    tubes=tube_layout(settings)
    rows=[]; drawing=[]
    half=definition['span_m']/2
    for y in stations:
        polygon,c,twist,foil=section_polygon(definition,y)
        n=len(polygon)//2; x=polygon[:n,0]
        camber=(polygon[:n,1]+polygon[n:,1][::-1])/2
        def value(key):
            return float(.5*(np.interp(y,ay,raw[key][order])+np.interp(-y,ay,raw[key][order])))
        lift=value('lift_N_per_m'); drag=value('profile_drag_N_per_m')+value('induced_drag_N_per_m')
        moment=value('section_moment_Nm_per_m')
        if np.isclose(y,half):
            lift=0.; drag=value('profile_drag_N_per_m')
        beta=np.deg2rad(twist+definition['cruise']['aircraft_incidence_deg'])
        rot=np.array([[np.cos(beta),np.sin(beta)],[-np.sin(beta),np.cos(beta)]])
        roots,moment_about=resultant_intersection(x,camber,c,beta,lift,drag,moment)
        active=[t for t in tubes if t.start_m-1e-9<=y<=t.end_m+1e-9]
        od=max([t.od_m for t in active],default=0.)
        id_=max(active,key=lambda t:t.od_m).id_m if active else 0.
        valid=bool(roots)
        intersection=np.array([roots[0],np.interp(roots[0],x,camber)]) if valid else None
        center=camber_wall_center(x,camber,intersection,c,od/2,1 if wall=='forward' else -1) if valid else np.array([.2,np.interp(.2,x,camber)])
        points=(polygon-center)*c@rot.T*1000
        meanline=(np.column_stack([x,camber])-center)*c@rot.T*1000
        force_point=(intersection-center)*c@rot.T*1000 if valid else None
        clearance=2*c*circle_clearance(polygon,center)*1000
        rows.append(dict(y_m=float(y),airfoil_blend=foil,chord_m=c,twist_deg=twist,
            tube_od_mm=od*1000,tube_id_mm=id_*1000,
            intersection_x_over_c=float(intersection[0]) if valid else None,
            intersection_z_over_c=float(intersection[1]) if valid else None,
            spine_center_x_over_c=float(center[0]),spine_center_z_over_c=float(center[1]),
            has_resultant_intersection=valid,
            available_circle_diameter_mm=clearance,tube_fits=bool(clearance>=od*1000),
            wall_distance_error_mm=float(np.linalg.norm(force_point)-od*500) if valid and od else None,
            lift_N_per_m=lift,drag_N_per_m=drag,
            aerodynamic_moment_about_spine_Nm_per_m=float(moment_about(center[0])),
            note=f'{wall.capitalize()} camber/wall crossing at cruise resultant.' if valid else 'No resultant/camber intersection and no tube at tip; C/5 camber plotting fallback.'))
        drawing.append((points,meanline,force_point))
    return rows,drawing,tubes


def plot(output,rows,drawing,wall='forward'):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(3,3,figsize=(17,8),layout='constrained')
    for ax,r,(points,camber,force_point) in zip(axes.flat,rows,drawing):
        ax.fill(points[:,0],points[:,1],color='#e4edf4')
        ax.plot(points[:,0],points[:,1],color='#23455e',lw=1.3)
        ax.plot(camber[:,0],camber[:,1],'--',color='#16836d',lw=1)
        radius=r['tube_od_mm']/2
        if radius:
            ax.add_patch(plt.Circle((0,0),radius,fill=False,color='#202020',lw=1.4))
            ax.add_patch(plt.Circle((0,0),r['tube_id_mm']/2,fill=False,color='#777777',lw=.8))
            ax.plot(0,0,'k+',ms=7)
        if force_point is not None:
            force=np.array([r['drag_N_per_m'],r['lift_N_per_m']]); force/=np.linalg.norm(force)
            ax.plot(*force_point,'o',color='#c24b37',ms=4)
            ax.plot(*np.column_stack([force_point-force*35,force_point+force*90]),':',color='#c24b37',lw=.8)
            ax.annotate('',xy=force_point+force*85,xytext=force_point,
                arrowprops=dict(arrowstyle='-|>',mutation_scale=12,color='#c24b37',lw=1.6))
        else:
            ax.text(.5,.8,'No camber-line intersection\nNo tube at this station',transform=ax.transAxes,
                    ha='center',fontsize=8,color='#a43e2d')
        ax.set_title(f"y={r['y_m']:g} m · c={r['chord_m']:.3f} m · twist={r['twist_deg']:.2f}°\n"
                     + (f"tube {r['tube_od_mm']:g}/{r['tube_id_mm']:g} mm · center {r['spine_center_x_over_c']*100:.1f}%c" if radius else 'Tip extension'),fontsize=10)
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlim(-420,550); ax.set_ylim(-125,140)
        ax.set_xlabel('Aft of spine center (mm)',fontsize=8); ax.set_ylabel('Up (mm)',fontsize=8)
        ax.grid(alpha=.18); ax.tick_params(labelsize=8)
    handles=[Line2D([0],[0],color='#23455e',label='Airfoil outline'),
             Line2D([0],[0],ls='--',color='#16836d',label='Camber line'),
             Line2D([0],[0],color='#202020',label='Tube outer / inner wall'),
             Line2D([0],[0],marker='+',color='black',ls='',label='Spine center'),
             Line2D([0],[0],color='#c24b37',marker='o',label='Cruise resultant line / arrow')]
    fig.legend(handles=handles,loc='outside lower center',ncol=5,fontsize=9)
    fig.suptitle('3° washout wing · 50/46.5 mm center, 38/34.5 mm intermediate, 15/14 mm outer tubes\n'
                 f'Spine center on camber; {wall} tube wall at resultant/camber crossing · arrows show direction, equal display length',fontsize=13)
    fig.savefig(output/'nine_profiles.png',dpi=180); fig.savefig(output/'nine_profiles.svg'); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base=ROOT/'results/wing_design/20m_3deg_washout'
    parser.add_argument('--wing',type=Path,default=base/'wing.json')
    parser.add_argument('--loads',type=Path,default=base/'spanwise.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_structure/50mm_forward_wall_stack')
    parser.add_argument('--wall',choices=['forward','rear'],default='forward')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    definition=json.loads(args.wing.read_text())
    settings=Settings(central_od_m=.050,central_id_m=.0465,intermediate_od_m=.038,intermediate_id_m=.0345)
    # Seven original control stations plus two on the short outer tube.
    stations=sorted([s['span_fraction']*definition['span_m']/2 for s in definition['sections']]+[9.,9.75])
    rows,drawing,tubes=generate(definition,args.loads,settings,stations,args.wall)
    write_csv(args.output/'profiles.csv',rows)
    summary=dict(settings=asdict(settings),source_wing=str(args.wing),source_loads=str(args.loads),
        stations_m=stations,tubes=[dict(name=t.name,start_m=t.start_m,end_m=t.end_m,od_mm=t.od_m*1000,id_mm=t.id_m*1000) for t in tubes],
        tip_extension_each_m=definition['span_m']/2-tubes[-1].end_m,
        overlap_lengths_m=[settings.overlap_diameters*t.od_m for t in tubes[1:]],
        tube_fit_failures_y_m=[r['y_m'] for r in rows if not r['tube_fits']],
        missing_intersections_y_m=[r['y_m'] for r in rows if not r['has_resultant_intersection']],
        placement_rule=f'Tube center on camber, {"aft" if args.wall=="forward" else "ahead"} of resultant/camber intersection, which lies exactly on {args.wall} tube circumference.',
        notes=['Nine panels are the seven original wing stations plus 9 and 9.75 m to show the short outer tube.',
               'Wall crossing follows the camber line, not necessarily the x extremity of the circle.',
               'Cruise load direction and pitching moment reused from the saved rigid wing; restacking needs aerodynamic recomputation.',
               f'This placement creates a {"nose-up" if args.wall=="forward" else "nose-down"} aerodynamic moment about the spine at cruise; it does not demonstrate restoring torsional stiffness or aircraft stability.',
               'Tip has no local resultant/camber crossing under the zero-lift endpoint approximation; no tube is drawn there.'])
    (args.output/'spine_definition.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'tube_settings.json').write_text(json.dumps(asdict(settings),indent=2)+'\n')
    plot(args.output,rows,drawing,args.wall)
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
