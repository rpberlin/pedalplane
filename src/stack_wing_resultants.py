"""Stack cruise sections on camber-line / aerodynamic-resultant intersections.

Uses saved rigid-wing lift, total drag and quarter-chord moment. This geometric
restacking does not update the aerodynamic solution or establish stability.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from wing_structure import (ROOT, Settings, tube_layout, section_polygon,
                            circle_clearance, write_csv)


def resultant_intersection(x, camber, chord, beta_rad, lift, drag, moment):
    """Return intersections, local x/c. +x aft, +z up, +moment nose-up.

    About p: M_p = M_quarter + (x_p-x_quarter)*L
                                  - (z_p-z_quarter)*D.
    """
    c,s=np.cos(beta_rad),np.sin(beta_rad)
    def residual(u):
        z=np.interp(u,x,camber)
        px=chord*((u-.25)*c+z*s)
        pz=chord*(-(u-.25)*s+z*c)
        return moment+px*lift-pz*drag
    values=np.array([residual(u) for u in x])
    roots=[]
    for i in range(len(x)-1):
        if values[i]==0: roots.append(float(x[i]))
        elif values[i]*values[i+1]<0:
            roots.append(float(brentq(residual,x[i],x[i+1],xtol=1e-14)))
    if values[-1]==0: roots.append(float(x[-1]))
    return roots,residual


def build_stack(definition,loads,profile_count=9):
    half=definition['span_m']/2
    raw=np.genfromtxt(loads,delimiter=',',names=True)
    order=np.argsort(raw['y_m']); ay=raw['y_m'][order]
    tubes=tube_layout(Settings())
    rows=[]; shapes=[]
    for y in np.linspace(0,half,profile_count):
        polygon,chord,twist,foil=section_polygon(definition,y)
        n=len(polygon)//2; x=polygon[:n,0]
        camber=(polygon[:n,1]+polygon[n:,1][::-1])/2
        def value(key):
            v=raw[key][order]
            return float(.5*(np.interp(y,ay,v)+np.interp(-y,ay,v)))
        lift=value('lift_N_per_m')
        drag=value('profile_drag_N_per_m')+value('induced_drag_N_per_m')
        moment=value('section_moment_Nm_per_m')
        tip=np.isclose(y,half)
        if tip:
            # Classical lifting-line endpoint: circulation and induced drag vanish.
            # Profile drag and section moment use their nearest saved one-sided limit.
            lift=0.; drag=value('profile_drag_N_per_m')
        beta=np.deg2rad(twist+definition['cruise']['aircraft_incidence_deg'])
        roots,residual=resultant_intersection(x,camber,chord,beta,lift,drag,moment)
        rotation=np.array([[np.cos(beta),np.sin(beta)],[-np.sin(beta),np.cos(beta)]])
        valid=bool(roots)
        # A nonintersecting tip is shown at its camber/C5 point as an explicit
        # plotting fallback; it is not claimed to be moment-free.
        u=roots[0] if valid else .2
        center=np.array([u,np.interp(u,x,camber)])
        points=(polygon-center)*chord@rotation.T
        meanline=(np.column_stack([x,camber])-center)*chord@rotation.T
        active=[t for t in tubes if t.start_m-1e-10<=y<=t.end_m+1e-10]
        od=max([t.od_m for t in active],default=0.)
        radius=circle_clearance(polygon,center)*chord
        original_point=(center-np.array([.2,0.]))*chord@rotation.T
        row=dict(y_m=float(y),airfoil_blend=foil,chord_m=chord,twist_deg=twist,
                 total_cruise_chord_angle_deg=float(np.rad2deg(beta)),
                 lift_N_per_m=lift,drag_N_per_m=drag,quarter_chord_moment_Nm_per_m=moment,
                 has_camber_intersection=valid,
                 intersection_x_over_c=u if valid else None,
                 intersection_z_over_c=float(center[1]) if valid else None,
                 shift_x_from_old_C5_m=float(-original_point[0]) if valid else None,
                 shift_z_from_old_C5_m=float(-original_point[1]) if valid else None,
                 aerodynamic_moment_about_spine_Nm_per_m=float(residual(u)),
                 tube_od_mm=od*1000,available_circle_diameter_mm=2*radius*1000,
                 tube_fits=bool(2*radius>=od),
                 note='Endpoint: L=0; nearest one-sided profile drag and moment; C/5 camber plotting fallback.' if tip else 'Interpolated saved cruise loads; offsets replaced by moment-free stacking translation.')
        rows.append(row)
        shapes.append((points,meanline,rotation,center,valid))
    return rows,shapes


def plot_stack(output,rows,shapes):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(13,7),layout='constrained')
    colors=plt.get_cmap('viridis')(np.linspace(.05,.95,len(rows)))
    for color,r,(points,meanline,rotation,center,valid) in zip(colors,rows,shapes):
        label=f"y={r['y_m']:g} m · c={r['chord_m']:.3f} m · twist={r['twist_deg']:.2f}°"
        if valid: label+=f" · spine={100*r['intersection_x_over_c']:.1f}%c"
        else: label+=' · NO INTERSECTION (C/5 fallback)'
        ax.plot(points[:,0]*1000,points[:,1]*1000,color=color,lw=1.5,ls='-' if valid else '--',label=label)
        ax.plot(meanline[:,0]*1000,meanline[:,1]*1000,color=color,lw=.6,ls=':',alpha=.7)
        if r['tube_od_mm']:
            ax.add_patch(plt.Circle((0,0),r['tube_od_mm']/2,color=color,fill=False,lw=.8,alpha=.7))
        if valid:
            force=np.array([r['drag_N_per_m'],r['lift_N_per_m']]); force/=np.linalg.norm(force)
            ax.plot(np.array([-65,65])*force[0],np.array([-65,65])*force[1],color=color,lw=.6,alpha=.5)
    ax.plot(0,0,'k+',ms=12,mew=2)
    ax.set_aspect('equal'); ax.grid(alpha=.2)
    ax.set_xlabel('Aft distance from spine (mm)'); ax.set_ylabel('Height above spine (mm)')
    ax.set_title('Nine uniformly spaced profiles · cruise resultant / camber-line stacking\nActual chords and twist + cruise incidence; dotted camber lines, circles = local tubes')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2,fontsize=8)
    fig.savefig(output/'stack.png',dpi=180); fig.savefig(output/'stack.svg'); plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(14,9),layout='constrained')
    for ax,color,r,(points,meanline,rotation,center,valid) in zip(axes.flat,colors,rows,shapes):
        ax.plot(points[:,0]*1000,points[:,1]*1000,color=color)
        ax.plot(meanline[:,0]*1000,meanline[:,1]*1000,':',color='gray')
        if r['tube_od_mm']: ax.add_patch(plt.Circle((0,0),r['tube_od_mm']/2,fill=False,color='black'))
        ax.plot(0,0,'k+')
        if valid:
            force=np.array([r['drag_N_per_m'],r['lift_N_per_m']]); force/=np.linalg.norm(force)
            ax.annotate('',xy=force*60,xytext=-force*45,arrowprops=dict(arrowstyle='->',color='#bd4c39'))
        title=f"y={r['y_m']:g} m · tube {r['tube_od_mm']:g} mm"
        title+=f" · {r['intersection_x_over_c']*100:.1f}%c" if valid else ' · no intersection'
        ax.set_title(title,fontsize=9); ax.set_aspect('equal'); ax.grid(alpha=.2)
        ax.set_xlabel('Aft of spine (mm)',fontsize=8); ax.set_ylabel('Up (mm)',fontsize=8)
    fig.suptitle('Cruise section resultants pass through the spine / camber intersection\nTip uses C/5 camber fallback; zero local lift prevents the requested alignment there')
    fig.savefig(output/'sections.png',dpi=180); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base=ROOT/'results/wing_optimizer/span20m_250W_7profiles_30min'
    parser.add_argument('--wing',type=Path,default=base/'wing.json')
    parser.add_argument('--loads',type=Path,default=base/'spanwise.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_structure/cruise_resultant_stack')
    args=parser.parse_args()
    definition=json.loads(args.wing.read_text())
    rows,shapes=build_stack(definition,args.loads)
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/'profiles.csv',rows)
    summary=dict(profile_count=9,halfspan_stations_m=[r['y_m'] for r in rows],
        source_wing=str(args.wing),source_loads=str(args.loads),
        max_moment_residual_Nm_per_m=max(abs(r['aerodynamic_moment_about_spine_Nm_per_m']) for r in rows if r['has_camber_intersection']),
        missing_intersections_y_m=[r['y_m'] for r in rows if not r['has_camber_intersection']],
        tube_fit_failures_y_m=[r['y_m'] for r in rows if not r['tube_fits']],
        note='Nine geometric samples of the existing seven-profile wing, not a new aerodynamic solve. Replaces offsets. Zero local aerodynamic torque only at this cruise point; does not remove bending, gravity torque or off-design moments. Tip fallback is not aligned.')
    (args.output/'stack.json').write_text(json.dumps(summary,indent=2)+'\n')
    plot_stack(args.output,rows,shapes)
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
