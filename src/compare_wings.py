"""Compare the two repository wings using FlexFoil nonlinear lifting-line loads."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wing_layout import rectangular_wing, main_wing
from wing_aerodynamics import build_polar_library, solve_wing, geometry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed',type=float,default=10.)
    parser.add_argument('--alpha',type=float,default=10.)
    parser.add_argument('--polar-library',type=Path,default=Path(__file__).resolve().parents[1]/'results/wing_comparison/polars')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results/wing_comparison')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    wings={'rectangular_9m':rectangular_wing(),'tapered_17m':main_wing()}
    names={s.airfoil_file.name for wing in wings.values() for s in wing.sections}
    polars=build_polar_library(args.polar_library,names)
    all_summaries={};grids=[];results={}
    for name,wing in wings.items():
        for modes in [12,24,40,64]:
            summary,table,coeff=solve_wing(wing,polars,alpha_deg=args.alpha,speed_m_s=args.speed,n_modes=modes)
            grids.append(dict(wing=name,**summary))
            print(name,modes,summary,flush=True)
        earlier=grids[-2]
        quadrature,_,_=solve_wing(wing,polars,alpha_deg=args.alpha,speed_m_s=args.speed,n_modes=64,integration_points=800)
        summary['quadrature_induced_drag_relative_change']=abs(summary['induced_drag_N']-quadrature['induced_drag_N'])/summary['induced_drag_N']
        summary['quadrature_profile_drag_relative_change']=abs(summary['profile_drag_N']-quadrature['profile_drag_N'])/summary['profile_drag_N']
        summary['grid_lift_relative_change']=abs(summary['lift_N']-earlier['lift_N'])/summary['lift_N']
        summary['grid_induced_drag_relative_change']=abs(summary['induced_drag_N']-earlier['induced_drag_N'])/summary['induced_drag_N']
        summary['sections']=[dict(span_fraction=s.span_frac,chord_m=s.chord_frac*wing.root_chord,
                                  twist_deg=s.twist_deg,airfoil=s.airfoil_file.name,offset_xz_m=s.offset)
                             for s in wing.sections]
        all_summaries[name]=summary;results[name]=table
        table.to_csv(args.output/(name+'.csv'),index=False)
        (args.output/(name+'_fourier.json')).write_text(json.dumps(coeff.tolist(),indent=2)+'\n')
    pd.DataFrame(grids).to_csv(args.output/'grid_convergence.csv',index=False)
    (args.output/'summary.json').write_text(json.dumps(all_summaries,indent=2)+'\n')
    labels={'rectangular_9m':'9 m rectangular · DAE11','tapered_17m':'17 m tapered · DAE11 → DAE51'}
    fig,ax=plt.subplots(figsize=(12,5))
    for name,table in results.items():
        wing=wings[name];summary=all_summaries[name]
        ax.plot(np.r_[-wing.span/2,table.y_m,wing.span/2],np.r_[0,table.lift_N_per_m,0],
                label=f"{labels[name]} · total lift {summary['lift_N']:.1f} N"
                      + (' (partly stalled; provisional)' if summary['warnings'] else ''),
                linestyle='--' if summary['warnings'] else '-',linewidth=2)
    ax.set(xlabel='Spanwise position from aircraft centerline (m)',ylabel='Lift per unit span (N/m)',
           title=f'Nonlinear lifting-line lift distribution · {args.speed:g} m/s · {args.alpha:g}° aircraft incidence')
    ax.axhline(0,color='gray',linewidth=.7);ax.axvline(0,color='gray',linewidth=.7)
    ax.legend();ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(args.output/'lift_vs_span.png',dpi=180);fig.savefig(args.output/'lift_vs_span.svg');plt.close(fig)

    fig,axes=plt.subplots(2,1,figsize=(13,6),sharex=True,sharey=True)
    for ax,(name,wing) in zip(axes,wings.items()):
        ys=np.linspace(-wing.span/2,wing.span/2,501)
        chord,_=geometry(wing,ys)
        eta=np.abs(ys)/(wing.span/2)
        dx=np.interp(eta,[s.span_frac for s in wing.sections],[s.offset[0] for s in wing.sections])
        leading=dx-.2*chord;trailing=dx+.8*chord
        ax.fill_between(ys,leading,trailing,color='steelblue',alpha=.15)
        ax.plot(ys,leading,color='steelblue');ax.plot(ys,trailing,color='steelblue')
        ax.plot(ys,dx,'k--',linewidth=1,label='C/5 stacking line, with original offsets')
        for s in wing.sections:
            y=s.span_frac*wing.span/2;c=s.chord_frac*wing.root_chord;x=s.offset[0]
            for sign in ([1] if y==0 else [-1,1]):
                ax.plot([sign*y,sign*y],[x-.2*c,x+.8*c],color='steelblue',linewidth=.8)
                ax.plot(sign*y,x,'ko',markersize=3)
            ax.annotate(f'{s.airfoil_file.stem.upper()}\nc={c:.2f} m\nβ={s.twist_deg:g}°',
                        (y,x+.8*c),xytext=(0,-8),textcoords='offset points',ha='right' if s.span_frac==1 else 'center',va='top',fontsize=7)
        ax.set_title(f"{labels[name]} · S={wing.full_area:.3f} m² · AR={wing.aspect_ratio:.2f}",fontsize=12)
        ax.set_aspect('equal',adjustable='box')
        ax.set_ylabel('Aft distance (m)')
        ax.grid(alpha=.2)
        ax.set_ylim(1.9,-.55)
        ax.set_xlim(-9.5,9.5)
    axes[-1].set_xlabel('Spanwise position from aircraft centerline (m)')
    axes[0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Wing planforms · local sections aligned at C/5, retaining original (x,z) offsets',fontsize=14)
    fig.text(.5,.015,'Nominal chord planform (no twist foreshortening). The 17 m wing retains +0.05 m vertical offsets near its tips; z is not visible in this top view.',
             ha='center',fontsize=8)
    fig.subplots_adjust(left=.08,right=.98,bottom=.14,top=.86,hspace=.5);fig.savefig(args.output/'planforms.png',dpi=180);fig.savefig(args.output/'planforms.svg');plt.close(fig)


if __name__=='__main__':
    main()
