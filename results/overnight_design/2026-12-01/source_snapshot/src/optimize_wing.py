"""Optimize a symmetric wing's supported lift at fixed wing drag power."""
import argparse
from dataclasses import asdict
import json
from datetime import datetime,timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from propeller_optimizer import DAE_AIRFOILS
from wing_layout import main_wing,rectangular_wing
from wing_aerodynamics import build_polar_library,solve_wing,geometry
from wing_optimizer import (wing_definition,wing_from_definition,WingOptimizerSettings,
                            WingLiftOptimizer,InfeasibleWing,insert_wing_profiles)


def plot_result(report,table,output):
    best=report['best'];definition=best['wing_definition']
    wing=wing_from_definition(definition)
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    history=report['history'];running=[];maximum=float('nan')
    for row in history:
        if row['valid']:
            maximum=row['lift_N'] if maximum!=maximum else max(maximum,row['lift_N'])
        running.append(maximum)
    axes[0,0].plot(range(1,len(running)+1),running)
    axes[0,0].set(xlabel='Design evaluation',ylabel='Best search lift (N)',title='Fixed-power search')
    axes[0,1].plot(np.r_[-wing.span/2,table.y_m,wing.span/2],np.r_[0,table.lift_N_per_m,0])
    axes[0,1].set(xlabel='Spanwise position (m)',ylabel='Lift per unit span (N/m)',title='Verified best wing loading')
    eta=np.array([v['span_fraction'] for v in definition['sections']])
    sections=definition['sections']
    axes[1,0].plot(eta,[v['chord_m'] for v in sections],'o-')
    axes[1,0].set(xlabel='Half-span fraction',ylabel='Chord (m)',title='Optimized section chords')
    ax2=axes[1,0].twinx()
    ax2.plot(eta,[v['twist_deg'] for v in sections],'s--',color='tab:orange')
    ax2.set_ylabel('Geometric twist (deg)',color='tab:orange')
    ys=np.linspace(-wing.span/2,wing.span/2,501)
    chord,_=geometry(wing,ys)
    dx=np.interp(np.abs(ys)/(wing.span/2),eta,[v['offset_xz_m'][0] for v in sections])
    axes[1,1].fill_between(ys,dx-.2*chord,dx+.8*chord,alpha=.25)
    axes[1,1].plot(ys,dx,'k--',linewidth=.8)
    axes[1,1].invert_yaxis()
    axes[1,1].set_aspect('equal',adjustable='box')
    axes[1,1].set(xlabel='Spanwise position (m)',ylabel='Aft distance (m)',title='Nominal planform · C/5 plus original offsets')
    for ax in axes.flat:ax.grid(alpha=.25)
    fig.suptitle(f"{report['settings']['power_W']:g} W wing drag power · lift {best['lift_N']:.1f} N · cruise {best['speed_m_s']:.2f} m/s · incidence {best['aircraft_incidence_deg']:.2f}°")
    fig.tight_layout();fig.savefig(output/'optimization.png',dpi=180);fig.savefig(output/'optimization.svg');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--power',type=float,default=250.)
    parser.add_argument('--wing-definition',type=Path,help='Resume from an exported wing.json instead of a built-in base.')
    parser.add_argument('--base',choices=['main','rectangular'],default='main')
    parser.add_argument('--span',type=float,help='Override span in metres; offsets retain their metre values.')
    parser.add_argument('--add-profiles',nargs='+',type=float,help='Insert half-span fractions while preserving existing stations.')
    parser.add_argument('--duration-minutes',type=float,help='Wall-clock search duration; verification follows afterward.')
    parser.add_argument('--profiles',type=int,help='Resample the base definition onto this many uniform half-span profiles.')
    parser.add_argument('--chord-bounds',nargs=2,type=float,default=(.5,1.5))
    parser.add_argument('--twist-bounds',nargs=2,type=float,default=(-5.,12.))
    parser.add_argument('--incidence-bounds',nargs=2,type=float,default=(-2.,8.))
    parser.add_argument('--speed-bounds',nargs=2,type=float,default=(5.,15.))
    parser.add_argument('--evaluations',type=int,default=None)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--polar-library',type=Path,default=Path(__file__).resolve().parents[1]/'results/wing_optimizer/polars')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results/wing_optimizer/main_250W')
    args=parser.parse_args()
    base=main_wing() if args.base=='main' else rectangular_wing()
    definition=json.loads(args.wing_definition.read_text()) if args.wing_definition else wing_definition(base)
    if args.span is not None:definition['span_m']=args.span
    if args.profiles is not None and args.add_profiles:
        parser.error('Choose resampling or profile insertion, not both.')
    if args.add_profiles:
        definition=insert_wing_profiles(definition,args.add_profiles)
    if args.profiles is not None:
        if args.profiles<2:parser.error('Need at least two profiles.')
        original=definition['sections'];eta=[v['span_fraction'] for v in original]
        resampled=[]
        for f in np.linspace(0,1,args.profiles):
            profile=dict(span_fraction=float(f),airfoil=original[int(np.argmin(np.abs(np.asarray(eta)-f)))]['airfoil'])
            for field in ['chord_m','twist_deg']:
                profile[field]=float(np.interp(f,eta,[v[field] for v in original]))
            profile['offset_xz_m']=[float(np.interp(f,eta,[v['offset_xz_m'][i] for v in original])) for i in [0,1]]
            resampled.append(profile)
        definition['sections']=resampled
    settings=WingOptimizerSettings(power_W=args.power,speed_bounds_m_s=tuple(args.speed_bounds),
              chord_bounds_m=tuple(args.chord_bounds),twist_bounds_deg=tuple(args.twist_bounds),
              incidence_bounds_deg=tuple(args.incidence_bounds),max_evaluations=args.evaluations if args.evaluations is not None else (1000000 if args.duration_minutes is not None else 100),
              seed=args.seed,search_seconds=None if args.duration_minutes is None else args.duration_minutes*60)
    settings.validate();args.output.mkdir(parents=True,exist_ok=True)
    polars=build_polar_library(args.polar_library,DAE_AIRFOILS,
                               reynolds=(1.5e5,2.5e5,4.5e5,6.5e5,8.5e5,1.05e6,1.7e6))
    optimizer=WingLiftOptimizer(definition,polars,settings)
    started_utc=datetime.now(timezone.utc).isoformat()
    def progress(message):
        print(message,flush=True)
        (args.output/'search_history.json').write_text(json.dumps(optimizer.history,indent=2)+'\n')
        if optimizer.best_search:
            (args.output/'best_search_checkpoint.json').write_text(json.dumps(optimizer.best_search,indent=2)+'\n')
        (args.output/'run_status.json').write_text(json.dumps(dict(phase=optimizer.phase,started_utc=started_utc,
                updated_utc=datetime.now(timezone.utc).isoformat(),duration_minutes=args.duration_minutes,
                evaluated_designs=len(optimizer.history),message=message),indent=2)+'\n')
    try:
        report=optimizer.optimize(progress)
    except InfeasibleWing as exc:
        optimizer.phase='failed'
        progress(str(exc))
        (args.output/'optimization.json').write_text(json.dumps(dict(status='no_verified_design',error=str(exc),
                     settings=asdict(settings),history=optimizer.history,verification_rejections=optimizer.verification_rejections),indent=2)+'\n')
        for name in ['wing.json','spanwise.csv','profiles.csv','optimization.png','optimization.svg','verification.json']:
            (args.output/name).unlink(missing_ok=True)
        print(str(exc));return 1
    report.update(status='completed',settings=asdict(settings),template=definition,
                  polar_provenance=json.loads((args.polar_library/'settings.json').read_text()))
    best=report['best']
    # Independent replay, plus a further resolution increase, at the reported speed.
    wing=wing_from_definition(best['wing_definition'])
    replay,table,_=solve_wing(wing,polars,alpha_deg=best['aircraft_incidence_deg'],speed_m_s=best['speed_m_s'],
                             rho=settings.rho,mu=settings.mu,n_modes=settings.verification_modes)
    refined,_,_=solve_wing(wing,polars,alpha_deg=best['aircraft_incidence_deg'],speed_m_s=best['speed_m_s'],
                           rho=settings.rho,mu=settings.mu,n_modes=96,integration_points=800)
    replay_power=replay['total_drag_N']*best['speed_m_s']
    if (replay['warnings'] or abs(replay_power-settings.power_W)>settings.power_W*settings.power_rtol
            or refined['warnings'] or abs(refined['lift_N']-replay['lift_N'])/replay['lift_N']>.01
            or abs(refined['total_drag_N']*best['speed_m_s']-settings.power_W)>settings.power_W*.01):
        optimizer.phase='failed'
        progress('Independent replay/refined-grid verification failed.')
        report.update(status='verification_failed',error='Independent replay/refined-grid verification failed.')
        (args.output/'optimization.json').write_text(json.dumps(report,indent=2)+'\n')
        for name in ['wing.json','profiles.csv','spanwise.csv','verification.json','optimization.png','optimization.svg']:
            (args.output/name).unlink(missing_ok=True)
        print(report['error']);return 1
    report['active_bounds']=[dict(section=i,variable=field,value=section[field])
        for i,section in enumerate(best['wing_definition']['sections'])
        for field,bounds in [('chord_m',settings.chord_bounds_m),('twist_deg',settings.twist_bounds_deg)]
        if abs(section[field]-bounds[0])<1e-8 or abs(section[field]-bounds[1])<1e-8]
    report['verification']=dict(replayed_drag_power_W=replay_power,
              refined_modes=96,refined_drag_power_W=refined['total_drag_N']*best['speed_m_s'],
              refined_lift_N=refined['lift_N'],lift_relative_change=abs(refined['lift_N']-replay['lift_N'])/replay['lift_N'])
    wing_output=dict(**best['wing_definition'],cruise=dict(speed_m_s=best['speed_m_s'],
                 aircraft_incidence_deg=best['aircraft_incidence_deg'],drag_power_W=best['drag_power_W'],
                 lift_N=best['lift_N'],rho_kg_m3=settings.rho,mu_Pa_s=settings.mu))
    (args.output/'wing.json').write_text(json.dumps(wing_output,indent=2)+'\n')
    (args.output/'optimization.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'verification.json').write_text(json.dumps(report['verification'],indent=2)+'\n')
    table.to_csv(args.output/'spanwise.csv',index=False)
    pd.DataFrame(best['wing_definition']['sections']).to_csv(args.output/'profiles.csv',index=False)
    plot_result(report,table,args.output)
    (args.output/'run_status.json').write_text(json.dumps(dict(phase='completed',started_utc=started_utc,
             finished_utc=datetime.now(timezone.utc).isoformat(),evaluated_designs=report['evaluated_designs'],
             lift_N=best['lift_N'],speed_m_s=best['speed_m_s']),indent=2)+'\n')
    print(f"Verified best: lift {best['lift_N']:.2f} N, cruise {best['speed_m_s']:.3f} m/s "
          f"({best['speed_m_s']*3.6:.2f} km/h), incidence {best['aircraft_incidence_deg']:.2f}°, "
          f"wing drag power {best['drag_power_W']:.3f} W",flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
