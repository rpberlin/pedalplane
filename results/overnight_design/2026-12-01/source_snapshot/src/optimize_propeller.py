"""Optimize chord, twist, and DAE airfoil choices for thrust at fixed shaft power."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from propeller_optimizer import (OptimizerSettings, ThrustOptimizer, prepare_library,
                                load_library, InfeasibleDesign)


def plot_optimization(report, output):
    import pandas as pd
    import matplotlib.pyplot as plt
    best = report['best']
    settings = report['settings']
    fig,axes = plt.subplots(1,3,figsize=(13,4))
    running_best = []
    current = float('nan')
    for row in report['history']:
        if row['valid']:
            current = row['thrust_N'] if current != current else max(current,row['thrust_N'])
        running_best.append(current)
    axes[0].plot(range(1,len(running_best)+1),running_best)
    axes[0].set(xlabel='Design evaluation',ylabel='Best thrust (N)')
    for label,design in [('Initial',report['initial']),('Best',best)]:
        table=pd.DataFrame(design['profiles'])
        axes[1].plot(table.radius_m,table.chord_m,'o-',label=label)
        axes[2].plot(table.radius_m,table.twist_deg,'o-',label=label)
    axes[1].set(xlabel='Radius (m)',ylabel='Chord (m)')
    axes[2].set(xlabel='Radius (m)',ylabel='Twist (deg)')
    for ax in axes:
        ax.grid(alpha=.3)
    axes[1].legend();axes[2].legend()
    fig.suptitle(f"{settings['diameter_m']:g} m propeller · {settings['power_W']:g} W shaft · {settings['velocity_m_s']:g} m/s · best {best['thrust_N']:.2f} N @ {best['rpm']:.1f} RPM")
    fig.tight_layout()
    fig.savefig(output/'optimization.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diameter', type=float, required=True, help='Propeller diameter [m].')
    parser.add_argument('--hub-diameter', type=float, required=True, help='Hub diameter [m].')
    parser.add_argument('--power', type=float, required=True, help='Mechanical input shaft power [W].')
    parser.add_argument('--speed', type=float, required=True, help='Oncoming axial airspeed [m/s], >=0.')
    parser.add_argument('--profiles', type=int, default=5)
    parser.add_argument('--blades', type=int, default=2)
    parser.add_argument('--chord-bounds', nargs=2, type=float, default=(.04,.30), metavar=('MIN','MAX'))
    parser.add_argument('--twist-bounds', nargs=2, type=float, default=(0.,80.), metavar=('MIN','MAX'))
    parser.add_argument('--rpm-bounds', nargs=2, type=float, default=(30.,3000.), metavar=('MIN','MAX'))
    parser.add_argument('--evaluations', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--max-mach', type=float, default=.3)
    parser.add_argument('--library', type=Path, required=True, help='Approved fit library; built with FlexFoil if absent.')
    parser.add_argument('--library-re', nargs='+', type=float, default=(5e4,1e5,2e5,4e5,8e5,1.6e6))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    settings = OptimizerSettings(args.diameter,args.hub_diameter,args.power,args.speed,
                                 args.profiles,args.blades,tuple(args.chord_bounds),
                                 tuple(args.twist_bounds),tuple(args.rpm_bounds),
                                 args.evaluations,args.seed,max_mach=args.max_mach)
    settings.validate()
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        library = load_library(args.library) if args.library.exists() else prepare_library(args.library,reynolds=args.library_re)
        optimizer = ThrustOptimizer(settings,library)
    except ValueError as exc:
        for name in ['best.prop','profiles.csv','radial.csv','optimization.png']:
            (args.output/name).unlink(missing_ok=True)
        report = dict(status='library_rejected',error=str(exc),settings=asdict(settings))
        (args.output/'optimization.json').write_text(json.dumps(report,indent=2)+'\n')
        print(str(exc))
        return 1
    try:
        report = optimizer.optimize()
    except InfeasibleDesign as exc:
        report = dict(status='no_feasible_design',error=str(exc),settings=asdict(settings),
                      history=optimizer.history)
        (args.output/'optimization.json').write_text(json.dumps(report,indent=2)+'\n')
        for name in ['best.prop','profiles.csv','radial.csv','optimization.png']:
            (args.output/name).unlink(missing_ok=True)
        print(str(exc))
        return 1
    report.update(status='completed',settings=asdict(settings),library=str(args.library.resolve()),
                  station_note='Uniform radial spacing, hub to 99.9% of physical tip (QPROP cannot use exact tip).')
    best = report['best']
    (args.output/'best.prop').write_text(best['prop_text'])
    (args.output/'optimization.json').write_text(json.dumps(report,indent=2)+'\n')
    import pandas as pd
    pd.DataFrame(best['profiles']).to_csv(args.output/'profiles.csv',index=False)
    pd.DataFrame(best['radial']).to_csv(args.output/'radial.csv',index=False)
    plot_optimization(report,args.output)
    print(f"Best: {best['thrust_N']:.4f} N at {best['rpm']:.2f} RPM, "
          f"{best['shaft_power_W']:.4f} W (target {args.power:g} W)")
    print(f"Termination: {report['termination']}; {report['evaluated_designs']} designs evaluated")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
