"""Reproduce simple_wing's airfoil analysis across alpha with both solvers.

Run: MPLBACKEND=Agg python3 src/compare_wing_solvers.py
Outputs independent cold-start solves; failed points are retained, never zero-filled.
"""
from pathlib import Path
import json
import time
import tempfile
import shutil
import importlib.metadata
import pandas as pd
import matplotlib.pyplot as plt
import flexfoil
from flexfoil.airfoil import Airfoil
import xfoil_wrapper

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'wing_solver_comparison'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Legacy XFOIL has a short filename buffer; stage identical bytes in /tmp.
    staging = tempfile.TemporaryDirectory(prefix='pp_', dir='/tmp')
    shutil.copyfile(ROOT / 'airfoils' / 'dae11.dat', Path(staging.name) / 'dae11.dat')
    xfoil_wrapper.AIRFOIL_DB = staging.name + '/'
    path = ROOT / 'airfoils' / 'dae11.dat'
    default = flexfoil.load(str(path), n_panels=160)
    # The existing XFOIL wrapper LOADs coordinates without calling PANE.
    # Supply those exact nodes to FlexFoil as the controlled comparison.
    raw = Airfoil('dae11_identical_nodes', default.raw_coords, default.raw_coords)
    rows = []
    for alpha in range(-6, 13):
        x = xfoil_wrapper.run_xfoil('dae11.dat', Re=1e5, AoA=alpha,
                                    Ncrit=9, Mach=0, max_iter=200)
        rows.append(dict(solver='xfoil', alpha_deg=alpha, CL=x['Cl'], CD=x['Cd'],
                         CM=x['Cm'], converged=x['Cl'] is not None,
                         elapsed_s=x['elapsed_s'], error=x.get('error', '')))
        for name, foil in [('flexfoil_same_nodes', raw), ('flexfoil_default_160', default)]:
            start = time.perf_counter()
            r = foil.solve(alpha=alpha, Re=1e5, mach=0, ncrit=9, max_iter=200, store=False)
            rows.append(dict(solver=name, alpha_deg=alpha, CL=r.cl, CD=r.cd, CM=r.cm,
                             converged=r.success and r.converged,
                             elapsed_s=time.perf_counter()-start, error=r.error or '',
                             iterations=r.iterations, residual=r.residual))
        pd.DataFrame(rows).to_csv(OUT / 'coefficients.csv', index=False)
        print(alpha, [(r['solver'], r['converged'], r['CL'], r['CD'], r['CM']) for r in rows[-3:]], flush=True)
    df = pd.DataFrame(rows)
    metadata = dict(airfoil='dae11.dat', Re=100000, Mach=0, Ncrit=9, max_iter=200,
                    alpha_step_deg=1, initialization='independent cold starts',
                    xfoil_version='6.99', flexfoil_version=importlib.metadata.version('flexfoil'),
                    original_nodes=len(raw.panel_coords), default_nodes=len(default.panel_coords))
    (OUT / 'settings.json').write_text(json.dumps(metadata, indent=2)+'\n')
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True)
    baseline = df[df.solver == 'xfoil'].set_index('alpha_deg')
    stats = []
    colors = {'xfoil': 'tab:blue', 'flexfoil_same_nodes': 'tab:orange', 'flexfoil_default_160': 'tab:green'}
    for name, group in df.groupby('solver', sort=False):
        good = group[group.converged].set_index('alpha_deg')
        for i, coefficient in enumerate(['CL', 'CD', 'CM']):
            axes[0,i].plot(group.alpha_deg, group[coefficient].where(group.converged), 'o-', label=name, markersize=3, color=colors[name])
            axes[0,i].set_ylabel(coefficient)
            if name != 'xfoil':
                delta = good[coefficient] - baseline[coefficient].where(baseline.converged)
                axes[1,i].plot(baseline.index, delta.reindex(baseline.index), 'o-', label=name, markersize=3, color=colors[name])
                stats.append(dict(solver=name, coefficient=coefficient, n_compared=int(delta.count()),
                                  mean_abs_delta=delta.abs().mean(), max_abs_delta=delta.abs().max(),
                                  alpha_max_abs_delta=delta.abs().idxmax() if delta.count() else None))
    for i, coefficient in enumerate(['CL', 'CD', 'CM']):
        axes[1,i].set_ylabel('Δ'+coefficient+' (FlexFoil − XFOIL)')
        axes[1,i].set_xlabel('Angle of attack (deg)')
        axes[1,i].axhline(0, color='gray', linewidth=.7)
    for ax in axes.flat:
        ax.grid(alpha=.3)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('DAE11 · Re=100,000 · Mach=0 · Ncrit=9 · independent solves\nOnly converged points plotted; gaps indicate failed solves')
    fig.tight_layout()
    fig.savefig(OUT / 'comparison.png', dpi=180)
    pd.DataFrame(stats).to_csv(OUT / 'discrepancies.csv', index=False)
    print(pd.DataFrame(stats).to_string(index=False))
    print(df.groupby('solver').converged.agg(['sum','count']))


if __name__ == '__main__':
    main()
