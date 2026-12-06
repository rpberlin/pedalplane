"""Reconstruct QPROP radial thrust loading and check its integrated total."""
import argparse
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from propeller_layout import qprop_evaluate_point


def thrust_profile(report, prop_text):
    settings, best = report['settings'], report['best']
    result = qprop_evaluate_point(prop_text=prop_text, rpm=best['rpm'],
                                 U_axial=settings['velocity_m_s'], retain_stdout=True)
    match = re.search(r'\brho\s*=\s*([\d.Ee+\-]+)', result.stdout)
    if match is None:
        raise ValueError('QPROP output does not report air density.')
    rho = float(match.group(1))
    table = pd.DataFrame(result.radial)
    radius = table.radius.to_numpy()
    wa = table.Wa_m_per_s.to_numpy()
    # QPROP defines Aswirl = atan(Vt_induced/Wa).
    wt = 2*np.pi*best['rpm']/60*radius-wa*np.tan(np.deg2rad(table.Aswirl))
    speed = np.hypot(wa, wt)
    # Same force equation as QPROP tqcalc.f; includes all blades.
    loading = settings['n_blades']*.5*rho*table.chord*speed*(table.Cl*wt-table.Cd*wa)
    profiles = best['profiles']
    start,end = profiles[0]['radius_m'],profiles[-1]['radius_m']
    # QPROP uses equal-width midpoint integration cells between end stations.
    dr = (end-start)/len(table)
    expected_r = start+(np.arange(len(table))+.5)*dr
    np.testing.assert_allclose(radius,expected_r,atol=5.1e-5,rtol=0)
    table['dT_dr_N_per_m'] = loading
    table['annular_thrust_N'] = loading*dr
    table['cumulative_thrust_N'] = table.annular_thrust_N.cumsum()
    reconstructed = float(table.annular_thrust_N.sum())
    relative_error = abs(reconstructed-result.T_N)/result.T_N
    if relative_error > .005:
        raise ValueError(f'Thrust reconstruction differs by {relative_error:.2%}.')
    metadata = dict(airspeed_m_s=settings['velocity_m_s'],rpm=best['rpm'],rho_kg_m3=rho,
                    qprop_thrust_N=result.T_N,reconstructed_thrust_N=reconstructed,
                    relative_reconstruction_error=relative_error,radial_cell_width_m=dr,
                    n_blades=settings['n_blades'],
                    note='Reconstructed from rounded QPROP radial output; all blades included.')
    return table,metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    checks=[]
    for path in args.reports:
        report=json.loads(path.read_text())
        table,meta=thrust_profile(report,(path.parent/'best.prop').read_text())
        label=f"{meta['airspeed_m_s']:g} m/s · {meta['qprop_thrust_N']:.2f} N · {meta['rpm']:.2f} RPM"
        line,=axes[0].plot(table.radius,table.dT_dr_N_per_m,'o-',markersize=3,label=label)
        color=line.get_color()
        axes[0].fill_between(table.radius,table.dT_dr_N_per_m,alpha=.09,color=color)
        start=report['best']['profiles'][0]['radius_m']
        edges=start+np.arange(len(table)+1)*meta['radial_cell_width_m']
        axes[1].plot(edges,np.r_[0,table.cumulative_thrust_N],color=color,label=label)
        table.to_csv(args.output.with_name(args.output.stem+'_'+path.parent.name+'.csv'),index=False)
        checks.append(meta)
    axes[0].set(xlabel='Radius from shaft axis (m)',ylabel='Thrust per unit radius, dT/dr (N/m)',
                title='Radial thrust loading · both blades combined')
    axes[1].set(xlabel='Radius from shaft axis (m)',ylabel='Cumulative thrust from hub (N)',
                title='Accumulated thrust across the blade span')
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8,loc='upper left')
        ax.axhline(0,color='gray',linewidth=.6)
    fig.suptitle('Optimized 3 m propellers · 1 m hub · 250 W shaft power',fontsize=14)
    fig.tight_layout()
    fig.savefig(args.output,dpi=180)
    fig.savefig(args.output.with_suffix('.svg'))
    args.output.with_suffix('.json').write_text(json.dumps(checks,indent=2)+'\n')
    plt.close(fig)
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    main()
