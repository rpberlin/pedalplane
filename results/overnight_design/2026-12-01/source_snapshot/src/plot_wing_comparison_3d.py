"""Summarize the 3D wing-frame comparison and its numerical/material sensitivity."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from wing_structure import ROOT,write_csv


def main():
    base=ROOT/'results/wing_structure/three_d_comparison'
    labels={'dual_alternating':'Two spines · alternating','dual_crossed':'Two spines · crossed','single80':'Single 80/76 backbone'}
    reports={case:json.loads((base/case/'solution.json').read_text()) for case in labels}
    rows=[]; refinement={}
    for case,r in reports.items():
        rows.append(dict(case=case,mass_kg=r['modeled_mass_kg'],tip_rise_m=r['tip_up_m'],
            tip_local_dihedral_deg=r['tip_local_dihedral_deg'],tip_twist_deg=r['tip_twist_deg'],
            tip_vertical_stiffness_N_mm=1/r['tangent_tip_vertical_compliance_m_N']/1000,
            tip_foreaft_stiffness_N_mm=1/r['tangent_tip_foreaft_compliance_m_N']/1000,
            tip_torsional_stiffness_Nm_degree=1/r['tangent_tip_torsion_compliance_deg_Nm'],
            frozen_state_buckling_multiplier=r['frozen_state_buckling_multiplier'],
            tube_fit_failures_y_m=r['fit_failures_y_m']))
        fine=json.loads((base/'refined'/case/'solution.json').read_text())
        refinement[case]={key:dict(coarse=r[key],refined=fine[key],relative_change=abs(r[key]-fine[key])/max(abs(fine[key]),1e-12))
            for key in ['tip_up_m','tip_twist_deg','tip_local_dihedral_deg','tangent_tip_vertical_compliance_m_N','frozen_state_buckling_multiplier']}
    write_csv(base/'summary.csv',rows)
    (base/'verification.json').write_text(json.dumps(refinement,indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for case,label in labels.items():
        table=np.genfromtxt(base/case/'spanwise.csv',delimiter=',',names=True)
        axes[0,0].plot(table['y_m'],table['main_up_m'],label=label)
        axes[0,1].plot(table['y_m'],table['main_twist_y_deg'],label=label)
    axes[0,0].set(xlabel='Half-span position (m)',ylabel='Main-spine rise (m)')
    axes[0,1].set(xlabel='Half-span position (m)',ylabel='Main-spine twist, nose-up + (degrees)')
    names=['Dual\nalternating','Dual\ncrossed','Single\n80/76']
    axes[1,0].bar(names,[r['mass_kg'] for r in rows],color=['#537d99','#75a0a9','#bd8656'])
    axes[1,0].set_ylabel('Specified-component mass (kg)')
    x=np.arange(len(rows))
    axes[1,1].bar(x-.18,[r['tip_vertical_stiffness_N_mm'] for r in rows],width=.36,label='Vertical')
    axes[1,1].bar(x+.18,[r['tip_foreaft_stiffness_N_mm'] for r in rows],width=.36,label='Fore-aft')
    axes[1,1].set_xticks(x,names); axes[1,1].set_ylabel('Tangent tip stiffness (N/mm)'); axes[1,1].legend()
    for ax in axes.flat: ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8); axes[0,1].legend(fontsize=8)
    fig.suptitle('3D structural benchmark · same cruise lift/drag, hybrid ribs and external wires\nE=52 GPa, provisional G=3.5 GPa · large twist: not an aeroelastic cruise solution · 80 mm tube fails profile fit')
    fig.savefig(base/'comparison.png',dpi=180); plt.close(fig)
    print(json.dumps(rows,indent=2)); print(json.dumps(refinement,indent=2))


if __name__=='__main__': main()
