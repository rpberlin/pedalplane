"""Overlay saved propeller sections at actual chord and geometric pitch.

All sections share a quarter-chord pivot; coordinates are shown in centimetres.
Positive pitch is drawn counterclockwise from the horizontal rotor-plane axis.
This comparison view does not imply a specified physical blade stacking axis.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

AIRFOILS = Path(__file__).resolve().parents[1] / 'airfoils'


def plot_sections(reports, output):
    fig, axes = plt.subplots(1, len(reports), figsize=(7*len(reports), 6.3), squeeze=False,
                             sharex=True, sharey=True)
    palette = plt.get_cmap('tab10')
    for ax, report in zip(axes[0], reports):
        settings = report['settings']
        for i, section in enumerate(report['best']['profiles']):
            points = np.loadtxt(AIRFOILS / section['airfoil'], skiprows=1)
            # Normalize minor coordinate-file chord tolerances before scaling.
            xmin, xmax = points[:,0].min(), points[:,0].max()
            points[:,0] -= xmin
            points /= xmax-xmin
            points[:,0] -= .25
            chord_cm = 100*section['chord_m']
            beta = np.deg2rad(section['twist_deg'])
            rotation = np.array([[np.cos(beta),-np.sin(beta)],
                                 [np.sin(beta),np.cos(beta)]])
            placed = (points*chord_cm) @ rotation.T
            chordline = np.array([[-.25,0],[.75,0]])*chord_cm @ rotation.T
            color = palette(i)
            label = (f"r={section['radius_m']:.3f} m · {Path(section['airfoil']).stem.upper()}"
                     f" · c={chord_cm:.2f} cm · β={section['twist_deg']:.2f}°")
            ax.fill(placed[:,0], placed[:,1], color=color, alpha=.07)
            ax.plot(placed[:,0], placed[:,1], color=color, linewidth=1.6, label=label)
            ax.plot(chordline[:,0],chordline[:,1], '--', color=color, alpha=.5, linewidth=.8)
        ax.plot(0,0,'k+',markersize=9,zorder=5)
        ax.axhline(0,color='gray',linewidth=.7,alpha=.6)
        ax.axvline(0,color='gray',linewidth=.7,alpha=.4)
        ax.set_aspect('equal',adjustable='box')
        ax.set_title(f"{'Static' if settings['velocity_m_s']==0 else str(settings['velocity_m_s'])+' m/s'}"
                     f" · {settings['n_profiles']} profiles\n"
                     f"{report['best']['thrust_N']:.2f} N @ {report['best']['rpm']:.2f} RPM",fontsize=12)
        ax.set_xlabel('Distance in rotor plane (cm)')
        ax.grid(alpha=.2)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),fontsize=8,frameon=False)
        ax.margins(.12)
    axes[0,0].set_ylabel('Axial distance (cm)')
    fig.suptitle('Optimized airfoil sections · actual chords and twist angles',fontsize=15,y=.98)
    fig.text(.5,.015,'Quarter-chord points aligned at +  ·  dashed lines show chord directions  ·  identical scale in both panels',
             ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=.07,right=.98,top=.86,bottom=.30,wspace=.16)
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=200)
    fig.savefig(output.with_suffix('.svg'))
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    plot_sections([json.loads(path.read_text()) for path in args.reports],args.output)
