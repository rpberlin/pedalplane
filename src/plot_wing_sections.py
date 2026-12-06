"""Overlay wing airfoil shapes with actual chord, twist, and C/5 offsets."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from wing_layout import read_airfoil_xy_pts,offset_scale_and_rotate


def plot_wing_sections(definition,output):
    fig,axes=plt.subplots(1,2,figsize=(15,7),sharex=True,sharey=True)
    handles=[];labels=[]
    for i,section in enumerate(definition['sections']):
        _,_,upper,lower=read_airfoil_xy_pts(section['airfoil'])
        color=plt.get_cmap('tab10')(i)
        c=section['chord_m'];angle=section['twist_deg']
        actual=np.asarray(section['offset_xz_m'])
        label=(f"{100*section['span_fraction']:g}% span · {Path(section['airfoil']).stem.upper()} · "
               f"c={c*100:.2f} cm · twist={angle:.2f}° · offset=({actual[0]*100:g}, {actual[1]*100:g}) cm")
        for ax,use_offsets in zip(axes,[False,True]):
            offset=actual if use_offsets else np.zeros(2)
            up,lo=offset_scale_and_rotate(offset,upper.copy(),lower.copy(),c,angle)
            points=np.vstack([up,lo[::-1]])*100
            line,=ax.plot(points[:,0],points[:,1],color=color,lw=1.5)
            ax.fill(points[:,0],points[:,1],color=color,alpha=.025)
            beta=np.deg2rad(-angle)
            rotation=np.array([[np.cos(beta),-np.sin(beta)],[np.sin(beta),np.cos(beta)]])
            chord=(np.array([[-.2,0],[.8,0]])*c)@rotation.T+offset
            ax.plot(chord[:,0]*100,chord[:,1]*100,'--',color=color,lw=.7,alpha=.5)
            if use_offsets and np.any(actual):
                ax.annotate('',xy=actual*100,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=color,lw=1,alpha=.7))
                ax.plot(*(actual*100),'o',color=color,ms=5)
        handles.append(line);labels.append(label)
    axes[0].set_title('Chord and twist comparison\nC/5 points superimposed; offsets removed for reference',fontsize=12)
    axes[1].set_title('Actual section placement\nOriginal longitudinal and vertical offsets included',fontsize=12)
    for ax in axes:
        ax.plot(0,0,'k+',ms=10,zorder=10)
        ax.axhline(0,color='gray',lw=.7,alpha=.4)
        ax.axvline(0,color='gray',lw=.7,alpha=.4)
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('Aft distance x (cm)')
        ax.grid(alpha=.2)
        ax.margins(.12)
    axes[0].set_ylabel('Upward distance z (cm)')
    fig.suptitle(f"{definition['span_m']:g} m optimized wing · seven airfoil sections",fontsize=16,y=.96)
    fig.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.5,.07),fontsize=8,frameon=False)
    fig.text(.5,.025,'Wing reference frame: positive twist raises the leading edge. Dashed lines are chords; + marks the unshifted C/5 point. Cruise aircraft incidence is not applied.',
             ha='center',fontsize=8,color='#555555')
    fig.subplots_adjust(left=.06,right=.98,top=.85,bottom=.30,wspace=.10)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180);fig.savefig(output.with_suffix('.svg'));plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wing',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    plot_wing_sections(json.loads(args.wing.read_text()),args.output)
