"""Linear elastic buckling screen for the wire-compressed stepped wing spine.

Euler–Bernoulli beam elements with consistent geometric stiffness. Compression
and wire prestress scale together; wire axial material stiffness and geometry
are frozen at the saved cruise state. This is not a nonlinear stability proof.
https://ocw.mit.edu/courses/2-002-mechanics-and-materials-ii-spring-2004/9aebe9fc6669d928aa716a5033cc9c9f_lab_1_s04.pdf
https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-beambuckle.htm
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from wing_structure import ROOT,Settings,tube_layout,write_csv


def element_matrices(length,EI,compression):
    L=length
    elastic=EI/L**3*np.array([[12,6*L,-12,6*L],[6*L,4*L*L,-6*L,2*L*L],
        [-12,-6*L,12,-6*L],[6*L,2*L*L,-6*L,4*L*L]])
    geometric=compression/(30*L)*np.array([[36,3*L,-36,3*L],[3*L,4*L*L,-3*L,-L*L],
        [-36,-3*L,36,-3*L],[3*L,-L*L,-3*L,4*L*L]])
    return elastic,geometric


def assemble(nodes,EI,compression):
    count=len(nodes)*2
    K=np.zeros((count,count)); G=K.copy()
    for i,(length,rigidity,force) in enumerate(zip(np.diff(nodes),EI,compression)):
        k,g=element_matrices(length,rigidity,force)
        indices=np.arange(2*i,2*i+4)
        K[np.ix_(indices,indices)]+=k; G[np.ix_(indices,indices)]+=g
    return K,G


def first_buckling_mode(K,G,fixed=(0,1)):
    """K v = lambda G v; use inverse eigenvalues because G can be singular."""
    free=np.setdiff1d(np.arange(len(K)),fixed)
    values,vectors=eigh(G[np.ix_(free,free)],K[np.ix_(free,free)],
                        subset_by_index=[len(free)-1,len(free)-1],driver='gvx')
    mu=float(values[-1])
    if mu<=1e-12: return None,np.zeros(len(K)),None
    factor=1/mu
    mode=np.zeros(len(K)); mode[free]=vectors[:,-1]
    normalization=np.max(abs(mode[::2]))
    mode/=normalization
    if mode[2]<0: mode=-mode
    residual=K[np.ix_(free,free)]@mode[free]-factor*G[np.ix_(free,free)]@mode[free]
    relative=float(np.linalg.norm(residual)/(np.linalg.norm(K[np.ix_(free,free)]@mode[free])+1e-30))
    return factor,mode,relative


def screen(summary,elements_per_m=12):
    if elements_per_m<1: raise ValueError('Require at least one element per metre.')
    settings=Settings(**summary['settings']); tubes=tube_layout(settings)
    wires=summary.get('wires',[summary['wire']] if 'wire' in summary else [])
    if not wires: raise ValueError('Saved structural case has no wire compression.')
    if any(w['settings']['anchor_drop_m']<=0 for w in wires): raise ValueError('Invalid lower anchor.')
    end=tubes[-1].end_m
    boundaries=sorted(set([0.,end]+[t.start_m for t in tubes]+[t.end_m for t in tubes]+
                          [w['settings']['attach_y_m'] for w in wires]))
    nodes=np.unique(np.concatenate([np.linspace(a,b,max(2,int(np.ceil((b-a)*elements_per_m))+1))
                                   for a,b in zip(boundaries[:-1],boundaries[1:])]))
    mid=(nodes[:-1]+nodes[1:])/2
    EI=np.zeros(len(mid)); area=np.zeros(len(mid)); diameter=np.zeros(len(mid))
    for t in sorted(tubes,key=lambda t:t.od_m):
        active=(mid>=t.start_m)&(mid<t.end_m)
        EI[active]=settings.E_Pa*t.I; area[active]=t.area; diameter[active]=t.od_m
    compression=sum(w['spanwise_compression_N']*(mid<w['settings']['attach_y_m']) for w in wires)
    K,G=assemble(nodes,EI,compression)
    material_vertical=np.zeros_like(K); geo_vertical=np.zeros_like(K); geo_foreaft=np.zeros_like(K)
    wire_rows=[]
    for w in wires:
        a=w['settings']['attach_y_m']; h=w['settings']['anchor_drop_m']+w['attachment_deflection_m']
        length=w['loaded_length_each_m']; n_z=h/length
        stiffness_material=w['settings']['E_Pa']*w['area_m2']/w['unstretched_length_each_m']*n_z**2
        stiffness_geo=w['tension_N']/length
        node=int(np.argmin(abs(nodes-a))); dof=2*node
        # A taut cable also restrains fore-aft motion through its pretension.
        # It has no first-order axial-extension term in that direction.
        material_vertical[dof,dof]+=stiffness_material
        geo_vertical[dof,dof]+=stiffness_geo*(1-n_z*n_z)
        geo_foreaft[dof,dof]+=stiffness_geo
        wire_rows.append(dict(attach_y_m=a,compression_N=w['spanwise_compression_N'],
            vertical_material_stiffness_N_m=stiffness_material,
            vertical_geometric_stiffness_N_m=stiffness_geo*(1-n_z*n_z),
            foreaft_geometric_stiffness_N_m=stiffness_geo))
    cases={
        'no_lateral_wire_restraint':(K,G),
        'fore_aft_with_taut_wire_restraint':(K,G-geo_foreaft),
        'vertical_with_wire_restraint':(K+material_vertical,G-geo_vertical)
    }
    results={}; modes={}
    for name,(elastic,geometric) in cases.items():
        factor,mode,residual=first_buckling_mode(elastic,geometric)
        results[name]=dict(critical_load_multiplier=factor,
            current_state_below_linear_buckling=bool(factor is None or factor>1),
            eigen_equation_relative_residual=residual)
        modes[name]=mode[::2]
    local=[]
    # Pin-ended bay checks are only illustrative ideal-support comparisons.
    supports=sorted(set([0.]+[w['settings']['attach_y_m'] for w in wires]))
    for a,b in zip(supports[:-1],supports[1:]):
        active=(mid>=a)&(mid<b)
        minimum_EI=float(np.min(EI[active])); maximum_N=float(np.max(compression[active]))
        critical=np.pi**2*minimum_EI/(b-a)**2
        local.append(dict(start_m=a,end_m=b,assumed_effective_length_factor=1.,
            minimum_EI_Nm2=minimum_EI,maximum_compression_N=maximum_N,
            pin_ended_Euler_load_N=critical,critical_to_demand_ratio=critical/maximum_N if maximum_N else None))
    report=dict(method='Stepped Euler–Bernoulli beam eigenvalue screen with consistent geometric stiffness.',
        elements=len(mid),root_boundary='Fixed displacement and rotation, matching structural solver; free tube end.',
        root_compression_N=float(np.max(compression)),cases=results,wire_tangent_stiffness=wire_rows,
        ideal_pin_supported_bay_checks=local,
        current_state_with_modeled_wire_restraint_stable=bool(all(results[k]['current_state_below_linear_buckling'] for k in results if k!='no_lateral_wire_restraint')),
        limitations=[
            'Linear ideal-geometry buckling only; critical multiplier is not an allowable load or certified safety factor.',
            'Uses saved cruise compression and cable tension. Both scale with the multiplier while cable direction and axial material tangent stiffness stay frozen.',
            'Includes elastic wire axial restraint vertically and tension-induced geometric restraint vertically and fore-aft; zero-wire-restraint case is a conservative comparison.',
            'Current bending, imperfections, axial shortening, joint compliance, tube ovalization/local shell buckling, composite compression failure and skin stiffness are omitted.',
            'Ribs alone are not lateral supports: no stabilizing covering or rib-to-ground structure has been specified.',
            'Ideal pin-ended bay checks do not prove that the real wire restraint is rigid or adequate.',
            'The uncompressed span beyond the last wire is retained, but the rigid 212 mm tip cap is omitted because it adds no buckling stiffness or compression.'
        ])
    report['status']='below_ideal_global_thresholds' if report['current_state_with_modeled_wire_restraint_stable'] else 'fails_global_buckling_screen'
    table=[dict(y_m=float(y),EI_Nm2=float(ei),compression_N=float(n),axial_stress_MPa=float(n/a/1e6))
           for y,ei,n,a in zip(mid,EI,compression,area)]
    mode_table=[dict(y_m=float(y),**{k:float(v[i]) for k,v in modes.items()}) for i,y in enumerate(nodes)]
    return report,table,mode_table


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--structure',type=Path,default=ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/buckling')
    parser.add_argument('--elements-per-m',type=int,default=12)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    summary=json.loads(args.structure.read_text())
    report,table,modes=screen(summary,args.elements_per_m)
    finer,_,_=screen(summary,args.elements_per_m*2)
    report['source_structure']=str(args.structure)
    report['refined_cases']=finer['cases']
    (args.output/'buckling.json').write_text(json.dumps(report,indent=2)+'\n')
    write_csv(args.output/'compression.csv',table); write_csv(args.output/'modes.csv',modes)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    axes[0,0].step([r['y_m'] for r in table],[r['compression_N'] for r in table],where='mid')
    axes[0,0].set_ylabel('Compression (N)')
    axes[0,1].step([r['y_m'] for r in table],[r['EI_Nm2'] for r in table],where='mid')
    axes[0,1].set_ylabel('EI (N m²)')
    for key,label in [('fore_aft_with_taut_wire_restraint','Fore-aft, taut wires'),('vertical_with_wire_restraint','Vertical, taut wires'),('no_lateral_wire_restraint','No lateral wire restraint')]:
        factor=report['cases'][key]['critical_load_multiplier']
        axes[1,0].plot([r['y_m'] for r in modes],[r[key] for r in modes],label=f'{label}: λ={factor:.3f}')
    axes[1,0].set_ylabel('First mode, normalized displacement'); axes[1,0].legend(fontsize=8)
    names=['No wire\nrestraint','Fore-aft\ntaut wires','Vertical\ntaut wires']
    factors=[v['critical_load_multiplier'] for v in report['cases'].values()]
    axes[1,1].bar(names,factors,color=['#888888','#b65846','#527a9a'])
    axes[1,1].axhline(1,color='black',ls='--',label='Current cruise demand'); axes[1,1].legend(fontsize=8)
    axes[1,1].set_ylabel('Critical compression load multiplier')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    for ax in [axes[0,0],axes[0,1],axes[1,0]]: ax.set_xlabel('Distance from centerline (m)')
    fig.suptitle('Wing spine global buckling screen · current 5 m / 7.5 m wire case\nλ < 1 means cruise demand exceeds this idealized linear buckling threshold')
    fig.savefig(args.output/'buckling.png',dpi=180); plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
