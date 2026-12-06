"""Sensitivity screen for 5 mm carbon/foam ribs using existing planar rib loads.

Faces carry bending; core carries shear. This is a strip buckling estimate,
not a laminate, wrinkling, bond, core crushing or joint qualification.
https://www.gurit.com/wp-content/uploads/2025/11/Core-brochure_v21_web.pdf
"""
import csv
import json
from pathlib import Path
import numpy as np
from wing_structure import ROOT,write_csv


def sandwich_strip_buckling(width,length,total_thickness,face_thickness,face_E,core_G):
    if not (width>0 and length>0 and total_thickness>2*face_thickness>0 and face_E>0 and core_G>0):
        raise ValueError('Require positive dimensions/moduli and positive core thickness.')
    core=total_thickness-2*face_thickness
    offset=(total_thickness-face_thickness)/2
    bending=2*face_E*width*(face_thickness**3/12+face_thickness*offset**2)
    euler=np.pi**2*bending/length**2
    # Conservative core-only shear estimate: no credit for face transverse shear
    # or the larger effective shear area from separated-face kinematics.
    shear=core_G*width*core
    corrected=1/(1/euler+1/shear)
    return dict(EI_Nm2=bending,Euler_load_N=euler,core_shear_stiffness_N=shear,
                shear_corrected_buckling_N=corrected)


def read_csv(path):
    return list(csv.DictReader(path.open()))


def main():
    base=ROOT/'results/wing_structure/two_spine_drag_truss_1p5mm'
    out=base/'sandwich_assessment'; out.mkdir(parents=True,exist_ok=True)
    comparison=json.loads((base/'comparison.json').read_text())
    geometry={float(r['y_m']):r for r in read_csv(base/'rib_fit.csv')}
    cases=[]
    for pattern in ['alternating','crossed']:
        for suffix in ['drag','reverse','compression_only']:
            name=pattern+'_'+suffix
            for r in read_csv(base/name/'rib_compression.csv'):
                y=float(r['y_m']); g=geometry[y]
                cases.append(dict(case=name,y_m=y,compression_N=float(r['compression_N']),
                    width_m=float(g['rib_min_depth_m']),length_m=float(g['spar_spacing_m'])))
    total=.005; face=.0005; Ef=52e9; areal=2.14
    capacities=[]
    for G in [1e6,5e6,10e6,20e6,50e6]:
        for c in cases:
            if c['compression_N']<=0: continue
            p=sandwich_strip_buckling(c['width_m'],c['length_m'],total,face,Ef,G)
            capacities.append(dict(**c,core_G_MPa=G/1e6,**p,
                critical_to_demand_ratio=p['shear_corrected_buckling_N']/c['compression_N']))
    write_csv(out/'strip_capacity_sensitivity.csv',capacities)
    rows=[]
    for pattern in ['alternating','crossed']:
        for G in [1,5,10,20,50]:
            valid=[r for r in capacities if r['case'].startswith(pattern) and r['core_G_MPa']==G]
            worst=min(valid,key=lambda r:r['critical_to_demand_ratio'])
            rows.append(dict(pattern=pattern,core_G_MPa=G,worst_ratio=worst['critical_to_demand_ratio'],
                governing_case=worst['case'],governing_y_m=worst['y_m'],
                demand_N=worst['compression_N'],critical_N=worst['shear_corrected_buckling_N']))
    write_csv(out/'summary.csv',rows)
    old_structure=json.loads((ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json').read_text())
    old_areal=old_structure['settings']['sheet_areal_density_kg_m2']
    area=old_structure['rib_mass_kg']/old_areal
    old_mass=old_structure['rib_mass_kg']; new_mass=area*areal
    implied=[]
    # Equal-thickness skins with 1500 kg/m³ cured-carbon density. Core density is
    # an illustrative input, not a way to identify this unknown commercial panel.
    for density in [60.,100.,160.,200.]:
        tf=(areal-density*total)/(2*(1500-density))
        gain=2*(tf**3/12+tf*((total-tf)/2)**2)/(.001**3/12)
        implied.append(dict(assumed_core_density_kg_m3=density,
            implied_face_thickness_each_mm=tf*1000,face_only_bending_stiffness_ratio=gain))
    report=dict(total_thickness_mm=5,areal_density_kg_m2=areal,
        total_rib_blank_area_m2=area,old_rib_mass_kg=old_mass,new_rib_mass_kg=new_mass,
        added_mass_kg=new_mass-old_mass,
        alternating_updated_modeled_mass_kg=comparison['alternating_total_mass_kg']+new_mass-old_mass,
        crossed_updated_modeled_mass_kg=comparison['crossed_total_mass_kg']+new_mass-old_mass,
        nominal_assumptions=dict(face_thickness_each_mm=.5,core_thickness_mm=4.,face_E_GPa=52.,
            carbon_density_kg_m3=1500.,implied_core_density_kg_m3=(areal-2*face*1500)/(total-2*face),
            face_bending_stiffness_ratio_to_1mm_solid=61.),
        core_density_skin_sensitivity=implied,capacity_sensitivity=rows,
        limitations=['Only total thickness and areal mass are supplied; skins, foam and adhesive properties remain unknown.',
            'Existing planar rib compression is reused. The nominal 0.5 mm skins retain the same 1 mm total carbon thickness and assumed axial stiffness as the old rib ties.',
            'Core shear correction is a simplified pin-ended strip estimate; no strength reduction factors or imperfections are applied.',
            'Core crushing/shear strength, face wrinkling/compression, delamination, cut edges, tube fittings and local load introduction are unchecked.',
            'Connect both skins through structural inserts/potting/edge closeouts at load introductions; bonding only to exposed foam is not credited.',
            'Added mass does not feed back into the existing vertical wire-force or 3D torsional solution. No rib holes or cutouts removed from mass.'])
    (out/'assessment.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for pattern in ['alternating','crossed']:
        data=[r for r in rows if r['pattern']==pattern]
        axes[0].semilogx([r['core_G_MPa'] for r in data],[r['worst_ratio'] for r in data],'o-',label=pattern)
    axes[0].axhline(1,color='black',ls='--'); axes[0].set(xlabel='Assumed core shear modulus (MPa)',ylabel='Worst strip critical / demand ratio')
    axes[0].legend(); axes[0].grid(alpha=.2)
    axes[1].bar(['1 mm solid carbon','5 mm sandwich'],[old_mass,new_mass],color=['#617d8a','#c68a49'])
    axes[1].set_ylabel('All 21 solid rib blanks (kg)'); axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('Sandwich-rib sensitivity · 0.5 mm carbon faces / 4 mm core assumed\nFrozen rib loads; global strip buckling only, no local sandwich/joint strength checks')
    fig.savefig(out/'sandwich_sensitivity.png',dpi=180); plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
