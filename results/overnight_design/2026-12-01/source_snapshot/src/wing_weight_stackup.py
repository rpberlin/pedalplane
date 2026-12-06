"""Itemized specified-component wing mass with alternating sandwich/solid ribs."""
import csv
import json
from pathlib import Path
from wing_structure import ROOT,write_csv


def load_csv(path):
    with path.open() as stream: return list(csv.DictReader(stream))


def main():
    base=ROOT/'results/wing_structure'
    out=base/'hybrid_rib_weight_stackup'; out.mkdir(parents=True,exist_ok=True)
    source=base/'50mm_dual_wire_5m_7p5m'
    structure=json.loads((source/'structure.json').read_text())
    truss=json.loads((base/'two_spine_drag_truss_1p5mm/comparison.json').read_text())
    ribs=load_csv(source/'ribs.csv')
    solid_areal=structure['settings']['sheet_areal_density_kg_m2']
    sandwich_areal=2.14
    schedules={}; rib_totals={}
    for phase in ['sandwich_odd','sandwich_even']:
        rows=[]
        for r in ribs:
            a=float(r['solid_area_m2']); half_y=float(r['y_m'])
            use_sandwich=int(round(half_y))%2==(1 if phase=='sandwich_odd' else 0)
            density=sandwich_areal if use_sandwich else solid_areal
            material='5 mm carbon/foam sandwich' if use_sandwich else '1 mm solid carbon sheet'
            for y in ([0.] if half_y==0 else [-half_y,half_y]):
                rows.append(dict(y_m=y,material=material,thickness_mm=5 if use_sandwich else 1,
                    gross_area_m2=a,areal_density_kg_m2=density,mass_kg=a*density))
        rows.sort(key=lambda r:r['y_m'])
        schedules[phase]=rows
        rib_totals[phase]={name:dict(count=sum(r['material']==name for r in rows),
            area_m2=sum(r['gross_area_m2'] for r in rows if r['material']==name),
            mass_kg=sum(r['mass_kg'] for r in rows if r['material']==name))
            for name in ['5 mm carbon/foam sandwich','1 mm solid carbon sheet']}
        write_csv(out/(phase+'_rib_schedule.csv'),rows)
    components=[]
    for t in load_csv(source/'tubes.csv'):
        label={'center_half':'Main spine: center tube','intermediate':'Main spine: intermediate tubes','outer':'Main spine: outer tubes'}[t['name']]
        components.append(dict(component=label,quantity=int(t['count']),
            specification=f"{float(t['od_mm']):g}/{float(t['id_mm']):g} mm, {float(t['physical_length_each_m']):g} m each",
            alternating_mass_kg=float(t['mass_total_kg']),crossed_mass_kg=float(t['mass_total_kg'])))
    rear=truss['rear_spine_mass_total_kg']
    components.append(dict(component='Rear spine: bonded tube lengths',quantity=2,
        specification=f"20/19 mm, {truss['rear_spine_length_each_m']:.4f} m per side",
        alternating_mass_kg=rear,crossed_mass_kg=rear))
    for material,values in rib_totals['sandwich_odd'].items():
        components.append(dict(component='Ribs: '+material,quantity=values['count'],
            specification='Odd metre stations' if material.startswith('5') else 'Center and even metre stations',
            alternating_mass_kg=values['mass_kg'],crossed_mass_kg=values['mass_kg']))
    for w in structure['wires']:
        components.append(dict(component=f"Lift bracing: {w['settings']['attach_y_m']:g} m attachment",quantity=2,
            specification=f"{w['settings']['diameter_m']*1000:g} mm solid steel, {w['unstretched_length_each_m']:.4f} m each",
            alternating_mass_kg=w['mass_total_kg'],crossed_mass_kg=w['mass_total_kg']))
    alt=next(r for r in truss['cases'] if r['case']=='alternating_drag')['diagonal_mass_total_kg']
    cross=next(r for r in truss['cases'] if r['case']=='crossed_drag')['diagonal_mass_total_kg']
    components.append(dict(component='Internal diagonal bracing',quantity='18 / 36',specification='1.5 mm solid steel; alternating / crossed',
        alternating_mass_kg=alt,crossed_mass_kg=cross))
    total_alt=sum(r['alternating_mass_kg'] for r in components)
    total_cross=sum(r['crossed_mass_kg'] for r in components)
    write_csv(out/'components.csv',components)
    unknown=[dict(component=name,quantity=count,mass_kg=None,status='Not included: mass not specified') for name,count in [
        ('Printed tube shoulders, sleeves and rib outlines',None),
        ('Rear tube joint sleeves and couplers',None),
        ('Adhesive, potting and sandwich edge closeouts',None),
        ('Wire end terminations','44 alternating / 80 crossed'),
        ('Tension adjusters, wire attachment fittings and fasteners',None),
        ('Center frame, wing mounts and lower wire-anchor structure',None),
        ('Covering film/fabric, tapes and attachment adhesive',None),
        ('Tip caps/winglets and control surfaces/linkages',None)]]
    write_csv(out/'unweighed_components.csv',unknown)
    summary=dict(selected_pattern='Sandwich at odd |y|=1,3,5,7,9 m; 1 mm sheet at center and even stations.',
        rib_schedules=rib_totals,component_stackup=components,
        specified_component_subtotal_kg=dict(alternating=total_alt,crossed=total_cross),
        rib_mass_kg=sum(r['mass_kg'] for r in schedules['sandwich_odd']),
        rib_mass_change_from_all_solid_kg=sum(r['mass_kg'] for r in schedules['sandwich_odd'])-structure['rib_mass_kg'],
        opposite_phase_rib_mass_kg=sum(r['mass_kg'] for r in schedules['sandwich_even']),
        unweighed_components=unknown,
        assumptions=['Same 20 m washout wing, existing 50/38/15 mm main tubes, 20/19 mm rear spine, external wires at 5 and 7.5 m, and 1.5 mm internal diagonals.',
            'Ribs every metre from -10 to +10 m, center counted once. Full outlines, no tube holes or cutouts removed.',
            '1 mm sheet uses measured areal mass 1.483333 kg/m²; sandwich uses supplied 2.14 kg/m²; tubes use 1500 kg/m³; solid steel 7850 kg/m³.',
            'Main-tube overlap material included. Rear joints ideal; coupler/adhesive mass unknown. No covering or unweighed hardware allowance invented.',
            'Odd-station sandwich selected to reinforce the governing +/-1 m ribs. This is a mass update, not a new structural approval or 3D load redistribution.'])
    (out/'weight_stackup.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['specified_component_subtotal_kg','rib_mass_kg','rib_mass_change_from_all_solid_kg','opposite_phase_rib_mass_kg','rib_schedules']},indent=2))


if __name__=='__main__': main()
