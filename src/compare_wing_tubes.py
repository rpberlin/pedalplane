"""Re-solve wire compatibility and buckling for a small catalog tube comparison."""
import json
from wing_structure import ROOT,Settings,WireSettings,analyze,write_csv
from wing_buckling import screen


def main():
    base=ROOT/'results/wing_design/20m_3deg_washout'
    wing=json.loads((base/'wing.json').read_text())
    out=ROOT/'results/wing_structure/tube_size_comparison'
    out.mkdir(parents=True,exist_ok=True)
    wires=[WireSettings(),WireSettings(attach_y_m=7.5,diameter_m=.0015)]
    cases=[('baseline',50,46.5,38,34.5),('intermediate_up',50,46.5,40,36),
           ('center_up',60,56,38,34.5),('both_up',60,56,40,36),
           ('center_up_intermediate_50',60,56,50,46.5)]
    rows=[]
    for label,od,id_,iod,iid in cases:
        settings=Settings(central_od_m=od/1000,central_id_m=id_/1000,
                          intermediate_od_m=iod/1000,intermediate_id_m=iid/1000)
        summary,ribs,tubes,_,_=analyze(wing,base/'spanwise.csv',settings,'resultant-rear-wall',wires)
        buckling,_,_=screen(summary,12)
        refined,_,_=screen(summary,24)
        case=out/label; case.mkdir(exist_ok=True)
        (case/'structure.json').write_text(json.dumps(summary,indent=2)+'\n')
        buckling['refined_cases']=refined['cases']
        (case/'buckling.json').write_text(json.dumps(buckling,indent=2)+'\n')
        write_csv(case/'ribs.csv',ribs); write_csv(case/'tubes.csv',tubes)
        row=dict(case=label,central_od_mm=od,central_id_mm=id_,intermediate_od_mm=iod,intermediate_id_mm=iid,
            total_mass_kg=summary['total_mass_kg'],mass_change_kg=summary['total_mass_kg']-rows[0]['total_mass_kg'] if rows else 0.,
            foreaft_multiplier=buckling['cases']['fore_aft_with_taut_wire_restraint']['critical_load_multiplier'],
            vertical_multiplier=buckling['cases']['vertical_with_wire_restraint']['critical_load_multiplier'],
            root_compression_N=buckling['root_compression_N'],
            tip_deflection_m=summary['tip_deflection_rigid_extension_m'],
            fit_failures_y_m=summary['aligned_tube_fit_failures_y_m'],
            max_refinement_difference=max(abs(buckling['cases'][k]['critical_load_multiplier']-refined['cases'][k]['critical_load_multiplier']) for k in buckling['cases']))
        rows.append(row)
        print(json.dumps(row),flush=True)
    write_csv(out/'comparison.csv',rows)
    (out/'comparison.json').write_text(json.dumps(dict(cases=rows,
        note='Same cruise aerodynamic loads, wire sizes/anchor, 4OD overlaps and rear-wall spine rule; each case re-solves wire forces. Tube fit checked at 1 m rib stations; no sleeve allowances, aeroelastic iteration or material strength checks.'),indent=2)+'\n')


if __name__=='__main__': main()
