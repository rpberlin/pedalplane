"""One-local-OD forward camber shift; 250 W wing+guy drag cruise and wire modes."""
import copy
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wing_structure import ROOT,Settings,tube_layout,section_polygon,write_csv
from wing_optimizer import wing_from_definition,solve_drag_power_speed
from wing_aerodynamics import TabulatedPolars,solve_wing
from propeller_optimizer import DAE_AIRFOILS
from parallel_wing_geometry import rotation,locate_rear_spine
from overnight_design import atomic,wing_case
from guy_wire_aerodynamics import crossflow_drag,wire_frequencies,SOURCES


def shift_forward(wing,settings):
    result=copy.deepcopy(wing);tubes=tube_layout(settings);rows=[]
    for section in result['sections']:
        y=section['span_fraction']*10;p,c,beta,_=section_polygon(wing,y);n=len(p)//2;x=p[:n,0]
        cam=(p[:n,1]+p[n:,1][::-1])/2
        old_center=np.array([.2,0.])-np.array(section['offset_xz_m'])@rotation(beta)/c
        active=[t for t in tubes if t.start_m-1e-9<=y<=t.end_m+1e-9]
        od=max([t.od_m for t in active],default=settings.outer_od_m)
        arc=np.r_[0,np.cumsum(c*np.hypot(np.diff(x),np.diff(cam)))];old_s=float(np.interp(old_center[0],x,arc))
        if old_s<=od:raise ValueError('Insufficient camber length ahead of the old spine.')
        new_x=float(np.interp(old_s-od,arc,x));new_center=np.array([new_x,np.interp(new_x,x,cam)])
        section['offset_xz_m']=((np.array([.2,0.])-new_center)*c@rotation(beta).T).tolist()
        rows.append(dict(y_m=y,local_tube_od_mm=od*1000,camber_arc_shift_mm=od*1000,
            old_front_x_over_c=float(old_center[0]),new_front_x_over_c=new_x,
            chordwise_shift_mm=float((old_center[0]-new_x)*c*1000)))
    result['spine_geometry']=locate_rear_spine(result,samples=501,profile_samples=401)
    result['spine_geometry']['forward_shift_note']='One local OD along camber at the seven design sections; exported section offsets interpolate smoothly through diameter transitions. Original chord, twist and airfoil names retained.'
    return result,rows


def guy_data(wing,design,states=None):
    rear=np.array(wing['spine_geometry']['rear_center_xz_m'])@rotation(wing['cruise']['aircraft_incidence_deg']).T
    result=[]
    for guy in design['guys']:
        old=next((s for s in states or [] if s['kind']==guy['spine']+'_guy' and abs(s['station_m']-guy['station_m'])<1e-8),None)
        vector=np.array([0.,guy['station_m'],1.5])
        if guy['spine']=='rear':vector+=np.array([rear[0],0.,rear[1]])
        result.append(dict(**guy,length_m=old['loaded_length_m'] if old else float(np.linalg.norm(vector)),
            direction=old['loaded_direction_xyz'] if old else (vector/np.linalg.norm(vector)).tolist()))
    return result


def guy_drag(wing,design,speed,states=None,cd=1.2):
    rows=[]
    for guy in guy_data(wing,design,states):
        values=crossflow_drag(speed,guy['diameter_mm']/1000,guy['length_m'],guy['direction'],cd=cd)
        rows.append(dict(**guy,**values))
    return 2*sum(r['drag_each_N'] for r in rows),rows


def power_cruise(wing,design,polars,states=None,cd=1.2):
    airfoil=wing_from_definition(wing);incidence=wing['cruise']['aircraft_incidence_deg']
    def evaluate(speed):
        summary,_,_=solve_wing(airfoil,polars,alpha_deg=incidence,speed_m_s=speed,n_modes=64,integration_points=400)
        if summary['warnings']:raise ValueError('Aerodynamic verification warning: '+str(summary['warnings']))
        drag,_=guy_drag(wing,design,speed,states,cd)
        result=dict(summary);result['profile_drag_N']+=drag
        return result
    solution=solve_drag_power_speed(evaluate,250.,(8.,13.),power_rtol=.0005,scan_points=7)
    speed=solution['speed_m_s']
    aero,table,_=solve_wing(airfoil,polars,alpha_deg=incidence,speed_m_s=speed,n_modes=64,integration_points=400)
    drag,forces=guy_drag(wing,design,speed,states,cd)
    return aero,table,drag,forces


def pitching_moment(wing,table):
    moments=[];inc=wing['cruise']['aircraft_incidence_deg'];fractions=[s['span_fraction'] for s in wing['sections']]
    for row in table.itertuples():
        offset=np.array([np.interp(abs(row.y_m)/10,fractions,[s['offset_xz_m'][k] for s in wing['sections']]) for k in [0,1]])
        quarter=(offset+np.array([.05*row.chord_m,0.])@rotation(row.twist_deg).T)@rotation(inc).T
        moments.append(row.section_moment_Nm_per_m+quarter[1]*(row.profile_drag_N_per_m+row.induced_drag_N_per_m)-quarter[0]*row.lift_N_per_m)
    return float(np.trapz(moments,table.y_m))


def main():
    source=ROOT/'results/wing_design/20m_parallel_spines_monotone';out=ROOT/'results/wing_structure/forward_shift_wire_drag';out.mkdir(parents=True,exist_ok=True)
    original=json.loads((source/'wing.json').read_text());structure=json.loads((source/'structure_input.json').read_text())
    design=json.loads((source/'structure_refined.json').read_text())['design'];settings=Settings(**structure['settings'])
    shifted,changes=shift_forward(original,settings);write_csv(out/'forward_shift.csv',changes)
    atomic(out/'shifted_geometry.json',shifted)
    polars=TabulatedPolars({name:pd.read_csv(ROOT/'results/wing_optimizer/polars'/(name+'.csv')) for name in DAE_AIRFOILS})
    common=[]
    for label,definition in [('original',original),('forward_shifted',shifted)]:
        result,span=wing_case(definition,structure,design,6,4)
        folder=out/('common_load_'+label);folder.mkdir(exist_ok=True);atomic(folder/'structure.json',result);write_csv(folder/'spanwise.csv',span)
        compliance=result['tangent_section_tip_torsion_compliance_deg_Nm']
        common.append(dict(case=label,section_tip_torque_stiffness_Nm_per_deg=1/compliance,
            main_tip_torque_stiffness_Nm_per_deg=1/result['tangent_tip_torsion_compliance_deg_Nm'],
            vertical_tip_stiffness_N_per_mm=1/result['tangent_tip_vertical_compliance_m_N']/1000,
            aerodynamic_pitching_moment_about_front_Nm=pitching_moment(definition,pd.read_csv(source/'spanwise.csv')),
            metrics=result['metrics']))
        atomic(out/'same_load_stiffness.json',common)
    cases=[]
    for label,geometry in [('original',original),('forward_shifted',shifted)]:
        folder=out/label;folder.mkdir(exist_ok=True);states=None
        for iteration in range(3):
            aero,table,drag,forces=power_cruise(geometry,design,polars,states)
            wing=copy.deepcopy(geometry);speed=aero['speed_m_s']
            wing['cruise'].update(speed_m_s=speed,lift_N=aero['lift_N'],drag_power_W=aero['total_drag_N']*speed,
                wing_drag_power_W=aero['total_drag_N']*speed,wire_drag_power_W=drag*speed,total_drag_power_W=(aero['total_drag_N']+drag)*speed,power_budget_W=250.)
            table.to_csv(folder/'spanwise.csv',index=False);source_input=copy.deepcopy(structure);source_input['source_loads']=str((folder/'spanwise.csv').resolve())
            result,span=wing_case(wing,source_input,design,3,3,wire_aero_forces=forces);states=result['wire_states']
            updated_drag,_=guy_drag(wing,design,speed,states)
            if abs((aero['total_drag_N']+updated_drag)*speed-250)<.025:break
        # Close power again on the loaded wire geometry, then independently refine.
        aero,table,drag,forces=power_cruise(geometry,design,polars,states);speed=aero['speed_m_s']
        wing['cruise'].update(speed_m_s=speed,lift_N=aero['lift_N'],drag_power_W=aero['total_drag_N']*speed,
            wing_drag_power_W=aero['total_drag_N']*speed,wire_drag_power_W=drag*speed,total_drag_power_W=(aero['total_drag_N']+drag)*speed)
        table.to_csv(folder/'spanwise.csv',index=False)
        result,span=wing_case(wing,source_input,design,6,4,wire_aero_forces=forces);states=result['wire_states']
        final_drag,final_forces=guy_drag(wing,design,speed,states)
        refined,_,_=solve_wing(wing_from_definition(wing),polars,alpha_deg=wing['cruise']['aircraft_incidence_deg'],speed_m_s=speed,n_modes=96,integration_points=800)
        checked_power=(refined['total_drag_N']+final_drag)*speed
        if refined['warnings'] or abs(checked_power-250)>.5:raise ValueError('Independent total-power/aerodynamic refinement failed.')
        modes=[]
        for wire in final_forces:
            state=next(s for s in states if s['kind']==wire['spine']+'_guy' and abs(s['station_m']-wire['station_m'])<1e-8)
            frequencies=wire_frequencies(state['tension_N'],state['loaded_length_m'],wire['diameter_mm']/1000,
                state['unstretched_length_m'],wire['normal_speed_m_s'])
            modes.append(dict(spine=wire['spine'],station_m=wire['station_m'],diameter_mm=wire['diameter_mm'],
                loaded_length_m=state['loaded_length_m'],tension_N=state['tension_N'],stress_MPa=state['stress_MPa'],
                Re_crossflow=wire['Re_crossflow'],drag_each_N=wire['drag_each_N'],**frequencies))
        sensitivity=[]
        for cd in [1.,1.3]:
            aa,_,dd,_=power_cruise(geometry,design,polars,states,cd)
            sensitivity.append(dict(Cd=cd,speed_m_s=aa['speed_m_s'],lift_N=aa['lift_N'],wire_drag_N=dd,wire_drag_power_W=dd*aa['speed_m_s']))
        verification=dict(aero_refined=refined,independent_total_power_W=checked_power,wire_drag_N=final_drag,
            wire_drag_power_W=final_drag*speed,wing_drag_power_W=aero['total_drag_N']*speed,wire_coefficients=dict(Cd=1.2,St=.20),
            wire_coefficient_sensitivity=sensitivity,wire_modes=modes,
            section_tip_torque_stiffness_Nm_per_deg=1/result['tangent_section_tip_torsion_compliance_deg_Nm'],
            metrics=result['metrics'],aerodynamic_pitching_moment_about_front_Nm=pitching_moment(wing,table))
        atomic(folder/'wing.json',wing);atomic(folder/'structure_input.json',source_input);atomic(folder/'structure_refined.json',result)
        write_csv(folder/'structural_spanwise.csv',span);write_csv(folder/'wire_modes.csv',modes);atomic(folder/'verification.json',verification)
        cases.append(dict(case=label,cruise=wing['cruise'],**verification));atomic(out/'comparison.json',cases)
        print(label,json.dumps(dict(cruise=wing['cruise'],metrics=result['metrics'],modes=modes)),flush=True)
    atomic(out/'sources_and_assumptions.json',dict(sources=SOURCES,assumptions=[
        'Isolated solid circular steel guys: Cd=1.2, sensitivity 1.0..1.3; St=0.20 with 0.18..0.22 band.',
        'Crossflow independence model uses speed normal to the loaded guy and projects force into the flight direction.',
        'All eight external guys contribute drag. Internal diagonals are enclosed by the covering and omitted from exposed drag.',
        'Half the distributed guy aerodynamic resultant reacts at the wing attachment, half at the fixed anchor; direct attachment moment is zero.',
        'Taut pinned-wire frequencies include nominal EI; wing-end compliance, sag, damping and unsteady aeroelastic lock-in are not solved.',
        'Combined wing+guy drag power is 250W. Wing-only drag_power_W is kept separate in the structural load normalization.',
        'Front shifts are local ODs at design profiles, interpolated continuously between them; aft straight axis is refitted with 2mm wall clearance.',
        'Common-load tangent torque and vertical stiffness comparisons are separate from re-trimmed cruise deflections.']))
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for case in cases:
        name=case['case'];t=pd.read_csv(out/name/'structural_spanwise.csv')
        axes[0,0].plot(t.y_m,t.main_up_m,label=name);axes[0,1].plot(t.y_m,t.section_twist_deg,label=name)
    axes[0,0].set(xlabel='Half-span (m)',ylabel='Forward spine vertical displacement (m)');axes[0,0].legend()
    axes[0,1].set(xlabel='Half-span (m)',ylabel='Elastic section twist (deg)');axes[0,1].legend()
    rows=cases[1]['wire_modes'];labels=[f"{r['spine']} {r['station_m']:g}m" for r in rows];x=np.arange(4)
    axes[1,0].bar(x-.18,[r['fundamental_with_bending_Hz'] for r in rows],width=.36,label='First pinned-wire mode')
    axes[1,0].bar(x+.18,[r['shedding_Hz'] for r in rows],width=.36,label='Shedding, St=0.20');axes[1,0].set_yscale('log')
    axes[1,0].set_xticks(x,labels);axes[1,0].set_ylabel('Frequency (Hz)');axes[1,0].legend(fontsize=8)
    axes[1,1].bar(['Original','Forward shifted'],[c['section_tip_torque_stiffness_Nm_per_deg'] for c in common])
    axes[1,1].set_ylabel('Same-load section tip torque stiffness (Nm/deg)')
    for ax in axes.flat:ax.grid(alpha=.25)
    fig.suptitle('Forward-spine shift and guy drag · 250W combined wing+wire power · provisional material properties')
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    # Exact updated physical stacking for review.
    from optimize_parallel_wing import draw
    target=out/'forward_shifted';draw(json.loads((target/'wing.json').read_text()),json.loads((target/'structure_input.json').read_text()),target,original)


if __name__=='__main__':main()
