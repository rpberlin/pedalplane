"""Monotonic washout redesign and provisional local polar stall-margin screen.

Stall screening uses 2D converged polar peaks, not a separated-flow wing model.
https://eaglepubs.erau.edu/introductiontoaerospaceflightvehicles/chapter/stalling-and-spinning/
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from wing_optimizer import wing_from_definition, solve_drag_power_speed
from wing_aerodynamics import TabulatedPolars, solve_wing
from wing_structure import ROOT
from stack_wing_resultants import build_stack, plot_stack


def impose_washout(definition, degrees=3.):
    if not np.isfinite(degrees) or degrees < 0:
        raise ValueError('Washout must be finite and nonnegative.')
    result=copy.deepcopy(definition)
    root=result['sections'][0]['twist_deg']
    for section in result['sections']:
        section['twist_deg']=float(root-degrees*section['span_fraction'])
    result.pop('cruise',None)
    return result


def local_polar_limits(wing,polars,y,reynolds):
    """Peak of the same blended/Re-interpolated section law used by the wing.

    Evaluate only supported angles. Require samples beyond the peak and a lift
    drop to distinguish a measured peak from a truncated rising polar.
    """
    angles=np.arange(-5.,22.001,.25)
    results=[]
    for station,re in zip(y,reynolds):
        valid=[]
        for angle in angles:
            try:
                values,_=polars.evaluate(wing,np.array([station]),np.array([re]),np.array([angle]),strict=True)
                valid.append((angle,float(values[0,0])))
            except ValueError:
                continue
        if not valid: raise ValueError('No supported section polar data.')
        a,cl=np.asarray(valid).T
        k=int(np.argmax(cl))
        confirmed=bool(k<len(a)-1 and np.any(cl[k+1:]<cl[k]-.01)
                       and np.max(np.diff(a[:k+1]),initial=0)<=.251)
        results.append((a[k],cl[k],confirmed))
    return np.asarray(results)


def attach_margin(wing,polars,table):
    # Identical physical locations keep changes of the blended polar peak from
    # masquerading as a grid-resolution effect.
    stations=np.linspace(0,.995*wing.span/2,81)
    result=pd.DataFrame({key:np.interp(stations,table.y_m,table[key]) for key in table.columns})
    result['y_m']=stations
    limits=local_polar_limits(wing,polars,result.y_m.to_numpy(),result.Re.to_numpy())
    result['polar_peak_alpha_deg']=limits[:,0]
    result['polar_peak_Cl']=limits[:,1]
    result['peak_bracketed']=limits[:,2].astype(bool)
    result['stall_margin_deg']=limits[:,0]-result.alpha_effective_deg
    result['lift_utilization']=result.section_Cl/limits[:,1]
    return result


def onset_scan(definition,polars,speed,incidence,output,target_lift_N=None):
    wing=wing_from_definition(definition)
    records=[]; previous=None; onset=None
    for alpha in np.arange(incidence,incidence+24,.75):
        try:
            for iteration in range(10):
                summary,table,_=solve_wing(wing,polars,alpha_deg=float(alpha),speed_m_s=speed,
                    rho=1.22,mu=1.81e-5,n_modes=32,integration_points=160)
                if target_lift_N is None or abs(summary['lift_N']/target_lift_N-1)<1e-4:
                    break
                speed*=np.sqrt(target_lift_N/summary['lift_N'])
            else:
                raise ValueError('Constant-lift speed iteration did not converge.')
            margins=attach_margin(wing,polars,table)
        except ValueError as exc:
            records.append(dict(incidence_deg=float(alpha),status='solver_or_polar_limit',error=str(exc)))
            break
        critical=margins.loc[margins.stall_margin_deg.idxmin()]
        inboard=margins[margins.y_m<=.4*wing.span/2]
        outboard=margins[(margins.y_m>=.7*wing.span/2)&(margins.y_m<=.95*wing.span/2)]
        row=dict(incidence_deg=float(alpha),speed_m_s=float(speed),status='computed',lift_N=summary['lift_N'],
            min_margin_deg=float(critical.stall_margin_deg),critical_y_m=float(critical.y_m),
            inboard_min_margin_deg=float(inboard.stall_margin_deg.min()),
            outboard_min_margin_deg=float(outboard.stall_margin_deg.min()),
            all_peaks_bracketed=bool(margins.peak_bracketed.all()),warnings=summary['warnings'])
        records.append(row)
        print(f"Stall screen: incidence {alpha:.2f}°, minimum margin {row['min_margin_deg']:.2f}° at y={row['critical_y_m']:.2f} m",flush=True)
        if row['min_margin_deg']<=0:
            onset=row
            margins.to_csv(output/'onset_margins.csv',index=False)
            break
        previous=row
    (output/'stall_scan.json').write_text(json.dumps(dict(records=records,last_prestall=previous,first_peak_crossing=onset,
        target_lift_N=target_lift_N,
        note='Increasing aircraft incidence; speed decreases to retain revised cruise lift. Power is not held at 250 W during this stall approach. Screening only, no post-stall progression or safety assurance.'),indent=2)+'\n')
    return records,onset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base=ROOT/'results/wing_optimizer/span20m_250W_7profiles_30min'
    parser.add_argument('--wing',type=Path,default=base/'wing.json')
    parser.add_argument('--output',type=Path,default=ROOT/'results/wing_design/20m_3deg_washout')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    original=json.loads(args.wing.read_text()); revised=impose_washout(original)
    names={s['airfoil'] for s in original['sections']}
    polars=TabulatedPolars({name:pd.read_csv(ROOT/'results/wing_optimizer/polars'/(name+'.csv')) for name in names})
    incidence=original['cruise']['aircraft_incidence_deg']
    wing=wing_from_definition(revised)
    def evaluate(speed):
        summary,_,_=solve_wing(wing,polars,alpha_deg=incidence,speed_m_s=speed,
                              rho=1.22,mu=1.81e-5,n_modes=32,integration_points=200)
        if summary['warnings']: raise ValueError('; '.join(summary['warnings']))
        return summary
    cruise=solve_drag_power_speed(evaluate,250.,(8.,15.))
    # Reclose power with the verification grid, avoiding a stale coarse-grid speed.
    def verified(speed):
        return solve_wing(wing,polars,alpha_deg=incidence,speed_m_s=speed,
                         rho=1.22,mu=1.81e-5,n_modes=64,integration_points=400)[0]
    from scipy.optimize import brentq
    speed=brentq(lambda v:verified(v)['total_drag_N']*v-250,cruise['speed_m_s']*.98,cruise['speed_m_s']*1.02,xtol=1e-7)
    check,table,_=solve_wing(wing,polars,alpha_deg=incidence,speed_m_s=speed,
                          rho=1.22,mu=1.81e-5,n_modes=64,integration_points=400)
    refined,_,_=solve_wing(wing,polars,alpha_deg=incidence,speed_m_s=speed,
                          rho=1.22,mu=1.81e-5,n_modes=96,integration_points=800)
    verification=dict(replay=check,refined=refined,
        lift_relative_difference=abs(check['lift_N']-refined['lift_N'])/check['lift_N'],
        refined_power_W=refined['total_drag_N']*speed)
    if check['warnings'] or refined['warnings'] or verification['lift_relative_difference']>.01 or abs(verification['refined_power_W']-250)>2.5:
        raise ValueError('Cruise verification failed: '+str(verification))
    revised['cruise']=dict(speed_m_s=speed,aircraft_incidence_deg=incidence,
        drag_power_W=check['total_drag_N']*speed,lift_N=check['lift_N'],rho_kg_m3=1.22,mu_Pa_s=1.81e-5)
    (args.output/'wing.json').write_text(json.dumps(revised,indent=2)+'\n')
    (args.output/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    table.to_csv(args.output/'spanwise.csv',index=False)
    baseline=pd.read_csv(args.wing.parent/'spanwise.csv')
    old_margins=attach_margin(wing_from_definition(original),polars,baseline)
    margins=attach_margin(wing,polars,table)
    margins.to_csv(args.output/'cruise_margins.csv',index=False)
    print('Verified revised cruise: '+json.dumps(revised['cruise']),flush=True)
    records,onset=onset_scan(revised,polars,speed,incidence,args.output,target_lift_N=check['lift_N'])
    pre=[r for r in records if r['status']=='computed' and r['min_margin_deg']>0 and not r['warnings']]
    onset_verification=None
    if pre:
        near=pre[-1]
        near_summary,near_table,_=solve_wing(wing,polars,alpha_deg=near['incidence_deg'],speed_m_s=near['speed_m_s'],
            rho=1.22,mu=1.81e-5,n_modes=64,integration_points=400)
        near_margins=attach_margin(wing,polars,near_table)
        near_margins.to_csv(args.output/'near_onset_verified_margins.csv',index=False)
        onset_verification=dict(incidence_deg=near['incidence_deg'],speed_m_s=near['speed_m_s'],
            min_margin_deg=float(near_margins.stall_margin_deg.min()),
            critical_y_m=float(near_margins.loc[near_margins.stall_margin_deg.idxmin(),'y_m']),
            outboard_min_margin_deg=float(near_margins[(near_margins.y_m>=7)&(near_margins.y_m<=9.5)].stall_margin_deg.min()),
            all_peaks_bracketed=bool(near_margins.peak_bracketed.all()),warnings=near_summary['warnings'])
    comparison=dict(original_cruise=original['cruise'],revised_cruise=revised['cruise'],
        original_net_washout_deg=original['sections'][0]['twist_deg']-original['sections'][-1]['twist_deg'],
        revised_net_washout_deg=3.,lift_change_percent=100*(check['lift_N']/original['cruise']['lift_N']-1),
        baseline_cruise_min_margin_deg=float(old_margins.stall_margin_deg.min()),
        revised_cruise_min_margin_deg=float(margins.stall_margin_deg.min()),
        first_peak_crossing=onset,
        near_onset_verification=onset_verification,
        preferred_design_metric='At first inboard polar-peak approach (eta<=0.4), retain >=2 deg local polar-peak angle margin over eta=0.7..0.95, with onset moving outward as incidence rises. 2 deg is a provisional design target, not a certified allowance.',
        limitations=['Rigid wing only: prior structural results show severe unbraced flexibility.',
                     '2D steady polar peaks are uncertain near stall; no separated-flow wing or aileron model.',
                     'Original section offsets retained in aerodynamic analysis; resultant-stack plots are geometric previews only.',
                     'Same aircraft incidence as baseline; chords and airfoils not reoptimized.'])
    (args.output/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for definition,label in [(original,'Original'),(revised,'Monotonic 3° washout')]:
        sections=definition['sections']
        axes[0,0].plot([s['span_fraction']*10 for s in sections],[s['twist_deg'] for s in sections],'o-',label=label)
    for data,label in [(baseline,'Original'),(table,'3° washout')]:
        axes[0,1].plot(data.y_m,data.lift_N_per_m,label=label)
    for data,label in [(old_margins,'Original'),(margins,'3° washout')]:
        axes[1,0].plot(data.y_m,data.stall_margin_deg,label=label)
    computed=[r for r in records if r['status']=='computed']
    axes[1,1].plot([r['incidence_deg'] for r in computed],[r['inboard_min_margin_deg'] for r in computed],label='Inner 40% minimum margin')
    axes[1,1].plot([r['incidence_deg'] for r in computed],[r['outboard_min_margin_deg'] for r in computed],label='70–95% minimum margin')
    axes[1,1].axhline(0,color='black',lw=.8)
    for ax,xlabel,ylabel in zip(axes.flat,['Half-span position (m)','Spanwise position (m)','Half-span position (m)','Aircraft incidence (degrees)'],
            ['Geometric twist (degrees)','Cruise lift (N/m)','Cruise local polar-peak margin (degrees)','Local polar-peak margin (degrees)']):
        ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('20 m wing · smooth 3° washout · 250 W cruise comparison\nStall-margin curves are provisional rigid-wing polar screening')
    fig.savefig(args.output/'comparison.png',dpi=180); plt.close(fig)
    rows,shapes=build_stack(revised,args.output/'spanwise.csv')
    from wing_structure import write_csv
    write_csv(args.output/'stack_profiles.csv',rows); plot_stack(args.output,rows,shapes)
    print(json.dumps(comparison,indent=2),flush=True)


if __name__=='__main__': main()
