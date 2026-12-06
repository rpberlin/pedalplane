"""Symmetric nonlinear classical lifting-line solver with tabulated section polars.

Classical unswept baseline plus a 3D horseshoe correction for small offsets.
Small induced angles, incompressible
freestream. Fourier circulation couples every section through downwash.
Reference: Prandtl's lifting-line theory, NASA NACA TR-116;
https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/induced-drag-coefficient/
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from flexfoil_wrapper import AIRFOIL_DB, sweep_aoa_re


def geometry(wing,y):
    eta = np.abs(np.asarray(y))/(wing.span/2)
    fractions = [s.span_frac for s in wing.sections]
    chord = np.interp(eta,fractions,[s.chord_frac*wing.root_chord for s in wing.sections])
    twist = np.interp(eta,fractions,[s.twist_deg for s in wing.sections])
    return chord,twist


def _horseshoe_downwash(edges, targets, own_cells, core_radius):
    """Vertical downwash per unit circulation for semi-infinite horseshoes.

    Positive circulation runs along increasing y, wakes extend downstream +x.
    Self-bound segments are excluded (lifting-line principal value).
    """
    matrix=np.zeros((len(targets),len(edges)-1))
    axis=np.array([1.,0.,0.])
    for j,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        ra=targets-a; rb=targets-b
        na=np.linalg.norm(ra,axis=1); nb=np.linalg.norm(rb,axis=1)
        cross=np.cross(ra,rb); cross2=np.sum(cross**2,axis=1)
        factor=np.sum((b-a)*(ra/na[:,None]-rb/nb[:,None]),axis=1)
        bound=np.zeros_like(targets)
        valid=(cross2>1e-20)&(own_cells!=j)
        denominator=cross2+core_radius**2*np.sum((b-a)**2)
        bound[valid]=cross[valid]*(factor[valid]/denominator[valid])[:,None]
        def wake(r,norm):
            perpendicular=r[:,1]**2+r[:,2]**2
            return np.cross(axis,r)*((1+r[:,0]/norm)/(perpendicular+core_radius**2))[:,None]
        velocity=(bound+wake(rb,nb)-wake(ra,na))/(4*np.pi)
        matrix[:,j]=-velocity[:,2]
    return matrix


class OffsetCorrection:
    """Small-sweep/nonplanarity correction to classical Fourier lifting-line.

    The difference of curved and baseline 3D horseshoe influence matrices avoids
    adding baseline discretization error to the analytical straight-wing kernel.
    Vertical induced velocity is retained; this is not a general swept-wing VLM.
    A finite core of 5% of minimum chord regularizes the offset difference only;
    the analytical planar kernel is not softened. Check core sensitivity.
    """
    def __init__(self,wing,collocation_y,n,core_fraction=.05):
        self.active=any(np.any(np.asarray(s.offset)!=0) for s in wing.sections)
        self.wing=wing
        if not self.active:
            return
        positive=collocation_y.copy();positive[-1]=0.
        centers=np.r_[-positive[:-1],positive[::-1]]
        self.edges_y=np.r_[-wing.span/2,(centers[:-1]+centers[1:])/2,wing.span/2]
        chord,twist=geometry(wing,self.edges_y)
        # Bound vortices sit at quarter-chord, 0.05c aft of C/5.
        base_x=.05*chord*np.cos(np.deg2rad(twist))
        base_z=-.05*chord*np.sin(np.deg2rad(twist))
        eta=np.abs(self.edges_y)/(wing.span/2)
        fractions=[s.span_frac for s in wing.sections]
        dx=np.interp(eta,fractions,[s.offset[0] for s in wing.sections])
        dz=np.interp(eta,fractions,[s.offset[1] for s in wing.sections])
        self.core_radius=core_fraction*float(np.min(chord))
        self.base=np.column_stack([base_x,self.edges_y,base_z])
        self.offset=np.column_stack([base_x+dx,self.edges_y,base_z+dz])
        self.gamma_basis=2*wing.span*np.sin(np.arccos(2*centers/wing.span)[:,None]*n)

    def matrix(self,y,n):
        if not self.active:
            return np.zeros((len(y),len(n)))
        own=np.clip(np.searchsorted(self.edges_y,y)-1,0,len(self.edges_y)-2)
        def influence(edges):
            targets=np.column_stack([np.interp(y,self.edges_y,edges[:,0]),y,
                                     np.interp(y,self.edges_y,edges[:,2])])
            return _horseshoe_downwash(edges,targets,own,self.core_radius)
        return (influence(self.offset)-influence(self.base))@self.gamma_basis


def build_polar_library(folder, names, reynolds=(4.5e5,6.5e5,8.5e5,1.05e6), progress=print):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    metadata = dict(flexfoil_version=importlib.metadata.version('flexfoil'),n_panels=160,Ncrit=9,
                    Mach=0,max_iter=200,reynolds=list(reynolds),alphas=list(range(-10,23)),
                    geometry_sha256={name:hashlib.sha256((AIRFOIL_DB/name).read_bytes()).hexdigest()
                                     for name in sorted(names)})
    path = folder/'settings.json'
    old_metadata=json.loads(path.read_text()) if path.exists() else {}
    compatible=all(old_metadata.get(key)==value for key,value in metadata.items() if key!='reynolds')
    tables={}
    for name in sorted(names):
        file=folder/(name+'.csv')
        existing=pd.read_csv(file) if compatible and file.exists() else pd.DataFrame()
        complete=[]
        if len(existing):
            for re,group in existing.groupby('Re'):
                if set(group.alpha_deg)==set(metadata['alphas']) and len(group)==len(metadata['alphas']):
                    complete.append(float(re))
        missing=[r for r in reynolds if r not in complete]
        if missing:
            progress(f'FlexFoil wing polars: {name}, {len(missing)*33} new independent solves')
            new=sweep_aoa_re(name,missing,np.asarray(metadata['alphas']),max_iter=200)
            existing=pd.concat([existing,new],ignore_index=True) if len(existing) else new
        tables[name]=existing[existing.Re.isin(reynolds)].sort_values(['Re','alpha_deg']).reset_index(drop=True)
        tables[name].to_csv(file,index=False)
    path.write_text(json.dumps(metadata,indent=2)+'\n')
    return TabulatedPolars(tables)



class TabulatedPolars:
    def __init__(self,tables):
        self.tables={}
        for name,table in tables.items():
            good=table[table.converged.eq(True)].dropna(subset=['Cl','Cd','Cm'])
            self.tables[name]={float(re):(g.sort_values('alpha_deg').alpha_deg.to_numpy(),
                                        g.sort_values('alpha_deg')[['Cl','Cd','Cm']].to_numpy())
                               for re,g in good.groupby('Re')}

    def _section(self,name,re,alpha,strict):
        table=self.tables[name]
        res=np.array(sorted(table))
        if re<res[0] or re>res[-1]:
            raise ValueError(f'{name}: Re={re:g} outside measured polar range.')
        if len(res)<2:
            raise ValueError(f'{name}: need at least two converged Reynolds polars.')
        upper=int(np.clip(np.searchsorted(res,re),1,len(res)-1))
        lower=upper-1
        fraction=np.log(re/res[lower])/np.log(res[upper]/res[lower])
        values=[]; slopes=[]
        for ri in [res[lower],res[upper]]:
            angles,a=table[ri]
            j=int(np.clip(np.searchsorted(angles,alpha),1,len(angles)-1))
            if strict and (alpha<angles[0] or alpha>angles[-1] or angles[j]-angles[j-1]>2.001):
                raise ValueError(f'{name}, Re={ri:g}: no trustworthy polar coverage at alpha={alpha:.3f}.')
            # Linear continuation is allowed only for Newton trial iterates.
            f=(alpha-angles[j-1])/(angles[j]-angles[j-1])
            values.append(a[j-1]+f*(a[j]-a[j-1]))
            slopes.append((a[j,0]-a[j-1,0])/(angles[j]-angles[j-1]))
        return (1-fraction)*values[0]+fraction*values[1],(1-fraction)*slopes[0]+fraction*slopes[1]

    def evaluate(self,wing,y,re,alpha,strict=True):
        eta=np.abs(y)/(wing.span/2)
        sections=wing.sections
        fractions=np.array([s.span_frac for s in sections])
        result=[]; slopes=[]
        for e,r,a in zip(eta,re,alpha):
            j=int(np.clip(np.searchsorted(fractions,e),1,len(sections)-1))
            f=(e-fractions[j-1])/(fractions[j]-fractions[j-1])
            v0,d0=self._section(sections[j-1].airfoil_file.name,r,a,strict)
            v1,d1=self._section(sections[j].airfoil_file.name,r,a,strict)
            result.append((1-f)*v0+f*v1);slopes.append((1-f)*d0+f*d1)
        return np.asarray(result),np.asarray(slopes)


def solve_wing(wing, polars, alpha_deg=10., speed_m_s=10.,rho=1.22,mu=1.81e-5,
               n_modes=24,integration_points=400,offset_core_fraction=.05):
    if speed_m_s<=0 or rho<=0 or mu<=0 or n_modes<4 or not np.isfinite([alpha_deg,speed_m_s,rho,mu]).all():
        raise ValueError('Require finite conditions, positive speed/density/viscosity, and >=4 modes.')
    if (len(wing.sections)<2 or wing.sections[0].span_frac!=0 or wing.sections[-1].span_frac!=1
            or np.any(np.diff([s.span_frac for s in wing.sections])<=0)):
        raise ValueError('Wing sections must strictly span root=0 through tip=1.')
    offsets=np.asarray([s.offset for s in wing.sections],float)
    distances=np.diff([s.span_frac*wing.span/2 for s in wing.sections])
    if np.any(np.abs(np.diff(offsets,axis=0)/distances[:,None])>.15):
        raise ValueError('Offset gradients exceed the small-sweep/dihedral approximation; use a general 3D wing solver.')
    b=wing.span
    theta=np.arange(1,n_modes+1)*np.pi/(2*n_modes)
    y=b/2*np.cos(theta)
    y[-1]=0.
    n=np.arange(1,2*n_modes,2)
    sine=np.sin(theta[:,None]*n)
    correction=OffsetCorrection(wing,y,n,offset_core_fraction)
    downwash=sine*n/np.sin(theta[:,None])+correction.matrix(y,n)
    chord,twist=geometry(wing,y)
    re=rho*speed_m_s*chord/mu
    circulation_cl=4*b/chord[:,None]*sine
    # Seed with a linearization of the measured CL curve, then continue incidence.
    v0,d0=polars.evaluate(wing,y,re,np.zeros_like(y),strict=False)
    matrix=circulation_cl+np.rad2deg(downwash)*d0[:,None]
    coeff=np.linalg.solve(matrix,v0[:,0]+d0*twist)
    max_residual=0.
    for incidence in np.linspace(0,alpha_deg,max(2,int(abs(alpha_deg))+1)):
        def residual(a):
            effective=incidence+twist-np.rad2deg(downwash@a)
            values,_=polars.evaluate(wing,y,re,effective,strict=False)
            return circulation_cl@a-values[:,0]
        def jacobian(a):
            effective=incidence+twist-np.rad2deg(downwash@a)
            _,slopes=polars.evaluate(wing,y,re,effective,strict=False)
            return circulation_cl+slopes[:,None]*np.rad2deg(downwash)
        solution=least_squares(residual,coeff,jac=jacobian,ftol=1e-11,xtol=1e-11,gtol=1e-11,max_nfev=150)
        coeff=solution.x
        max_residual=float(np.max(np.abs(residual(coeff))))
        if not solution.success or max_residual>1e-5:
            raise ValueError(f'Lifting-line did not converge at alpha={incidence:g}: residual={max_residual:g}.')
    # Gauss-Legendre integration avoids inserting finite, unsupported tip CL values.
    locations,weights=np.polynomial.legendre.leggauss(integration_points)
    ys=b/2*locations
    weights=weights*b/2
    t=np.arccos(locations)
    ss=np.sin(t[:,None]*n)
    induced=(ss*n/np.sin(t[:,None])+correction.matrix(ys,n))@coeff
    gamma=2*b*speed_m_s*(ss@coeff)
    chord,twist=geometry(wing,ys)
    re=rho*speed_m_s*chord/mu
    effective=alpha_deg+twist-np.rad2deg(induced)
    values,slopes=polars.evaluate(wing,ys,re,effective,strict=True)
    if np.any(values[:,1]<=0):
        raise ValueError('Nonpositive profile drag in the accepted solution.')
    q=.5*rho*speed_m_s**2
    lift=rho*speed_m_s*gamma
    di=lift*induced
    profile=q*chord*values[:,1]
    moment=q*chord**2*values[:,2]
    area=wing.full_area
    ar=b*b/area
    cl=np.pi*ar*coeff[0]
    cdi=np.pi*ar*np.sum(n*coeff**2)
    total_lift=q*area*cl
    planar_di=q*area*cdi
    total_di=float(weights@di) if correction.active else float(planar_di)
    cdi=total_di/(q*area)
    integral_lift=float(weights@lift)
    integral_di=float(weights@di)
    if abs(integral_lift-total_lift)>max(abs(total_lift),1)*1e-4 or abs(integral_di-total_di)>max(abs(total_di),1)*1e-4:
        raise ValueError('Fourier and spanwise integration checks disagree.')
    table=pd.DataFrame(dict(y_m=ys,chord_m=chord,twist_deg=twist,Re=re,alpha_effective_deg=effective,
                             alpha_induced_deg=np.rad2deg(induced),gamma_m2_s=gamma,section_Cl=values[:,0],
                             section_Cd=values[:,1],section_Cm=values[:,2],lift_N_per_m=lift,
                             profile_drag_N_per_m=profile,induced_drag_N_per_m=di,
                             section_moment_Nm_per_m=moment))
    dense_cl=2*gamma/(speed_m_s*chord)
    messages=[]
    if np.any(slopes<0):
        messages.append('Negative local lift slope: partly stalled polar branch; steady lifting-line prediction is provisional.')
    if np.max(np.abs(dense_cl-values[:,0]))>.05:
        messages.append('Off-grid section CL residual exceeds 0.05; inspect spanwise resolution and the offset approximation.')
    summary=dict(alpha_deg=alpha_deg,speed_m_s=speed_m_s,rho_kg_m3=rho,mu_Pa_s=mu,
                 span_m=b,area_m2=area,aspect_ratio=ar,lift_N=float(total_lift),
                 profile_drag_N=float(weights@profile),induced_drag_N=float(total_di),
                 total_drag_N=float(weights@profile+total_di),section_moment_Nm=float(weights@moment),
                 CL=float(cl),CDi=float(cdi),span_efficiency=float(cl**2/(np.pi*ar*cdi)),
                 planar_fourier_induced_drag_N=float(planar_di),
                 offsets_included=correction.active,
                 offset_core_fraction=offset_core_fraction,
                 offset_induced_drag_correction_N=float(total_di-planar_di),
                 nonlinear_residual=max_residual,n_modes=n_modes,
                 lift_integration_error_N=integral_lift-total_lift,
                 induced_drag_integration_error_N=None if correction.active else integral_di-total_di,
                 effective_alpha_range_deg=[float(effective.min()),float(effective.max())],
                 negative_lift_slope_points=int((slopes<0).sum()),
                 max_dense_cl_residual=float(np.max(np.abs(dense_cl-values[:,0]))),
                 dense_cl_residual_rms=float(np.sqrt(weights@((dense_cl-values[:,0])**2)/b)),
                 warnings=messages,
                 note='Symmetric Fourier lifting-line with small-offset 3D horseshoe correction; CM is about each local quarter-chord, not an aircraft trim moment.')
    return summary,table,coeff
