"""Crossflow drag, Reynolds number and taut-wire frequency screening in SI.

Cd=1.2 and St=0.20 are explicit subcritical circular-cylinder assumptions, with
sensitivity ranges. No creeping-flow law, CFD or vibration stability approval.
"""
import numpy as np

SOURCES={
    'cylinder_drag':'https://www.govinfo.gov/content/pkg/GOVPUB-TD3-PURL-gpo31579/pdf/GOVPUB-TD3-PURL-gpo31579.pdf',
    'reynolds':'https://www.grc.nasa.gov/www/k-12/airplane/reynolds.html',
    'cable_vibration':'https://www.fhwa.dot.gov/publications/research/infrastructure/bridge/05083/appendc.cfm',
    'low_re_cylinder_experiments':'https://lucris.lub.lu.se/ws/portalfiles/portal/137949583/Norberg_Publikation_87_2.pdf',
    'cable_mechanics':'https://www.fhwa.dot.gov/publications/research/infrastructure/bridge/05083/appendg.cfm'}


def crossflow_drag(speed,diameter,length,direction,rho=1.22,mu=1.81e-5,cd=1.2):
    if min(speed,diameter,length,rho,mu,cd)<=0:raise ValueError('Positive physical inputs required.')
    n=np.asarray(direction,float);n/=np.linalg.norm(n)
    velocity=np.array([speed,0.,0.]);normal=velocity-n*(velocity@n);uperp=float(np.linalg.norm(normal))
    force=.5*rho*cd*diameter*length*uperp*normal
    return dict(Re_crossflow=rho*uperp*diameter/mu,normal_speed_m_s=uperp,force_each_N=force.tolist(),
        drag_each_N=float(force[0]),Cd=cd,projected_drag_power_each_W=float(force[0]*speed))


def wire_frequencies(tension,length,diameter,unstretched_length=None,normal_speed=None,
                     density=7850.,E=200e9,strouhal=.20):
    if min(tension,length,diameter,density,E)<=0:raise ValueError('Taut wire and positive dimensions required.')
    area=np.pi*diameter**2/4;I=np.pi*diameter**4/64
    linear_mass=density*area*(unstretched_length or length)/length
    def mode(n):
        k=n*np.pi/length
        return float(np.sqrt((tension*k*k+E*I*k**4)/linear_mass)/(2*np.pi))
    result=dict(linear_mass_loaded_kg_m=linear_mass,fundamental_string_Hz=float(np.sqrt(tension/linear_mass)/(2*length)),
        fundamental_with_bending_Hz=mode(1),boundary_assumption='Pinned endpoints, uniform mean tension, nominal solid-steel-wire EI; flexible wing-anchor coupling and damping omitted.')
    if normal_speed is not None:
        shedding=strouhal*normal_speed/diameter;omega2=(2*np.pi*shedding)**2
        a=E*I/linear_mass*(np.pi/length)**4;b=tension/linear_mass*(np.pi/length)**2
        continuous_n=np.sqrt(2*omega2/(b+np.sqrt(b*b+4*a*omega2)))
        nearest=max(1,int(round(continuous_n)))
        result.update(Strouhal=strouhal,shedding_Hz=float(shedding),shedding_band_Hz=[.18*normal_speed/diameter,.22*normal_speed/diameter],
            shedding_to_fundamental_ratio=float(shedding/mode(1)),nearest_pinned_beam_mode=nearest,
            nearest_mode_Hz=mode(nearest),nearest_mode_detuning_percent=float(100*(mode(nearest)/shedding-1)))
    return result
