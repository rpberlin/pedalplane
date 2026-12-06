"""Independent beam solutions and assembly geometry/mass checks."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_structure import (Settings, tube_layout, integrate_beam,
                            circle_clearance, polygon_properties,force_axis_center,WireSettings,solve_wire,solve_wires)
from stack_wing_resultants import resultant_intersection


class StructureTests(unittest.TestCase):
    def test_uniform_cantilever(self):
        L,q,EI,GJ,t=4.,7.,1000.,500.,3.
        edges=np.linspace(0,L,2001); dy=np.diff(edges)
        r=integrate_beam(edges,q*dy,t*dy,np.full(len(dy),EI),np.full(len(dy),GJ))
        self.assertAlmostEqual(r['bending_deflection_m'][-1],q*L**4/(8*EI),places=6)
        self.assertAlmostEqual(np.deg2rad(r['bending_slope_deg'][-1]),q*L**3/(6*EI),places=6)
        self.assertAlmostEqual(np.deg2rad(r['torsional_twist_deg'][-1]),t*L**2/(2*GJ),places=9)

    def test_tip_point_load_and_torque(self):
        L,P,T,EI,GJ=3.,11.,5.,900.,400.
        edges=np.linspace(0,L,1001); n=len(edges)-1
        r=integrate_beam(edges,np.zeros(n),np.zeros(n),np.full(n,EI),np.full(n,GJ),[L],[P],[T])
        self.assertAlmostEqual(r['bending_deflection_m'][-1],P*L**3/(3*EI),places=6)
        self.assertAlmostEqual(np.deg2rad(r['torsional_twist_deg'][-1]),T*L/GJ,places=10)

    def test_stepped_beam_with_rigid_extension(self):
        # Unit end load, EI=2 for [0,1], EI=5 for [1,2], rigid [2,3].
        # tip compliance = integral (3-y)^2/EI dy = 19/6 + 7/15.
        edges=np.linspace(0,3,3001); y=(edges[:-1]+edges[1:])/2
        ei=np.where(y<1,2.,np.where(y<2,5.,np.inf))
        r=integrate_beam(edges,np.zeros(len(y)),np.zeros(len(y)),ei,ei,[3.],[1.],[0.])
        self.assertAlmostEqual(r['bending_deflection_m'][-1],19/6+7/15,places=6)
        self.assertAlmostEqual(r['bending_slope_deg'][2000],r['bending_slope_deg'][-1],places=9)

    def test_layout_and_mass(self):
        s=Settings(); tubes=tube_layout(s)
        np.testing.assert_allclose([t.start_m for t in tubes],[0,2.88,8.82])
        np.testing.assert_allclose([t.end_m for t in tubes],[3,8.88,9.82])
        self.assertAlmostEqual(sum(2*t.length_m*t.area*s.density_kg_m3 for t in tubes),4.634634562208345)
        self.assertEqual(s.G_Pa,20e9)

    def test_polygon_area_and_clearance(self):
        rectangle=np.array([[0,0],[2,0],[2,1],[0,1]])
        area,center=polygon_properties(rectangle)
        self.assertEqual(area,2.)
        np.testing.assert_allclose(center,[1,.5])
        self.assertAlmostEqual(circle_clearance(rectangle,np.array([1,.5])),.5)
        self.assertLess(circle_clearance(rectangle,np.array([3,.5])),0)

    def test_flat_camber_center_of_pressure(self):
        # M=-10 N m/m and L=100 N/m imply x_cp = .25c + .10 m.
        x=np.linspace(0,1,101)
        roots,residual=resultant_intersection(x,np.zeros_like(x),2.,0.,100.,5.,-10.)
        self.assertEqual(len(roots),1)
        self.assertAlmostEqual(roots[0],.30,places=12)
        self.assertAlmostEqual(residual(roots[0]),0.,places=12)

    def test_zero_lift_with_moment_has_no_flat_camber_intersection(self):
        x=np.linspace(0,1,101)
        roots,_=resultant_intersection(x,np.zeros_like(x),1.,0.,0.,1.,-2.)
        self.assertEqual(roots,[])

    def test_aligned_spine_cancels_prescribed_moment(self):
        x=np.linspace(0,1,101)
        polygon=np.vstack([np.column_stack([x,np.full_like(x,.1)]),
                           np.column_stack([x[::-1],np.full_like(x,-.1)])])
        center,valid=force_axis_center(polygon,1.,0.,10.,1.,-1.)
        self.assertTrue(valid)
        np.testing.assert_allclose(center,[.35,0],atol=1e-12)
        _,valid=force_axis_center(polygon,1.,0.,0.,1.,-1.)
        self.assertFalse(valid)

    def test_wire_equilibrium_and_hookes_law(self):
        wire=WireSettings()
        r=solve_wire(3.,.01,wire)
        self.assertAlmostEqual(r['attachment_deflection_m'],3.-.01*r['vertical_point_load_down_N'],places=9)
        self.assertAlmostEqual(r['tension_N'],wire.E_Pa*r['area_m2']*r['strain'],places=9)
        self.assertAlmostEqual(r['mass_each_kg'],7850*np.pi*.002**2/4*np.sqrt(27.25),places=12)
        self.assertEqual(r['point_torque_Nm'],0.)

    def test_wire_small_displacement_limit(self):
        w=WireSettings()
        free=1e-5; compliance=.01
        L=np.hypot(5,1.5)
        k=w.E_Pa*np.pi*w.diameter_m**2/4/L*(1.5/L)**2
        expected=free/(1+compliance*k)
        actual=solve_wire(free,compliance,w)['attachment_deflection_m']
        self.assertAlmostEqual(actual/expected,1.,places=5)

    def test_wire_goes_slack_under_downward_motion(self):
        r=solve_wire(-.01,.01,WireSettings())
        self.assertEqual(r['tension_N'],0.)
        self.assertEqual(r['attachment_deflection_m'],-.01)

    def test_coupled_wires_match_single_wire_limit(self):
        w=WireSettings()
        a=solve_wire(3.,.01,w)
        b=solve_wires([3.],[[.01]],[w])[0]
        self.assertAlmostEqual(a['tension_N'],b['tension_N'],places=6)

    def test_two_wires_match_linear_spring_limit(self):
        wires=[WireSettings(diameter_m=.0025),WireSettings(attach_y_m=6,diameter_m=.0015)]
        C=np.array([[.01,.014],[.014,.025]])
        free=np.array([1e-5,1.8e-5])
        stiffness=[]
        for w in wires:
            length=np.hypot(w.attach_y_m,w.anchor_drop_m)
            stiffness.append(w.E_Pa*np.pi*w.diameter_m**2/4/length*(w.anchor_drop_m/length)**2)
        expected=np.linalg.solve(np.eye(2)+C@np.diag(stiffness),free)
        result=solve_wires(free,C,wires)
        np.testing.assert_allclose([r['attachment_deflection_m'] for r in result],expected,atol=1e-10)

    def test_second_wire_can_unload_first_wire(self):
        wires=[WireSettings(),WireSettings(attach_y_m=6)]
        result=solve_wires([-.01,.1],[[.01,.01],[.01,.02]],wires)
        self.assertTrue(result[0]['slack'])
        self.assertGreater(result[1]['tension_N'],0)
        self.assertLess(max(abs(r['equilibrium_residual_m']) for r in result),1e-8)


if __name__=='__main__': unittest.main()
