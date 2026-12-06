"""Analytic power balance and mixed-design search regression checks."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from propeller_optimizer import (solve_shaft_rpm, InfeasibleDesign, OptimizerSettings,
                                 AirfoilFit, ThrustOptimizer)


class PowerSolveTests(unittest.TestCase):
    def evaluator(self,rpm):
        return SimpleNamespace(rpm=rpm,T_N=rpm*.01,Q_Nm=rpm**2*1e-6,
                               P_shaft_W=rpm**3*1e-6,stdout='')

    def test_known_power_root_and_airspeed(self):
        r=solve_shaft_rpm(None,125,8,(50,1500),evaluate=self.evaluator)
        self.assertAlmostEqual(r.rpm,500,places=4)
        self.assertAlmostEqual(r.P_shaft_W,125,places=4)

    def test_no_root_and_failed_convergence(self):
        with self.assertRaises(InfeasibleDesign):
            solve_shaft_rpm(None,1e9,0,(50,1500),evaluate=self.evaluator)
        def failed(rpm):
            r=self.evaluator(rpm);r.stdout='GVCALC: Not converged.';return r
        with self.assertRaises(InfeasibleDesign):
            solve_shaft_rpm(None,125,0,(50,1500),evaluate=failed)

    def test_multiple_stable_roots_choose_highest_thrust(self):
        def evaluate(rpm):
            p=200+1e-6*(rpm-200)*(rpm-500)*(rpm-900)
            return SimpleNamespace(rpm=rpm,T_N=rpm*.01,Q_Nm=p/(rpm*np.pi/30),
                                   P_shaft_W=p,stdout='')
        result=solve_shaft_rpm(None,200,0,(100,1100),evaluate=evaluate)
        self.assertAlmostEqual(result.rpm,900,places=3)

    def test_failed_interval_is_not_bridged(self):
        def evaluate(rpm):
            if 350<rpm<650:
                raise RuntimeError('solver failed')
            return self.evaluator(rpm)
        with self.assertRaises(InfeasibleDesign):
            solve_shaft_rpm(None,125,0,(50,1500),evaluate=evaluate)

    def test_invalid_inputs(self):
        for power,speed in [(-1,0),(100,-1)]:
            with self.assertRaises(ValueError):
                solve_shaft_rpm(None,power,speed,evaluate=self.evaluator)


class SearchTests(unittest.TestCase):
    def library(self):
        base=dict(CL0=.4,CL_a=6.,Cl_min=-1.,Cl_max=2.,CD0=.01,Cd2u=.05,
                  Cd2l=.05,CLCD0=.5,Re_ref=1e5,Re_exp=-.3)
        return [AirfoilFit(n,base.copy(),(1e3,1e7),(-1,2),{'warnings':[]})
                for n in ['dae11.dat','dae21.dat']]

    def evaluate(self,prop,s):
        chords=np.array([p.chord_m for p in prop.sections])
        twists=np.array([p.beta_deg for p in prop.sections])
        bonus=sum(p.airfoil_name=='dae21.dat' for p in prop.sections)
        thrust=20-100*np.sum((chords-.18)**2)-.005*np.sum((twists-25)**2)+bonus
        radial=dict(radius=[p.r_m for p in prop.sections],Re=[1e5]*s.n_profiles,
                    Cl=[.5]*s.n_profiles,Mach=[.1]*s.n_profiles)
        return SimpleNamespace(T_N=thrust,rpm=500.,P_shaft_W=s.power_W,Q_Nm=s.power_W/(500*np.pi/30),radial=radial)

    def test_improves_design_and_preserves_uniform_stations(self):
        settings=OptimizerSettings(2.,.2,250.,8.,n_profiles=3,max_evaluations=100)
        opt=ThrustOptimizer(settings,self.library(),evaluator=self.evaluate)
        result=opt.optimize(progress=lambda _:None)
        self.assertGreater(result['best']['thrust_N'],result['initial']['thrust_N'])
        self.assertLessEqual(result['evaluated_designs'],100)
        np.testing.assert_allclose(np.diff(opt.radii),np.diff(opt.radii)[0])
        self.assertTrue(all(p['airfoil']=='dae21.dat' for p in result['best']['profiles']))
        self.assertEqual(result['best']['shaft_power_W'],250.)

    def test_interpolated_geometry_overshoot_is_rejected(self):
        def overshoot(prop,s):
            result=self.evaluate(prop,s)
            result.radial['chord']=[s.chord_bounds_m[1]+.1]*s.n_profiles
            return result
        opt=ThrustOptimizer(OptimizerSettings(2.,.2,250.,8.,n_profiles=3),
                            self.library(),evaluator=overshoot)
        with self.assertRaisesRegex(InfeasibleDesign,'geometry'):
            opt._evaluate(np.full(3,.2),np.full(3,25.),['dae21.dat']*3)

    def test_reynolds_extrapolation_is_rejected(self):
        def out_of_range(prop,s):
            result=self.evaluate(prop,s)
            result.radial['Re']=[1e9]*s.n_profiles
            return result
        opt=ThrustOptimizer(OptimizerSettings(2.,.2,250.,8.,n_profiles=3,max_evaluations=5),
                            self.library(),evaluator=out_of_range)
        with self.assertRaises(InfeasibleDesign):
            opt.optimize(progress=lambda _:None)
        self.assertTrue(all(not row['valid'] for row in opt.history))


if __name__=='__main__':
    unittest.main()
