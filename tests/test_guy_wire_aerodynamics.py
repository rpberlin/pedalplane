"""Independent crossflow projection and string/beam frequency limits."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from guy_wire_aerodynamics import crossflow_drag,wire_frequencies
from optimize_smooth_propeller import bernstein,fit_controls


class WirePhysicsTests(unittest.TestCase):
    def test_perpendicular_cylinder_drag_and_reynolds(self):
        r=crossflow_drag(10,.002,5,[0,1,0])
        self.assertAlmostEqual(r['drag_each_N'],.5*1.22*100*1.2*.002*5)
        self.assertAlmostEqual(r['Re_crossflow'],1.22*10*.002/1.81e-5)

    def test_yaw_projection_and_parallel_limit(self):
        base=crossflow_drag(10,.002,5,[0,1,0])
        yaw=crossflow_drag(10,.002,5,[1,1,0])
        self.assertAlmostEqual(yaw['drag_each_N']/base['drag_each_N'],np.sin(np.pi/4)**3)
        self.assertAlmostEqual(crossflow_drag(10,.002,5,[1,0,0])['drag_each_N'],0.)

    def test_string_frequency_and_mass_conservation(self):
        d=np.sqrt(4/(np.pi*1000))
        r=wire_frequencies(100,2,d,density=1000,E=1.)
        self.assertAlmostEqual(r['fundamental_string_Hz'],2.5)
        stretched=wire_frequencies(100,2,d,unstretched_length=1.98,density=1000,E=1.)
        self.assertAlmostEqual(stretched['linear_mass_loaded_kg_m'],.99)

    def test_bending_stiffness_and_shedding_scaling(self):
        r=wire_frequencies(300,5,.002,normal_speed=10.)
        self.assertGreater(r['fundamental_with_bending_Hz'],r['fundamental_string_Hz'])
        self.assertAlmostEqual(r['shedding_Hz'],1000.)
        self.assertLessEqual(abs(r['nearest_mode_detuning_percent']),10.)

    def test_smooth_chord_partition_and_polynomial_recovery(self):
        t=np.linspace(0,1,9);basis=bernstein(t,3);controls=np.array([.19,.25,.24,.20])
        np.testing.assert_allclose(basis.sum(axis=1),1.)
        np.testing.assert_allclose(fit_controls(basis@controls,3,(.1,.5)),controls,atol=1e-10)
        dense=bernstein(np.linspace(0,1,1001),3)@controls
        self.assertGreaterEqual(dense.min(),controls.min());self.assertLessEqual(dense.max(),controls.max())


if __name__=='__main__':unittest.main()
