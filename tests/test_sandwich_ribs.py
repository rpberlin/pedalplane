"""Sandwich strip section and shear-limit checks."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from assess_sandwich_ribs import sandwich_strip_buckling


class SandwichTests(unittest.TestCase):
    def test_separated_half_mm_faces_give_61_times_bending_rigidity(self):
        r=sandwich_strip_buckling(.05,.35,.005,.0005,52e9,20e6)
        old=52e9*.05*.001**3/12
        self.assertAlmostEqual(r['EI_Nm2']/old,61.,places=10)

    def test_infinite_core_shear_recovers_euler_limit(self):
        r=sandwich_strip_buckling(.05,.35,.005,.0005,52e9,1e16)
        self.assertAlmostEqual(r['shear_corrected_buckling_N']/r['Euler_load_N'],1.,places=7)

    def test_soft_core_controls_capacity(self):
        r=sandwich_strip_buckling(.05,.35,.005,.0005,52e9,1e3)
        self.assertLess(r['shear_corrected_buckling_N'],r['core_shear_stiffness_N'])
        self.assertAlmostEqual(r['shear_corrected_buckling_N']/r['core_shear_stiffness_N'],1.,places=3)

    def test_invalid_layers(self):
        with self.assertRaises(ValueError):
            sandwich_strip_buckling(.05,.35,.005,.003,52e9,20e6)


if __name__=='__main__': unittest.main()
