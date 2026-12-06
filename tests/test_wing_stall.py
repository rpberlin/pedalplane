"""Washout geometry invariants and independently prescribed polar peaks."""
import copy
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_stall import impose_washout, local_polar_limits


class StallTests(unittest.TestCase):
    def test_linear_washout_preserves_other_geometry(self):
        wing=dict(span_m=20,sections=[dict(span_fraction=e,twist_deg=t,chord_m=.8,
                  airfoil='dae31.dat',offset_xz_m=[-.02,.03]) for e,t in [(0,6),(.6,4),(1,2)]],
                  cruise=dict(lift_N=1000))
        original=copy.deepcopy(wing)
        result=impose_washout(wing,3)
        self.assertEqual(wing,original)
        np.testing.assert_allclose([s['twist_deg'] for s in result['sections']],[6,4.2,3])
        self.assertNotIn('cruise',result)
        for before,after in zip(wing['sections'],result['sections']):
            for key in ['chord_m','airfoil','span_fraction','offset_xz_m']:
                self.assertEqual(before[key],after[key])

    def test_peak_requires_observed_post_peak_drop(self):
        class Peaked:
            def evaluate(self,wing,y,re,a,strict=True):
                cl=np.where(a<=12,.1*a,1.2-.15*(a-12))
                return np.column_stack([cl,np.zeros_like(a),np.zeros_like(a)]),np.zeros_like(a)
        peak=local_polar_limits(None,Peaked(),[0],[5e5])[0]
        np.testing.assert_allclose(peak,[12,1.2,1])
        class Rising:
            def evaluate(self,wing,y,re,a,strict=True):
                return np.column_stack([.1*a,np.zeros_like(a),np.zeros_like(a)]),np.zeros_like(a)
        self.assertEqual(local_polar_limits(None,Rising(),[0],[5e5])[0,2],0)

    def test_invalid_washout(self):
        for value in [-1,np.nan]:
            with self.assertRaises(ValueError): impose_washout({},value)


if __name__=='__main__': unittest.main()
