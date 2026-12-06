"""Numerical regression checks; no external solver required."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from flexfoil_wrapper import fit_qprop_polars, qprop_drag, evaluate_qprop_model, run_flexfoil, QpropFitError
from propeller_layout import Propeller


class FitterTests(unittest.TestCase):
    def setUp(self):
        self.expected = dict(CL0=.4, CL_a=6., CD0=.012, CLCD0=.5,
                             Cd2u=.04, Cd2l=.08, Re_ref=1e5, Re_exp=-.35)
        rows = []
        # Shared CL stations make the Reynolds exponent analytically identifiable.
        for re in [5e4, 1e5, 2e5]:
            for alpha in np.linspace(-4, 8, 49):
                cl, cd = evaluate_qprop_model(self.expected, alpha, re)
                rows.append(dict(Re=re, alpha_deg=alpha, Cl=float(cl), Cd=float(cd),
                                 Cm=-.1, converged=True))
        self.polar = pd.DataFrame(rows)

    def fit(self, data=None):
        return fit_qprop_polars(self.polar if data is None else data, 1e5, (-4,8), (0,6))

    def test_recovers_known_asymmetric_polar_and_re_scaling(self):
        params, diagnostics = self.fit()
        for key in self.expected:
            self.assertAlmostEqual(params[key], self.expected[key], delta=max(abs(self.expected[key])*.015, 1e-4))
        self.assertLess(diagnostics['drag_relative_rmse'], .003)
        self.assertLess(diagnostics['lift_error']['rmse'], 1e-10)
        self.assertFalse(diagnostics['warnings'])

    def test_failed_outliers_are_excluded(self):
        bad = self.polar.iloc[[0]].copy()
        bad.loc[:, ['Cl','Cd','Cm']] = [999, 999, 999]
        bad.loc[:, 'alpha_deg'] = -3.9
        bad.loc[:, 'converged'] = False
        a, _ = self.fit()
        b, d = self.fit(pd.concat([self.polar,bad], ignore_index=True))
        self.assertEqual(a,b)
        self.assertEqual(d['failed_points'],1)

    def test_insufficient_or_multivalued_data_rejected(self):
        with self.assertRaisesRegex(ValueError,'two Reynolds'):
            self.fit(self.polar[self.polar.Re==1e5])
        bad = self.polar.copy()
        bad.loc[1,'Cl'] = -999
        with self.assertRaisesRegex(ValueError,'Non-monotonic'):
            self.fit(bad)
        with self.assertRaisesRegex(ValueError,'lift points'):
            self.fit(self.polar[self.polar.alpha_deg < 1])

    def test_quality_gate_and_explicit_review_override(self):
        data = self.polar.copy()
        data.loc[data.Re == 2e5, 'Cl'] += .3
        with self.assertRaises(QpropFitError) as caught:
            self.fit(data)
        self.assertIn('Re-independent CL', str(caught.exception))
        self.assertIsNotNone(caught.exception.diagnostics)
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            _, diagnostics = fit_qprop_polars(data, 1e5, (-4,8), (0,6), allow_poor_fit=True)
        self.assertTrue(emitted)
        self.assertTrue(diagnostics['warnings'])

    def test_missing_reynolds_polar_and_duplicate_points_rejected(self):
        data = self.polar.copy()
        data.loc[data.Re == 2e5, 'converged'] = False
        with self.assertRaisesRegex(ValueError, 'Insufficient converged drag'):
            self.fit(data)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.fit(pd.concat([self.polar,self.polar.iloc[[0]]]))

    def test_export_contains_both_curvatures_and_vertex(self):
        params, _ = self.fit()
        prop = Propeller(1., .2, .05, 2)
        for r in [.1,.3,.49]:
            prop.add_section(r_m=r,chord_m=.05,beta_deg=25,af_fit=params)
        lines = prop.to_qprop_prop_text().splitlines()
        drag = next(line for line in lines if '!  CD0' in line)
        values = list(map(float, drag.split('!')[0].split()))
        np.testing.assert_allclose(values,[params[k] for k in ['CD0','Cd2u','Cd2l','CLCD0']],rtol=1e-9)

    def test_nonconverged_solver_never_becomes_zero_coefficients(self):
        class Result:
            success=True
            converged=False
            cl=1.; cd=.01; cm=-.1
            iterations=200; residual=1.; error=None
        class Foil:
            def solve(self,**kwargs):
                assert kwargs['store'] is False
                return Result()
        with tempfile.NamedTemporaryFile() as f, patch('flexfoil_wrapper._load_airfoil',return_value=Foil()):
            result=run_flexfoil(f.name,1e5,0)
        self.assertFalse(result['converged'])
        self.assertIsNone(result['Cl'])
        self.assertIsNone(result['Cd'])
        self.assertIsNone(result['Cm'])


if __name__ == '__main__':
    unittest.main()
