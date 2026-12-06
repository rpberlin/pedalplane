"""Analytic cruise power roots and independent mixed-design search checks."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import itertools
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_layout import main_wing
from wing_optimizer import (solve_drag_power_speed,wing_definition,wing_from_definition,
                            WingOptimizerSettings,WingLiftOptimizer,InfeasibleWing,insert_wing_profiles)


class CruiseTests(unittest.TestCase):
    def evaluate(self,speed):
        return dict(lift_N=10*speed**2,profile_drag_N=.6*speed**2,induced_drag_N=.4*speed**2)

    def test_exact_cubic_power_balance(self):
        result=solve_drag_power_speed(self.evaluate,250,(2,15))
        self.assertAlmostEqual(result['speed_m_s'],250**(1/3),places=5)
        self.assertAlmostEqual(result['drag_power_W'],250,places=4)

    def test_no_root_and_failed_interval(self):
        with self.assertRaises(InfeasibleWing):
            solve_drag_power_speed(self.evaluate,1e6,(2,15))
        def gap(speed):
            if 5<speed<8:raise ValueError('missing polar')
            return self.evaluate(speed)
        with self.assertRaises(InfeasibleWing):
            solve_drag_power_speed(gap,250,(2,15))

    def test_selects_highest_lift_power_root_not_fastest(self):
        def evaluate(speed):
            power=250+.5*(speed-6)*(speed-9)*(speed-13)
            return dict(lift_N=100-(speed-6)**2,profile_drag_N=.7*power/speed,
                        induced_drag_N=.3*power/speed)
        result=solve_drag_power_speed(evaluate,250,(5,15))
        self.assertAlmostEqual(result['speed_m_s'],6,places=5)

    def test_insert_two_profiles_preserves_existing_sections(self):
        definition=wing_definition(main_wing())
        expanded=insert_wing_profiles(definition,[.15,.45])
        self.assertEqual(len(expanded['sections']),7)
        for original in definition['sections']:
            self.assertIn(original,expanded['sections'])
        inserted=expanded['sections'][1]
        self.assertEqual(inserted['span_fraction'],.15)
        self.assertAlmostEqual(inserted['twist_deg'],5.)
        self.assertEqual(inserted['offset_xz_m'],[0.,0.])
        with self.assertRaises(ValueError):insert_wing_profiles(definition,[.3])

    def test_roundtrip_preserves_offsets_and_geometry(self):
        definition=wing_definition(main_wing())
        self.assertEqual(definition,wing_definition(wing_from_definition(definition)))


class WingSearchTests(unittest.TestCase):
    def template(self):
        definition=wing_definition(main_wing())
        definition['sections']=[definition['sections'][i] for i in [0,2,4]]
        return definition

    def analysis(self,definition,incidence,speed,modes):
        sections=definition['sections']
        c=np.array([p['chord_m'] for p in sections])
        t=np.array([p['twist_deg'] for p in sections])
        objective=100-30*np.sum((c-.8)**2)-.1*np.sum((t-np.array([6,2,-1]))**2)-.5*(incidence-2)**2
        objective+=5*sum(p['airfoil']=='dae51.dat' for p in sections)
        return dict(lift_N=float(objective*speed**2),profile_drag_N=.6*speed**2,
                    induced_drag_N=.4*speed**2,negative_lift_slope_points=0,
                    dense_cl_residual_rms=0,max_dense_cl_residual=0,warnings=[])

    def test_improves_lift_preserves_offsets_and_returns_cruise(self):
        template=self.template()
        settings=WingOptimizerSettings(max_evaluations=65)
        optimizer=WingLiftOptimizer(template,None,settings,analysis=self.analysis)
        report=optimizer.optimize(progress=lambda _:None)
        best=report['best']
        self.assertGreater(best['lift_N'],report['initial_seed_best']['lift_N'])
        self.assertAlmostEqual(best['speed_m_s'],250**(1/3),places=5)
        self.assertLessEqual(report['evaluated_designs'],65)
        self.assertEqual(best['wing_definition']['span_m'],template['span_m'])
        for original,result in zip(template['sections'],best['wing_definition']['sections']):
            self.assertEqual(original['offset_xz_m'],result['offset_xz_m'])
            self.assertEqual(original['span_fraction'],result['span_fraction'])
        self.assertEqual(best['wing_definition']['sections'][0]['twist_deg'],6)
        self.assertTrue(all(p['airfoil']=='dae51.dat' for p in best['wing_definition']['sections']))

    def test_timed_search_honors_deadline(self):
        optimizer=WingLiftOptimizer(self.template(),None,
                WingOptimizerSettings(max_evaluations=1000,search_seconds=.05),analysis=self.analysis)
        ticks=itertools.count()
        with patch('wing_optimizer.time.monotonic',side_effect=lambda:next(ticks)*.001):
            report=optimizer.optimize(progress=lambda _:None)
        self.assertEqual(report['termination'],'time_budget')
        self.assertLess(report['evaluated_designs'],1000)
        self.assertGreater(report['verified_finalists'],0)

    def test_stalled_sections_are_rejected(self):
        def stall(*args):
            result=self.analysis(*args);result['negative_lift_slope_points']=1;return result
        optimizer=WingLiftOptimizer(self.template(),None,WingOptimizerSettings(max_evaluations=3),analysis=stall)
        with self.assertRaises(InfeasibleWing):optimizer.optimize(progress=lambda _:None)
        self.assertTrue(all(not row['valid'] for row in optimizer.history))

    def test_fine_grid_quality_cannot_be_bypassed(self):
        def bad_fine(definition,incidence,speed,modes):
            result=self.analysis(definition,incidence,speed,modes)
            if modes>=64:result['warnings']=['bad final fit']
            return result
        optimizer=WingLiftOptimizer(self.template(),None,WingOptimizerSettings(max_evaluations=3),analysis=bad_fine)
        with self.assertRaisesRegex(InfeasibleWing,'fine-grid'):
            optimizer.optimize(progress=lambda _:None)


if __name__=='__main__':unittest.main()
