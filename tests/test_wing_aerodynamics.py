"""Independent lifting-line benchmarks and geometry regression checks."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_layout import Wing, WingSection, rectangular_wing, main_wing, offset_scale_and_rotate
from wing_aerodynamics import solve_wing,TabulatedPolars,build_polar_library


class LinearPolar:
    def evaluate(self,wing,y,re,alpha,strict=True):
        alpha=np.asarray(alpha)
        values=np.column_stack([2*np.pi*np.deg2rad(alpha),np.full(len(alpha),.01),np.full(len(alpha),-.05)])
        return values,np.full(len(alpha),2*np.pi*np.pi/180)


class WingTests(unittest.TestCase):
    def test_geometry_area_aspect_and_chord_scale(self):
        wing=rectangular_wing()
        self.assertAlmostEqual(wing.full_area,13.5)
        self.assertAlmostEqual(wing.aspect_ratio,6.)
        self.assertAlmostEqual(np.ptp(wing.sections[0].fullsection_xyz_coords[:,0]),1.5,delta=.001)
        self.assertIsNotNone(wing.sections[0]._load_airfoil())
        main=main_wing()
        self.assertAlmostEqual(main.full_area,15.385)
        self.assertAlmostEqual(main.aspect_ratio,289/15.385)
        self.assertEqual(main.sections[-1].offset,(-.1,.05))
        p,_=offset_scale_and_rotate((0,0),np.array([[.2,0],[1.,0]]),np.array([[.2,0],[0.,0]]),2.,10.)
        np.testing.assert_allclose(p[0],[0.,0.],atol=1e-14)

    def test_elliptical_wing_exact_solution(self):
        b,c0=10.,1.5
        wing=SimpleNamespace(span=b,full_area=np.pi*b*c0/4,
            sections=[SimpleNamespace(span_frac=x,offset=(0.,0.)) for x in [0,1]])
        def ellipse(wing,y):
            return c0*np.sqrt(1-(2*y/b)**2),np.zeros_like(y)
        with patch('wing_aerodynamics.geometry',side_effect=ellipse):
            summary,_,a=solve_wing(wing,LinearPolar(),alpha_deg=5,n_modes=12)
        ar=b*b/wing.full_area
        expected_cl=2*np.pi*np.deg2rad(5)/(1+2/ar)
        self.assertAlmostEqual(summary['CL'],expected_cl,places=10)
        self.assertAlmostEqual(summary['span_efficiency'],1.,places=10)
        self.assertAlmostEqual(summary['CDi'],expected_cl**2/(np.pi*ar),places=10)
        self.assertLess(np.max(np.abs(a[1:])),1e-12)
        self.assertLess(abs(summary['induced_drag_integration_error_N']),1e-7)

    def test_rectangular_wing_grid_convergence_and_profile_drag(self):
        wing=rectangular_wing()
        outputs=[solve_wing(wing,LinearPolar(),alpha_deg=5,n_modes=n)[0] for n in [8,16,24]]
        self.assertLess(abs(outputs[-1]['CL']-outputs[-2]['CL'])/outputs[-1]['CL'],.001)
        result=outputs[-1]
        self.assertGreater(result['induced_drag_N'],0)
        self.assertLess(result['CL'],2*np.pi*np.deg2rad(5))
        self.assertAlmostEqual(result['profile_drag_N'],.5*1.22*100*13.5*.01,places=8)
        self.assertTrue(0<result['span_efficiency']<=1)

    def test_offset_translation_invariance_and_real_offset_effect(self):
        base=rectangular_wing()
        original=solve_wing(base,LinearPolar(),alpha_deg=5,n_modes=16)[0]
        for section in base.sections:
            section.offset=(.4,.2)
        translated=solve_wing(base,LinearPolar(),alpha_deg=5,n_modes=16)[0]
        self.assertAlmostEqual(original['lift_N'],translated['lift_N'],places=6)
        self.assertAlmostEqual(original['induced_drag_N'],translated['induced_drag_N'],delta=1e-5)
        main=main_wing()
        with_offsets=solve_wing(main,LinearPolar(),alpha_deg=5,n_modes=24)[0]
        for section in main.sections:
            section.offset=(0.,0.)
        without_offsets=solve_wing(main,LinearPolar(),alpha_deg=5,n_modes=24)[0]
        self.assertGreater(abs(with_offsets['induced_drag_N']-without_offsets['induced_drag_N']),.01)
        self.assertLess(abs(with_offsets['lift_N']-without_offsets['lift_N'])/with_offsets['lift_N'],.1)

    def test_polar_cache_extension_only_solves_missing_reynolds(self):
        import pandas as pd
        calls=[]
        def sweep(name,res,alphas,**kwargs):
            calls.append(list(res))
            return pd.DataFrame([dict(Re=re,alpha_deg=a,Cl=.1*a,Cd=.01,Cm=-.1,converged=True)
                                 for re in res for a in alphas])
        with tempfile.TemporaryDirectory() as folder, patch('wing_aerodynamics.sweep_aoa_re',side_effect=sweep):
            build_polar_library(folder,['dae11.dat'],reynolds=(4.5e5,),progress=lambda _:None)
            build_polar_library(folder,['dae11.dat'],reynolds=(4.5e5,6.5e5),progress=lambda _:None)
            build_polar_library(folder,['dae11.dat'],reynolds=(4.5e5,6.5e5),progress=lambda _:None)
        self.assertEqual(calls,[[4.5e5],[6.5e5]])

    def test_polar_coverage_failures_are_explicit(self):
        import pandas as pd
        rows=[]
        for re in [1e5,2e5]:
            for alpha in [-5.,-4.,0.,1.]:
                rows.append(dict(Re=re,alpha_deg=alpha,Cl=.1*alpha,Cd=.01,Cm=-.1,converged=True))
        polars=TabulatedPolars({'dae11.dat':pd.DataFrame(rows)})
        with self.assertRaisesRegex(ValueError,'coverage'):
            polars._section('dae11.dat',1.5e5,-2,True)
        with self.assertRaisesRegex(ValueError,'outside'):
            polars._section('dae11.dat',3e5,0,True)


if __name__=='__main__':
    unittest.main()
