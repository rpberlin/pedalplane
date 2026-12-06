"""Tube-wall placement on prescribed camber lines."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from plot_wing_spine import aft_camber_center
from wing_structure import camber_wall_center,force_axis_center


class SpineTests(unittest.TestCase):
    def test_horizontal_camber(self):
        x=np.linspace(0,1,101)
        p=np.array([.35,.04])
        c=aft_camber_center(x,np.full_like(x,.04),p,.8,.025)
        np.testing.assert_allclose(c,[.35+.025/.8,.04],atol=1e-12)

    def test_sloping_camber_exact_wall_distance(self):
        x=np.linspace(0,1,101); camber=.1*x
        p=np.array([.3,.03])
        c=aft_camber_center(x,camber,p,.7,.019)
        self.assertAlmostEqual(np.linalg.norm(c-p)*.7,.019,places=12)
        self.assertAlmostEqual(c[1],.1*c[0],places=12)
        self.assertGreater(c[0],p[0])

    def test_tube_exceeds_remaining_camber(self):
        x=np.linspace(0,1,101)
        with self.assertRaises(ValueError):
            aft_camber_center(x,np.zeros_like(x),np.array([.99,0]),1.,.05)

    def test_rear_wall_center_is_forward_on_sloping_camber(self):
        x=np.linspace(0,1,101); camber=.1*x
        p=np.array([.4,.04])
        c=camber_wall_center(x,camber,p,.7,.025,-1)
        self.assertLess(c[0],p[0])
        self.assertAlmostEqual(c[1],.1*c[0],places=12)
        self.assertAlmostEqual(np.linalg.norm(c-p)*.7,.025,places=12)

    def test_rear_wall_gives_nose_down_moment(self):
        x=np.linspace(0,1,101)
        polygon=np.vstack([np.column_stack([x,np.full_like(x,.1)]),
                           np.column_stack([x[::-1],np.full_like(x,-.1)])])
        center,valid=force_axis_center(polygon,1.,0.,100.,1.,-10.,.025)
        self.assertTrue(valid)
        np.testing.assert_allclose(center,[.325,0],atol=1e-12)
        self.assertAlmostEqual(-10+(center[0]-.25)*100,-2.5,places=10)


if __name__=='__main__': unittest.main()
