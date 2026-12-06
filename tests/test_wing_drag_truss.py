"""Independent frame stiffness and unilateral wire benchmarks."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_drag_truss import frame_element,tension_equilibrium


class DragTrussTests(unittest.TestCase):
    def test_frame_cantilever_axial_and_transverse(self):
        L,EA,EI=2.,1e6,100.
        K,_,_=frame_element(np.array([0.,0.]),np.array([L,0.]),EA,EI)
        u=np.linalg.solve(K[3:,3:],np.array([10.,3.,0.]))
        self.assertAlmostEqual(u[0],10*L/EA,places=12)
        self.assertAlmostEqual(u[1],3*L**3/(3*EI),places=12)
        self.assertAlmostEqual(u[2],3*L**2/(2*EI),places=12)

    def test_frame_rotated_ninety_degrees(self):
        K,_,_=frame_element(np.array([0.,0.]),np.array([0.,2.]),1e6,100.)
        u=np.linalg.solve(K[3:,3:],np.array([-3.,10.,0.]))
        np.testing.assert_allclose(u[:2],[-.08,.00002],atol=1e-12)

    def test_single_wire_tension_and_slack(self):
        K=np.diag([2.,5.]); B=np.array([[1.,0.]]); stiffness=np.array([10.])
        u,T,residual,_=tension_equilibrium(K,B,stiffness,np.array([12.,0.]),[])
        np.testing.assert_allclose(u,[1.,0.]); np.testing.assert_allclose(T,[10.])
        self.assertLess(residual,1e-6)
        u,T,_,_=tension_equilibrium(K,B,stiffness,np.array([-12.,0.]),[])
        np.testing.assert_allclose(u,[-6.,0.]); np.testing.assert_allclose(T,[0.])

    def test_crossed_pair_switches_under_reversal(self):
        K=np.eye(2); B=np.array([[1.,0.],[-1.,0.]])
        positive=tension_equilibrium(K,B,np.array([10.,10.]),np.array([11.,0.]),[])
        negative=tension_equilibrium(K,B,np.array([10.,10.]),np.array([-11.,0.]),[])
        np.testing.assert_allclose(positive[0],-negative[0],atol=1e-12)
        np.testing.assert_allclose(positive[1],negative[1][::-1],atol=1e-12)


if __name__=='__main__': unittest.main()
