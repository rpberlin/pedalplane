"""Independent 3D beam limits and energy/tangent consistency checks."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_frame_3d import beam_3d,beam_response,wire_response,bending_matrix


class Frame3DTests(unittest.TestCase):
    def beam(self):
        return beam_3d(np.zeros(3),np.array([0.,2.,0.]),1e6,100.,200.,30.)

    def test_linear_cantilever_axial_bending_and_torsion(self):
        b=self.beam(); _,_,K,_,_=beam_response(b,np.zeros(12))
        force=np.zeros(6); force[0]=3.; force[1]=10.; force[2]=6.; force[4]=2.
        u=np.linalg.solve(K[6:,6:],force)
        self.assertAlmostEqual(u[0],3*2**3/(3*200),places=12)
        self.assertAlmostEqual(u[1],10*2/1e6,places=12)
        self.assertAlmostEqual(u[2],6*2**3/(3*100),places=12)
        self.assertAlmostEqual(u[4],2*2/30,places=12)

    def test_beam_energy_gradient_and_tangent(self):
        b=self.beam(); rng=np.random.default_rng(42); u=rng.normal(0,.001,12)
        direction=rng.normal(size=12); direction/=np.linalg.norm(direction)
        energy,force,K,_,_=beam_response(b,u); epsilon=1e-7
        plus=beam_response(b,u+epsilon*direction); minus=beam_response(b,u-epsilon*direction)
        self.assertAlmostEqual((plus[0]-minus[0])/(2*epsilon),force@direction,places=5)
        np.testing.assert_allclose((plus[1]-minus[1])/(2*epsilon),K@direction,rtol=1e-6,atol=1e-5)

    def test_finite_wire_tangent(self):
        a=np.array([0.,0.,-1.5]); b=np.array([0.,5.,0.]); L0=np.linalg.norm(b-a)
        u=np.array([0,0,0,.001,-.002,.04]); EA=200e9*np.pi*.002**2/4
        result=wire_response(a,b,u[:3],u[3:],EA,L0)
        d=np.array([.1,.2,-.3,-.4,.5,.6]); d/=np.linalg.norm(d); e=1e-7
        plus=wire_response(a,b,(u+e*d)[:3],(u+e*d)[3:],EA,L0)
        minus=wire_response(a,b,(u-e*d)[:3],(u-e*d)[3:],EA,L0)
        np.testing.assert_allclose((plus[1]-minus[1])/(2*e),result[2]@d,rtol=1e-5,atol=1e-3)
        self.assertAlmostEqual((plus[0]-minus[0])/(2*e),result[1]@d,places=4)

    def test_timoshenko_tip_compliance(self):
        L,EI,S=2.,100.,2000.
        K=bending_matrix(L,EI,S)
        u=np.linalg.solve(K[2:,2:],np.array([1.,0.]))
        self.assertAlmostEqual(u[0],L**3/(3*EI)+L/S,places=12)

    def test_wire_slack(self):
        a=np.zeros(3); b=np.array([0.,1.,0.])
        result=wire_response(a,b,np.zeros(3),np.array([0.,-.01,0.]),1000.,1.)
        self.assertEqual(result[4],0.)
        np.testing.assert_array_equal(result[2],np.zeros((6,6)))


if __name__=='__main__': unittest.main()
