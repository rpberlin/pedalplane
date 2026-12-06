"""Independent rotating-beam and mass-property limits for overnight screening."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from propeller_structure import section_integrals,solve_beam,MomentLibrary,aerodynamic_cells,ROOT


class PropStructureTests(unittest.TestCase):
    def test_rectangle_area_and_inertia_under_both_orientations(self):
        p=np.array([[-2.,-1.],[2.,-1.],[2.,1.],[-2.,1.]])
        for polygon in [p,p[::-1]]:
            a,f,xx,zz,xz=section_integrals(polygon)
            self.assertAlmostEqual(a,8.); np.testing.assert_allclose(f,0.)
            self.assertAlmostEqual(xx,32/3);self.assertAlmostEqual(zz,8/3);self.assertAlmostEqual(xz,0.)

    def test_stopped_cantilever_tip_force(self):
        nodes=np.linspace(0,1.5,31); f=np.zeros((len(nodes)*2,1)); f[-2]=7.
        u,_=solve_beam(nodes,90.,np.zeros(len(nodes)-1),np.zeros(len(nodes)),0.,f)
        self.assertAlmostEqual(u[-2,0],7*1.5**3/(3*90),places=8)

    def test_centrifugal_tension_stiffens_bending(self):
        nodes=np.linspace(0,1.5,61); f=np.zeros((len(nodes)*2,1)); f[-2]=7.
        tension=120.; ei=90.; length=1.5
        u,_=solve_beam(nodes,ei,np.full(len(nodes)-1,tension),np.zeros(len(nodes)),0.,f)
        k=np.sqrt(tension/ei); expected=7/tension*(length-np.tanh(k*length)/k)
        self.assertAlmostEqual(u[-2,0],expected,places=7)

    def test_spin_softening_has_correct_sign(self):
        nodes=np.linspace(0,1.,21); f=np.zeros((len(nodes)*2,1));f[-2]=1.
        masses=np.full(len(nodes),.01)
        stopped,_=solve_beam(nodes,100.,np.zeros(len(nodes)-1),masses,5.,f)
        rotating,_=solve_beam(nodes,100.,np.zeros(len(nodes)-1),masses,5.,f,True)
        self.assertGreater(rotating[-2,0],stopped[-2,0])

    def test_qprop_thrust_and_torque_integrals(self):
        best=json.loads((ROOT/'results/propeller_optimizer/example/optimization.json').read_text())['best']
        result=aerodynamic_cells(best,MomentLibrary(ROOT/'results/propeller_optimizer/dae_library.json'))
        self.assertLess(abs(result['reconstructed_thrust_N']/best['thrust_N']-1),.005)
        self.assertLess(abs(result['reconstructed_torque_Nm']/best['torque_Nm']-1),.005)


if __name__=='__main__':unittest.main()
