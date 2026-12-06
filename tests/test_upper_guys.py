"""Load separation and reference prestress equilibrium checks."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from optimize_upper_guys import make,WING
from wing_frame_3d import wire_response

class UpperGuyTests(unittest.TestCase):
    def test_ground_removes_aerodynamic_lift_retains_same_mass(self):
        g,area,_=make(ground=True,mesh=.5);c,_,_=make(ground=False,mesh=.5)
        # Crossflow drag has zero z component on the front wires, but a tiny
        # vertical component on rear guys; subtract that explicitly.
        from guy_wire_aerodynamics import crossflow_drag
        wire_z=0.
        for w in c['wires']:
            if 'guy' in w['kind']:
                v=c['xyz'][w['nodes'][1]]-w['anchor'];a=crossflow_drag(WING['cruise']['speed_m_s'],w['diameter'],np.linalg.norm(v),v)
                wire_z+=a['force_each_N'][2]/2
        self.assertAlmostEqual((c['force']-g['force'])[2::6].sum()-wire_z,WING['cruise']['lift_N']/2,places=7)
        self.assertEqual(g['mass'],c['mass'])
        self.assertTrue(29<area<32)
    def test_reference_upper_lower_preloads_balance_vertical_and_moment(self):
        m,_,_=make([6.,6.,200.,150.],ground=True,mesh=.5)
        for spine in ['front','rear']:
            forces=[];moments=[]
            for w in m['wires']:
                if w['kind'] not in [spine+'_guy',spine+'_upper_guy']:continue
                node=w['nodes'][1];b=m['xyz'][node]
                result=wire_response(w['anchor'],b,np.zeros(3),np.zeros(3),w['EA'],w['L0'])
                f=-result[1][3:];forces.append(f[2]);moments.append(w['station']*f[2])
            self.assertAlmostEqual(sum(forces),0,places=7)
            self.assertAlmostEqual(sum(moments),0,places=7)
if __name__=='__main__':unittest.main()
