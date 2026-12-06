"""Physical stacking, circular clearance and overlap stiffness invariants."""
import copy
import json
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wing_structure import ROOT,Tube
from wing_drag_truss import make_model
from wing_frame_3d import create_model
from parallel_wing_geometry import (place_sections,locate_rear_spine,signed_clearances,
    prepare_sections,physical_section,rotation,tube_radius)
from optimize_parallel_wing import monotone


class ParallelGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old=json.loads((ROOT/'results/wing_design/20m_3deg_washout/wing.json').read_text())
        cls.structure=json.loads((ROOT/'results/wing_structure/50mm_dual_wire_5m_7p5m/structure.json').read_text())
        base=make_model(old,cls.structure,2,1.5);new=copy.deepcopy(old)
        for s,c in zip(new['sections'],monotone([s['chord_m'] for s in new['sections']])):s['chord_m']=float(c)
        cls.wing=place_sections(new,base['geometry_samples_m'],base['front_fraction'])
        cls.wing['spine_geometry']=locate_rear_spine(cls.wing,samples=161)
        cls.wing['cruise']=old['cruise'];cls.model=create_model(cls.wing,cls.structure,subdivisions=1)

    def test_signed_polyline_distance(self):
        p=np.array([[[-.1,-.05],[.1,-.05],[.1,.05],[-.1,.05]]])
        for poly in [p,p[:,::-1]]:
            self.assertAlmostEqual(signed_clearances(poly,[0,0])[0],.05)
            self.assertAlmostEqual(signed_clearances(poly,[.12,0])[0],-.02)

    def test_chord_projection(self):
        c=monotone([.7,.8,.6,.65,.5]);self.assertTrue(np.all(np.diff(c)<=0))
        np.testing.assert_allclose(c,[.8,.8,.65,.65,.5])

    def test_clearance_jacobian_matches_independent_difference(self):
        p=np.array([[[-.1,-.05],[.1,-.05],[.1,.05],[-.1,.05]]])
        for point in [[.02,.01],[.12,.01],[.14,.08]]:
            q=np.array(point);_,jac=signed_clearances(p,q,True);numeric=[]
            for direction in np.eye(2):
                numeric.append((signed_clearances(p,q+direction*1e-7)[0]-signed_clearances(p,q-direction*1e-7)[0])/2e-7)
            np.testing.assert_allclose(jac[0],numeric,atol=1e-8)

    def test_both_spines_are_straight_and_parallel(self):
        for rail in ['front','rear']:
            p=self.model['xyz'][self.model[rail]]
            np.testing.assert_allclose(np.ptp(p[:,[0,2]],axis=0),0.,atol=1e-13)

    def test_dense_rear_skin_clearance(self):
        y,p=prepare_sections(self.wing,501,401);g=self.wing['spine_geometry']
        skin=signed_clearances(p,g['rear_center_xz_m'])-np.array([tube_radius(g['rear_tubes'],r) for r in y])
        self.assertGreaterEqual(float(min(skin)),.002)

    def test_aero_structural_profile_placement_agrees(self):
        y=float(self.model['y'][7]);p=self.model['profile'] if 'profile' in self.model else None
        # C/5 to local front-centre conversion used by the structural solver.
        from wing_structure import section_polygon
        poly,c,beta,_=section_polygon(self.wing,y)
        offsets=np.array([np.interp(y/10,[s['span_fraction'] for s in self.wing['sections']],[s['offset_xz_m'][k] for s in self.wing['sections']]) for k in [0,1]])
        center=np.array([.2,0])-offsets@rotation(beta)/c
        structural=(poly-center)*c@rotation(beta+self.wing['cruise']['aircraft_incidence_deg']).T
        aerodynamic=physical_section(self.wing,y,401)@rotation(self.wing['cruise']['aircraft_incidence_deg']).T
        np.testing.assert_allclose(structural,aerodynamic,atol=1e-13)

    def test_rear_overlap_mass_and_single_tube_stiffness(self):
        expected=sum(2*t['length_m']*np.pi*(t['od_m']**2-t['id_m']**2)/4*1500 for t in self.wing['spine_geometry']['rear_tubes'])
        actual=next(r['mass_kg'] for r in self.model['mass'] if r['component'].startswith('Rear'))
        self.assertAlmostEqual(actual,expected,places=10)
        for beam in self.model['beams']:
            if beam['kind']!='rear':continue
            y=float(np.mean(self.model['xyz'][list(beam['nodes']),1]))
            od,inner=(.020,.019) if y<9.06 else (.015,.014)
            expected_I=Tube('test',0,1,od,inner).I
            self.assertAlmostEqual(beam['k'][3,3]*beam['length']/(2*3.5e9)/expected_I,1.,places=10)


if __name__=='__main__':unittest.main()
