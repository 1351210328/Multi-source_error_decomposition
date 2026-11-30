"""Regression cases for the active same-field protocol and kernel validation."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from field_audit import modes_for, periodic_checks
from field_sampling import canonical_rows, sample as corrected_sample
from observations import CATEGORIES
from same_field import Installation
from r_candidate import candidate_field
from random_field import coordinates, kernel_matrix, sample
from geu_v5.tasks import BUDGETS


class SameFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = np.random.default_rng(521).uniform(-.99,.99,(400,6))
        cls.window = np.tile([-1.,1.],(6,1))
        cls.modes = ("finite",)*6
        cls.kw = dict(global_seed=521,representative="unit-test",slot=0)
        nominal = np.broadcast_to(np.eye(4),(400,6,4,4))
        ge = np.zeros((400,6,6))
        with patch("same_field.sample", wraps=sample) as calls:
            cls.install=Installation(cls.q,cls.window,cls.modes,set(),nominal,ge,ge,
                                     candidate_field(),identity=cls.kw)
            cls.draw_calls=calls.call_count
            cls.episodes=list(cls.install.episodes(732))
            assert calls.call_count == cls.draw_calls

    def test_one_draw_before_both_folds_and_exact_shared_addresses(self):
        self.assertEqual(self.draw_calls,1)
        stochastic=self.install.truth["R"]
        np.testing.assert_array_equal(self.install.truth["total"],
            np.broadcast_to(stochastic[:,None],(400,6,3,6)))
        self.assertFalse(np.array_equal(stochastic[:,0],stochastic[:,1]))

    def test_nested_cost_and_query_field_id_sets(self):
        self.assertEqual(len(self.episodes),78)
        for fold in range(2):
            for reps in (1,2,3):
                stack=[ep for ep in self.episodes if (ep.fold,ep.repeats)==(fold,reps)]
                self.assertEqual(tuple(ep.budget for ep in stack),BUDGETS)
                for i,e in enumerate(stack):
                    self.assertEqual(len(set(e.support)),e.budget)
                    self.assertEqual({x[2] for x in e.support},{x[2] for x in e.query})
                    self.assertFalse({x[0] for x in e.support}&{x[0] for x in e.query})
                    self.assertEqual(len({x[:2] for x in e.support}),(e.budget+reps-1)//reps)
                    self.assertEqual(e.query,stack[0].query)
                    if i:
                        prev=stack[i-1].support
                        self.assertEqual(prev,e.support[:len(prev)])

    def test_render_keeps_local_correspondence_and_drops_private_bank(self):
        e=self.episodes[-1]
        vis={c:c=="nominal_geometry" for c in CATEGORIES}
        def context(i,l):
            return dict(nominal_tcp=1,nominal_chain=2,nominal_flange=3,
                        query_field_seed="private",R="private",latent="private",truth="private")
        for refs,support in ((e.query,False),(e.support,True)):
            blob=self.install.render(refs[:11],vis,support=support,context=context)
            self.assertNotIn(b"private",blob)
            rows=json.loads(blob)["rows"]
            self.assertTrue(all(("obs_xyz_mm" in row)==support for row in rows))
            self.assertEqual([r["episode_sweep"] for r in rows],[k for _,_,k in refs[:11]])

    def test_reported_periodic_equivalence_all_axes(self):
        for metric in periodic_checks():
            self.assertEqual(metric["unique_of_4"],2)
            self.assertTrue(metric["periodic_equivalent"] and metric["duplicate_bit_equal"])
            self.assertAlmostEqual(metric["seam_correlation"],metric["theory"],places=12)

    def test_unbounded_is_not_evidence_of_periodicity(self):
        w=np.array([[-np.pi,np.pi],[-2*np.pi,2*np.pi],[-np.inf,np.inf]]*2)
        self.assertEqual(modes_for(w),("finite","multi_turn","unresolved")*2)
        with self.assertRaises(ValueError):
            coordinates(np.zeros((1,6)),w,modes_for(w))

    def test_turn_roundoff_multi_axis_order_and_finite_exclusion(self):
        x=.6218635415489651
        modes=("periodic","periodic")+("multi_turn",)*4
        bounds=np.tile([-2*np.pi,2*np.pi],(6,1))
        q=np.zeros((5,6))
        q[:,0]=[x,x+2*np.pi,x-2*np.pi,x+2*np.pi,x+1e-12]
        q[:,1]=[-.71,-.71-2*np.pi,-.71+4*np.pi,-.71,-.71]
        q[3,2]=2*np.pi
        canon=canonical_rows(q,bounds,modes)
        np.testing.assert_array_equal(canon[:3],np.repeat(canon[:1],3,axis=0))
        self.assertEqual(len(np.unique(canon,axis=0)),3)
        np.testing.assert_array_equal(canon[::-1],canonical_rows(q[::-1],bounds,modes))
        field=corrected_sample(q,bounds,modes,candidate_field(),**self.kw)
        np.testing.assert_array_equal(field[:3],np.repeat(field[:1],3,axis=0))
        np.testing.assert_array_equal(field[::-1],corrected_sample(q[::-1],bounds,modes,candidate_field(),**self.kw))

    def test_no_transitive_gluing_of_distinct_points_in_same_turn(self):
        modes=("periodic",)+("finite",)*5
        q=np.zeros((3,6))
        q[:,0]=[1.,1.+2*np.pi,np.nextafter(1.,2.)]
        c=canonical_rows(q,self.window,modes)
        self.assertEqual(c[0,0],c[1,0])
        self.assertNotEqual(c[0,0],c[2,0])

    def test_expected_joint_distance_all_six(self):
        u=np.array([[.1]*6,[.15,.2,.25,.3,.35,.4]])
        spec=candidate_field()
        r=np.sqrt(3*np.sum(((u[1]-u[0])/np.array(spec.length))**2))
        self.assertAlmostEqual(kernel_matrix(u,self.modes,spec)[0,1],(1+r)*np.exp(-r),places=14)

