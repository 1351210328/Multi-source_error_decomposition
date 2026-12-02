import copy
import unittest
import numpy as np

from geometry import (DOCS, LENGTH, physical_scales, sample_z, perturb_scaled,
                      geometry_scales, TRUNCATION, TRUNC_STD)
from geometry_audit import finite_difference, joint_draws
from representatives import load_representatives
from asset_catalog import compile_chain


class GeometryCandidates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frozen = load_representatives(DOCS/"geu_v5"/"split_manifest.json",DOCS/"geu_v5"/"evidence"/"usd_snapshot.json.gz")
        cls.models = {m["label"]:m for _,m in frozen}
        cls.chain = compile_chain(cls.models["UR5e"])

    def test_dimension_and_all_79_representatives(self):
        self.assertEqual(len(self.models),79)
        self.assertEqual(int(LENGTH.sum()),15)
        seed = np.random.SeedSequence([521,11,1])
        z = sample_z(seed)
        scales = np.stack([physical_scales(compile_chain(m)) for m in self.models.values()])
        np.testing.assert_array_equal(scales[:,~LENGTH], np.full((79,15),1e-4))
        self.assertTrue(np.all(np.ptp(scales[:,LENGTH],axis=0)>0))
        np.testing.assert_allclose((scales*z)/scales,np.broadcast_to(z,scales.shape),rtol=1e-15,atol=0)
        np.testing.assert_array_equal(z,sample_z(seed))
        self.assertFalse(np.array_equal(z,sample_z([521,11,2])))

    def test_uniform_scaling_applies_only_to_length(self):
        c = copy.deepcopy(self.chain)
        c["origins"] *= 2
        c["zero_flange"][:3,3] *= 2
        a,b = physical_scales(self.chain),physical_scales(c)
        np.testing.assert_allclose(b[LENGTH],2*a[LENGTH])
        np.testing.assert_array_equal(b[~LENGTH],a[~LENGTH])

    def test_zero_spacing_has_an_explicit_fallback(self):
        c = copy.deepcopy(self.chain)
        c["origins"][:] = 0
        c["zero_flange"][:3,3] = [0,0,1.]
        gauge = geometry_scales(c)
        self.assertIn("sum(d)",gauge["source"][0])
        np.testing.assert_allclose(gauge["local_m"],np.ones(7))

    def test_invalid_scales_raw_input_and_oversized_draws_are_rejected(self):
        for alpha,beta in [(0,1e-4),(.1,1e-4),(np.nan,1e-4),(3e-4,np.inf),(3e-4,1e-2)]:
            with self.assertRaises(ValueError):
                physical_scales(self.chain,alpha,beta)
        for val in [TRUNCATION/TRUNC_STD + .001,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                perturb_scaled(self.chain,np.full(30,val))
        c = copy.deepcopy(self.chain)
        c["origins"][:] = 0
        c["zero_flange"][:3,3] = 0
        with self.assertRaises(ValueError):
            geometry_scales(c)
        c["origins"][0,0] = np.nan
        with self.assertRaises(ValueError):
            geometry_scales(c)
        c = copy.deepcopy(self.chain)
        c["axes"][0] = [0,0,-1]
        with self.assertRaises(ValueError):
            perturb_scaled(c,np.zeros(30))

    def test_analytic_adjoint_all_30_and_raw_twelve_directions(self):
        for model in ("UR5e","M-710iC/50","R-2000iC/165F"):
            m = self.models[model]
            err,rank,relative = finite_difference(compile_chain(m),joint_draws(m,4))
            self.assertLess(err[0],2e-7)
            self.assertLess(err[1],2e-9)
            self.assertEqual(rank,30)
            self.assertLess(relative,1e-7)

