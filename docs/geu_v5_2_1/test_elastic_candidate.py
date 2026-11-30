import unittest

import numpy as np

from elastic_candidate import E_DESIGN, stiffness, torque_envelope
from geu_v5.physics import chain_frames, gravity_torques


class ElasticCandidateTests(unittest.TestCase):
    def setUp(self):
        self.chain = {"before": np.tile(np.eye(4), (6,1,1)), "after": np.tile(np.eye(4), (6,1,1)),
                      "axes": np.eye(3)[[0,1,2,1,0,2]], "flange": np.eye(4)}
        self.chain["after"][:,0,3] = np.arange(6,0,-1)/10
        self.mass = np.arange(1.,7.)
        self.com = np.tile([.13,.03,-.1], (6,1))

    def test_joint_bound(self):
        c = self.chain
        q = np.random.default_rng(451).uniform(-np.pi,np.pi,(300,6))
        b,a,o = chain_frames(q,c["before"],c["axes"],c["after"])
        offset = np.array([.02,-.07,.05])
        limit = torque_envelope(c,self.mass,self.com,3.,np.linalg.norm(offset))
        tau = gravity_torques(b,a,o,self.mass,self.com,b[:,-1]@c["flange"],
                              np.array(3.),offset,np.array([0,0,-9.81]))
        self.assertTrue(np.all(np.abs(tau)<=limit*(1+1e-12)))

    def test_positive_correlated_stiffness(self):
        bound = np.arange(1.,7.)
        rng = np.random.default_rng(5221)
        draws = np.array([stiffness(bound,rng) for _ in range(6000)])
        normalized = draws/bound*.001
        self.assertTrue(np.all((normalized<=1.4) & (normalized>=1/1.4)))
        a,b = (E_DESIGN[k] for k in ("installation_common_log_half_width","joint_log_half_width"))
        target = a*a/(a*a+b*b)
        partial = np.triu_indices(6,1)
        np.testing.assert_allclose(np.corrcoef(np.log(normalized).T)[partial],target,atol=.025)

    def test_invalid_mass_and_bounds(self):
        bad = self.com.copy()
        bad[1,2] = np.nan
        with self.assertRaises(ValueError):
            torque_envelope(self.chain,self.mass,bad,2.,.1)
        for invalid in (np.ones(5),np.zeros(6),np.full(6,np.inf)):
            with self.assertRaises(ValueError):
                stiffness(invalid,np.random.default_rng(0))


if __name__=="__main__":
    unittest.main()

