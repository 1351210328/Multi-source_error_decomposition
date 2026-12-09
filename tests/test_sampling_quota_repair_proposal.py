"""Synthetic control-flow tests only: no robot, static solver, GP or server run."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sampling_quota_repair_proposal import isolated_generate, proposal_diff


def synthetic_fk(chain, q):
    # Deliberately simplified numerical fixture: first 3 coordinates set a point,
    # the final 3 provide synthetic inverse branches. Not a robot physics model.
    q = np.asarray(q)
    pose = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    pose[..., :3, 3] = q[..., :3]
    return pose, None, None


def synthetic_inverse(chain, lower, upper, target, guess):
    other = np.r_[target[:3, 3], -guess[3:]]
    return other, np.zeros(6)


class RejectFirstScalarCandidates:
    """A declared deterministic rejection fixture, not a physical validity test."""
    def __init__(self, rejects):
        self.remaining = rejects

    def __call__(self, q):
        result = np.ones(len(q), dtype=bool)
        if len(q) == 1 and self.remaining:
            self.remaining -= 1
            result[0] = False
        return result


def run_fixture(*, proposed, local_attempt_limit=None, rejected_candidates=0):
    generate = isolated_generate(ROOT, proposed=proposed,
                                 replacements=dict(fk=synthetic_fk, inverse_solution=synthetic_inverse))
    kwargs = {} if local_attempt_limit is None else dict(local_attempt_limit=local_attempt_limit)
    return generate({}, np.tile([-np.pi, np.pi], (6, 1)), ("finite",) * 6, 532031,
                    RejectFirstScalarCandidates(rejected_candidates),
                    lambda q: np.sum(q ** 2, axis=1), **kwargs)


class SamplingRetryProposalTests(unittest.TestCase):
    def test_completed_legacy_path_unchanged_even_with_higher_cap(self):
        original = run_fixture(proposed=False)
        default = run_fixture(proposed=True)
        larger = run_fixture(proposed=True, local_attempt_limit=256)
        self.assertTrue(original.metrics["complete"])
        for candidate in (default, larger):
            np.testing.assert_array_equal(candidate.q, original.q)
            self.assertEqual(candidate.labels, original.labels)
            self.assertEqual(candidate.pairs, original.pairs)
            self.assertEqual(candidate.local_parent, original.local_parent)
            self.assertEqual(candidate.metrics, original.metrics)

    def test_fixed_attempt_cap_can_exhaust_without_a_count_bug(self):
        original = run_fixture(proposed=False, rejected_candidates=40)
        repaired = run_fixture(proposed=True, local_attempt_limit=256, rejected_candidates=40)
        self.assertLess(original.metrics["counts"]["local"], 100)
        self.assertFalse(original.metrics["complete"])
        self.assertTrue(repaired.metrics["complete"])
        self.assertEqual(repaired.metrics["counts"], {"global": 200, "local": 100, "boundary": 25,
                                                     "high_torque": 25, "inverse": 50})
        self.assertEqual(len(repaired.q), 400)
        # Global seeds/pool/anchors remain unchanged even in a repair-needed case.
        np.testing.assert_array_equal(original.q[:200], repaired.q[:200])
        self.assertTrue(set(original.local_parent.values()) <= set(repaired.local_parent.values()))
        self.assertEqual(len(set(repaired.local_parent.values())), 25)

    def test_proposal_is_only_optional_signature_and_loop_bound(self):
        patch = proposal_diff(ROOT)
        additions = [line for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
        removals = [line for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]
        self.assertEqual(len(additions), 2)
        self.assertEqual(len(removals), 2)
        self.assertIn("local_attempt_limit=32", patch)
        self.assertNotIn("production_generator.py", patch)


if __name__ == "__main__":
    unittest.main()
