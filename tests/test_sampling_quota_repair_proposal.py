"""仅针对采样配额修复提案的合成控制流测试：不调用真实机器人模型、静力学求解器、高斯过程或服务器任务。"""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sampling_quota_repair_proposal import isolated_generate, proposal_diff


def synthetic_fk(chain, q):
    # 有意简化的数值测试夹具：前 3 个坐标确定空间点位置，
    # 后 3 个坐标提供合成逆解分支标识，并非真实机器人物理模型。
    q = np.asarray(q)
    pose = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    pose[..., :3, 3] = q[..., :3]
    return pose, None, None


def synthetic_inverse(chain, lower, upper, target, guess):
    other = np.r_[target[:3, 3], -guess[3:]]
    return other, np.zeros(6)


class RejectFirstScalarCandidates:
    """显式声明的确定性前序候选拒绝测试夹具，并非真实物理可行性检验。"""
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
        # 即便在触发配额修复的分支下，全局随机种子、候选池与锚点序列仍保持完全不变。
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
