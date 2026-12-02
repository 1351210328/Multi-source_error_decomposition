import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "docs" / p) for p in ("geu_v5_3_2", "geu_v5_2")]
from production_generator import bind_output
from random_field import Field, sample


class RepeatShared(unittest.TestCase):
    def test_coupled_draws(self):
        q = np.random.default_rng(7).uniform(size=(16, 6))
        spec = Field("matern32", (.3,) * 6, tuple(map(tuple, np.eye(6))))
        def draw(rho, slot=1):
            return sample(q, np.tile([0, 1], (6, 1)), ["finite"] * 6,
                          replace(spec, repeat_shared_fraction=rho),
                          global_seed=13, representative="fixture", slot=slot)
        independent, shared = draw(0), draw(1)
        np.testing.assert_array_equal(shared[:, 0], shared[:, 1])
        np.testing.assert_array_equal(shared[:, 0], shared[:, 2])
        np.testing.assert_array_equal(draw(.3), np.sqrt(.3)*shared + np.sqrt(.7)*independent)
        self.assertFalse(np.array_equal(shared, draw(1, 2)))
        for invalid in (-.1, 1.1, float("nan"), float("inf"), "0.3", True):
            with self.assertRaises(ValueError):
                draw(invalid)

    def test_directory_resume(self):
        old = SimpleNamespace(protocol_hash="old", manifest_hash="manifest",
                              version_hash="generator", sampler_hash="sampler")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            bind_output(old, folder)
            bind_output(old, folder)
            old.protocol_hash = "changed"
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                bind_output(old, folder)
            self.assertEqual(json.loads((folder / "generation_fingerprint.json").read_bytes())
                             ["protocol_sha256"], "old")


if __name__ == "__main__":
    unittest.main()
