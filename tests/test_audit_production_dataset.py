"""Offline temporary receipt fixtures; no physics generation, SSH or production datasets."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_production_dataset import (aggregate_sources, compare_inventory, completion_status, check_receipt,
                                      check_deployment, sha256, load_generator, ordered_audit_results)


def record(model, g, e, r, observations=7200):
    return dict(model=model, observations=observations, energy_mm2=dict(G=g, E=e, R=r))


class ProductionAuditTests(unittest.TestCase):
    def test_distinct_ratio_estimands_and_fixed_bootstrap(self):
        # Unequal installation energies and model sample counts distinguish all
        # three required estimands. A mean of installation ratios is incorrect.
        rows = [record("A", 9, 0, 1), record("A", 1, 0, 1), record("B", 1, 2, 1)]
        result = aggregate_sources(rows, bootstrap=500, seed=9)
        self.assertAlmostEqual(result["models"]["A"]["ratios"]["R"], 1 / 6)
        self.assertAlmostEqual(result["equal_model_ratios"]["R"], (1 / 6 + 1 / 4) / 2)
        self.assertAlmostEqual(result["observation_pooled_ratios"]["R"], 3 / 16)
        self.assertAlmostEqual(result["mean_installation_ratios"]["R"], (.1 + .5 + .25) / 3)
        self.assertEqual(result, aggregate_sources(list(reversed(rows)), bootstrap=500, seed=9))
        self.assertIsNone(result["models"]["B"]["R_bootstrap_95pct"])

    def test_inconsistent_observation_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "7200"):
            aggregate_sources([record("UR5", 2, 5, 2, observations=2400)])

    def test_missing_or_unexpected_installations_cannot_pass(self):
        inventory = compare_inventory(["fk.0", "fk.1"], ["fk.0", "different.1"])
        self.assertEqual(inventory, dict(missing=["fk.1"], extra=["different.1"]))
        self.assertEqual(completion_status(quick=False, expected_count=2, valid_count=2,
                                          failures=[], observed=14400, expected_observed=14400,
                                          **inventory), "FAIL")

    def test_quick_never_claims_final_pass_and_counts_must_close(self):
        inputs = dict(expected_count=2, valid_count=2, missing=[], extra=[], failures=[],
                      observed=14400, expected_observed=14400)
        self.assertEqual(completion_status(quick=True, **inputs), "PROGRESS_ONLY")
        self.assertEqual(completion_status(quick=False, **inputs), "PASS")
        inputs["observed"] = 7200
        self.assertEqual(completion_status(quick=False, **inputs), "FAIL")

    def test_receipt_count_and_provenance_must_match(self):
        request = dict(model="fixture", slot=0, seeds=dict(q=1, R=2, episode=3))
        parameters = dict(alpha=.00061875, beta_rad=.000225, dref_rad=.002065)
        covariance = [[int(i == j) * .01 for j in range(6)] for i in range(6)]
        length = [.3, .36, .42, .48, .54, .6]
        quotas = dict(global_=400)
        receipt = dict(request=request, observations=7200,
                       shards={name: "0" * 64 for name in ("observations.npz", "truth.npz", "episodes.npz")},
                       sample=dict(complete=True, counts=quotas), energy_mm2=dict(G=2, E=5, R=2),
                       G=[0.] * 30, R_covariance=covariance, R_length=length, bytes=100,
                       static=dict(status="PASS", legal_all_states=True, **parameters,
                                   k_nm_rad=[1e4] * 6, dmax_per_joint_rad=[.001] * 6,
                                   tangent_scaled_min=.9, equilibrium_residual_max_rad=1e-12,
                                   closure_max_mm_or_rad=1e-12))
        check_receipt(receipt, request, parameters, covariance, length, quotas, 7200)
        bad_count = copy.deepcopy(receipt)
        bad_count["observations"] = 2400
        with self.assertRaisesRegex(ValueError, "observation count"):
            check_receipt(bad_count, request, parameters, covariance, length, quotas, 7200)
        wrong_seed = copy.deepcopy(receipt)
        wrong_seed["request"]["seeds"]["R"] += 1
        with self.assertRaisesRegex(ValueError, "request differs"):
            check_receipt(wrong_seed, request, parameters, covariance, length, quotas, 7200)

    def test_actual_release_commit_and_hashes_are_required(self):
        with tempfile.TemporaryDirectory(prefix="ger-audit-release-") as temporary:
            root = Path(temporary).resolve()
            code = root / "fixture.py"
            code.write_text("value = 1\n", encoding="utf-8")
            _, errors = check_deployment(root, "a" * 40, [code])
            self.assertTrue(errors)
            manifest = dict(commit="a" * 40, files=[dict(path="fixture.py", sha256=sha256(code))])
            (root / "DEPLOYMENT_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
            _, errors = check_deployment(root, "a" * 40, [code])
            self.assertEqual(errors, [])
            _, errors = check_deployment(root, "b" * 40, [code])
            self.assertTrue(any("commit differs" in error for error in errors))
            code.write_text("value = 2\n", encoding="utf-8")
            _, errors = check_deployment(root, "a" * 40, [code])
            self.assertTrue(any("checksum mismatch" in error for error in errors))

    def test_serial_and_process_workers_keep_order_errors_and_source_statistics(self):
        # Exercise real Runtime initialization and process IPC with tiny receipt
        # fixtures. This test deliberately creates no NPZ or physical simulation;
        # full NPZ/episode readback remains exercised on the server dataset.
        root = Path(__file__).resolve().parents[1]
        protocol, manifest = root / "configs/generation_parameter_protocol.json", root / "configs/split_manifest_v531.json"
        generator = load_generator(root)
        runtime = generator.Runtime(root, protocol, manifest)
        from geu_v5.sampling import QUOTAS
        model = next(iter(runtime.assets))
        group = runtime.assets[model][0]
        field = runtime.spec(model)
        jobs = []
        with tempfile.TemporaryDirectory(prefix="ger-audit-process-") as temporary:
            dataset = Path(temporary)
            for slot in range(3):
                request = dict(model=model, fk_signature=group["signature"], structure=group["structure"], slot=slot,
                               role=runtime.slots[model][slot], protocol_sha256=runtime.protocol_hash,
                               manifest_sha256=runtime.manifest_hash, generator_sha256=runtime.version_hash,
                               seeds={purpose: generator.installation_seed("production", group["signature"], slot, purpose)
                                      for purpose in ("q", "R", "episode")})
                key = f"{group['signature']}.{slot}"
                (dataset / key).mkdir()
                receipt = dict(request=request, observations=7200 if slot != 1 else 2400,
                               shards={name: "0" * 64 for name in ("observations.npz", "truth.npz", "episodes.npz")},
                               sample=dict(complete=True, counts=QUOTAS), energy_mm2=dict(G=2 + slot, E=5, R=2),
                               G=[0.] * 30, R_covariance=field.covariance, R_length=list(field.length), bytes=100,
                               static=dict(status="PASS", legal_all_states=True,
                                           **{key: runtime.p[key] for key in ("alpha", "beta_rad", "dref_rad")},
                                           k_nm_rad=[1e4] * 6, dmax_per_joint_rad=[.001] * 6,
                                           tangent_scaled_min=.9, equilibrium_residual_max_rad=1e-12,
                                           closure_max_mm_or_rad=1e-12))
                (dataset / key / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
                jobs.append((key, request))
            initargs = (root, protocol, manifest, dataset, True)
            serial = list(ordered_audit_results(jobs, initargs, 1))
            parallel = list(ordered_audit_results(jobs, initargs, 2))
            self.assertEqual(serial, parallel)
            self.assertEqual([row["entry"]["slot"] for row in parallel], [0, 1, 2])
            self.assertEqual([row["entry"]["status"] for row in parallel], ["RECEIPT_ONLY", "FAIL", "RECEIPT_ONLY"])
            self.assertEqual(aggregate_sources([row["record"] for row in serial if row["record"]]),
                             aggregate_sources([row["record"] for row in parallel if row["record"]]))


if __name__ == "__main__":
    unittest.main()
