"""Verify and render the downloaded, bounded server evidence."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output", "code"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = load(args.baseline / "acceptance.json")
    results = args.candidate / "validation"
    supplemental = args.candidate / "supplemental"
    test = load(supplemental / "acceptance.json")
    original = load(results / "acceptance.json")
    assert original["protocol_sha256"] == test["protocol_sha256"]
    protocol_file = args.candidate / "generation_parameter_protocol_preflight.json"
    config = load(protocol_file)
    p = config["parameters"]
    assert test["protocol_sha256"] == sha(protocol_file)
    assert test["generator_sha256"] == sha(args.code / "production_generator.py")
    expected = {name: digest for digest, name in
                (line.split(maxsplit=1) for line in (args.candidate / "INPUTS.sha256").read_text().splitlines())}
    for name in ("production_generator.py", "production_acceptance.py", "refit_preflight_r.py"):
        assert sha(args.code / name) == expected["docs/geu_v5_3_2/" + name]
    expected_supplemental = (args.candidate / "supplemental_input.sha256").read_text().split()[0]
    assert sha(args.code / "production_additional.py") == expected_supplemental
    assert config["full_generation_authorized"] is False and test["production_started"] is False
    receipts_file = supplemental / "diagnostic_receipts.json"
    receipts = load(receipts_file)
    baseline_receipts = load(args.baseline / "diagnostic_receipts.json")
    baseline_keys = {(r["request"]["fk_signature"], r["request"]["slot"]) for r in baseline_receipts}
    keys = {(r["request"]["fk_signature"], r["request"]["slot"]) for r in receipts}
    assert len(keys) == len(receipts) and not keys & baseline_keys
    assert set(row["slot"] for row in test["ur5"]["per_installation"]).isdisjoint(
        row["slot"] for row in baseline["ur5"]["per_installation"])
    by_model = defaultdict(list)
    for row in receipts:
        req = row["request"]
        assert req["role"] == "diagnostic" and req["slot"] >= 200 and row["observations"] == 7200
        assert req["protocol_sha256"] == test["protocol_sha256"]
        assert req["manifest_sha256"] == test["manifest_sha256"]
        assert req["generator_sha256"] == test["generator_sha256"]
        assert row["sample"]["counts"] == {"global": 200, "local": 100, "boundary": 25,
                                            "high_torque": 25, "inverse": 50}
        assert row["static"]["status"] == "PASS"
        by_model[req["model"]].append([row["energy_mm2"][key] for key in ("G", "E", "R")])
    assert len(receipts) == test["installs"] and test["observations"] == len(receipts) * 7200
    assert set(by_model) == set(test["models"]) <= p["r_covariance_by_model"].keys()
    for name, data in by_model.items():
        average = np.mean(data, axis=0)
        result = test["models"][name]
        np.testing.assert_allclose(average / average.sum(), [result[k] for k in ("G", "E", "R")])
    for key in ("G", "E", "R"):
        assert np.isclose(test["shares"][key], np.mean([m[key] for m in test["models"].values()]))
    with (args.output / "production_model_source_ratios.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "diagnostic_installations", "G_share", "E_share", "R_share",
                         "R_CI95_low", "R_CI95_high", "R_rms_mm", "mean_G_mm2", "mean_E_mm2", "mean_R_mm2"])
        for name, m in sorted(test["models"].items()):
            writer.writerow([name, m["installations"], m["G"], m["E"], m["R"],
                             *m["R_interval"], m["R_rms_mm"], *m["energy_mm2"]])

    ur5 = test["ur5"]
    with (args.output / "production_ur5_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "real_mm", "light_0.5kg_mm", "medium_1.25kg_mm",
                         "upper_2.5kg_mm", "primary_equal_medium_upper_mm", "primary_relative_error"])
        for key, val in ur5["target_mm"].items():
            writer.writerow([key, val, *(group[key] for group in ur5["scenarios_mm"].values()),
                             ur5["primary_relative_error"][key]])

    for src, dest in ((supplemental / "acceptance.json", "production_preflight_report.json"),
                      (results / "acceptance.json", "production_preflight_primary.json"),
                      (args.candidate / "supplemental_input.sha256", "production_supplemental_input.sha256"),
                      (args.baseline / "acceptance.json", "production_preflight_baseline.json"),
                      (results / "parameter_mapping.csv", "production_parameter_mapping.csv"),
                      (args.candidate / "INPUTS.sha256", "production_server_inputs.sha256")):
        (args.output / dest).write_bytes(src.read_bytes())
    with (args.output / "production_receipts.json.gz").open("wb") as stream:
        stream.write(gzip.compress(receipts_file.read_bytes(), mtime=0))
    print(f"Verified {len(receipts)} distinct install receipts, input hashes and source ratios")


if __name__ == "__main__":
    main()
