"""Unified streaming G/E/R production generator for v5.3.2.

The generator is intentionally independent of model-training code. It reads a
frozen protocol and frozen manifest, imports only the retained physics modules,
and writes one installation shard plus a checkpoint and support-query index.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import qmc

SUPPORT_BUDGETS = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
LOAD_COUNT = 6
REPEAT_COUNT = 3
CONFIG_COUNT = 400
GLOBAL_SEED = 53201


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def configure_imports(source_root: Path) -> None:
    paths = [
        source_root / "docs" / "geu_v5_3_1",
        source_root / "docs" / "geu_v5_2_1",
        source_root / "docs" / "geu_v5_2",
        source_root / "docs" / "geu_v5",
    ]
    for path in reversed(paths):
        sys.path.insert(0, str(path))


@dataclass(frozen=True)
class Runtime:
    source_root: Path
    protocol_path: Path
    manifest_path: Path
    protocol: dict[str, Any]
    manifest: dict[str, Any]
    models_by_name: dict[str, tuple[dict[str, Any], dict[str, Any]]]
    stages_by_path: dict[str, dict[str, Any]]


def load_runtime(source_root: Path, protocol_path: Path, manifest_path: Path) -> Runtime:
    configure_imports(source_root)
    from field_cases import models as all_models

    protocol = load_json(protocol_path)
    params = protocol.get("parameters", {})
    required = ("alpha", "beta_rad", "dref_rad", "r_length", "r_covariance_by_model")
    missing = [key for key in required if key not in params]
    if missing:
        raise ValueError(f"protocol missing required fields: {missing}")
    if len(params["r_length"]) != 6:
        raise ValueError("r_length must contain six values")
    covariance = params["r_covariance_by_model"]
    if len(covariance) != 65:
        raise ValueError(f"expected 65 R covariance entries, got {len(covariance)}")
    manifest = load_json(manifest_path)
    active = manifest.get("models", [])
    if len(active) != 65:
        raise ValueError(f"expected 65 frozen manifest models, got {len(active)}")
    entries = {(group["signature"], model["label"]): (group, model) for group, model in all_models()}
    models_by_name = {}
    for item in active:
        key = (item["signature"], item["model"])
        if key not in entries:
            raise ValueError(f"manifest model is absent from physics registry: {key}")
        group, model = entries[key]
        if group["structure"] != item["structure"]:
            raise ValueError(f"structure signature mismatch for {item['model']}")
        models_by_name[item["model"]] = (group, model)
    stage_path = source_root / "docs" / "geu_v5_1" / "stage_mass.jsonl"
    stages = [json.loads(line) for line in stage_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return Runtime(
        source_root=source_root,
        protocol_path=protocol_path,
        manifest_path=manifest_path,
        protocol=protocol,
        manifest=manifest,
        models_by_name=models_by_name,
        stages_by_path={row["path"]: row for row in stages},
    )


def q_grid(case: Any, model_index: int, slot: int, seed: int, count: int = CONFIG_COUNT) -> np.ndarray:
    lo = np.asarray(case.limits[:, 0], dtype=float)
    hi = np.asarray(case.limits[:, 1], dtype=float)
    if count == 400:
        u = qmc.Sobol(6, scramble=True, seed=seed + 1009 * model_index + slot).random(512)
        return lo + (0.06 + 0.88 * u[:400]) * (hi - lo)
    u = qmc.Sobol(6, scramble=True, seed=seed + 1009 * model_index + slot).random(count)
    return lo + (0.06 + 0.88 * u) * (hi - lo)


def source_states(case: Any, q: np.ndarray, protocol: dict[str, Any]):
    from parameterized_cases import ge_case
    return ge_case(case, q, protocol, return_states=True)


def generate_installation(runtime: Runtime, model_index: int, model_name: str, slot: int,
                          output_dir: Path, *, seed: int, resume: bool,
                          fail_after_records: int | None = None) -> dict[str, Any]:
    from candidate_cases import setup_candidate
    from field_sampling import sample
    from geu_v5.installation import MODES
    from observations import labels
    from random_field import Field

    group, model = runtime.models_by_name[model_name]
    stage = runtime.stages_by_path[group["path"]]
    case = setup_candidate(model, group, stage, slot)
    shard = output_dir / f"{model_name.replace('/', '_')}.slot{slot:03d}.jsonl"
    checkpoint = shard.with_suffix(".checkpoint.json")
    if resume and checkpoint.exists():
        state = load_json(checkpoint)
        if state.get("status") == "complete" and shard.exists():
            return state
    partial = shard.with_suffix(".jsonl.partial")
    if not resume and partial.exists():
        partial.unlink()
    start_record = 0
    if resume and checkpoint.exists():
        start_record = int(load_json(checkpoint).get("records_written", 0))
    params = runtime.protocol["parameters"]
    item = params["r_covariance_by_model"][model_name]
    sigma = np.asarray([item["sigma_translation_mm"]] * 3 + [item["sigma_rotation_rad"]] * 3, dtype=float)
    covariance = np.diag(sigma * sigma)
    spec = Field("matern32", tuple(params["r_length"]), tuple(map(tuple, covariance)))
    q = q_grid(case, model_index, slot, seed)
    t00, g, e, diagnostics, states = source_states(case, q, runtime.protocol)
    r = sample(q, case.limits, MODES, spec, global_seed=seed, representative=case.signature, slot=slot)
    truth, poses = labels(t00, g, e, r)
    closure = float(np.max(np.abs(g[:, :, None, :] + e[:, :, None, :] + r[:, None, :, :] - truth["total"])))
    if closure > 1e-8:
        raise RuntimeError(f"G/E/R label closure failed: {closure}")
    output_dir.mkdir(parents=True, exist_ok=True)
    mode = "a" if start_record else "w"
    records_written = start_record
    with partial.open(mode, encoding="utf-8") as handle:
        for q_index in range(start_record // LOAD_COUNT // REPEAT_COUNT, CONFIG_COUNT):
            for load_index in range(LOAD_COUNT):
                for repeat in range(REPEAT_COUNT):
                    record_index = (q_index * LOAD_COUNT + load_index) * REPEAT_COUNT + repeat
                    if record_index < start_record:
                        continue
                    record = {
                        "model": model_name,
                        "fk_signature": group["signature"],
                        "structure_signature": group["structure"],
                        "partition": group["partition"],
                        "installation_slot": slot,
                        "configuration_index": q_index,
                        "load_index": load_index,
                        "repeat": repeat,
                        "q_rad": q[q_index].tolist(),
                        "G": truth["G"][q_index, load_index].tolist(),
                        "E": truth["E"][q_index, load_index].tolist(),
                        "R": truth["R"][q_index, repeat].tolist(),
                        "total": truth["total"][q_index, load_index, repeat].tolist(),
                        "pose_matrix": poses[q_index, load_index, repeat].reshape(-1).tolist(),
                    }
                    handle.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
                    records_written += 1
                    if fail_after_records is not None and records_written >= fail_after_records:
                        checkpoint.write_text(json.dumps({"status": "partial", "records_written": records_written}, indent=2), encoding="utf-8")
                        raise RuntimeError("intentional failure injection")
    partial.replace(shard)
    support = {}
    support_pool = [{"configuration_index": i // REPEAT_COUNT, "repeat": i % REPEAT_COUNT}
                    for i in range(CONFIG_COUNT * REPEAT_COUNT)]
    for budget in SUPPORT_BUDGETS:
        support[str(budget)] = {
            "support": support_pool[:budget],
            "query": support_pool[budget:],
        }
    index = {
        "model": model_name,
        "slot": slot,
        "configurations": CONFIG_COUNT,
        "loads": LOAD_COUNT,
        "repeats": REPEAT_COUNT,
        "support_budgets": support,
        "same_field_protocol": "support and query use the same complete R field per repeat",
    }
    shard.with_suffix(".support_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    state = {
        "status": "complete",
        "model": model_name,
        "slot": slot,
        "records_written": records_written,
        "sha256": sha256(shard),
        "protocol_sha256": sha256(runtime.protocol_path),
        "manifest_sha256": sha256(runtime.manifest_path),
        "seed": seed,
        "diagnostics": {"ge_closure": closure, "solver_status": diagnostics.get("status", "FAIL")},
    }
    checkpoint.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def validate_shard(path: Path) -> dict[str, Any]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = {(r["configuration_index"], r["load_index"], r["repeat"]) for r in records}
    expected = CONFIG_COUNT * LOAD_COUNT * REPEAT_COUNT
    if len(records) != expected or len(keys) != expected:
        raise ValueError(f"shard cardinality mismatch: {len(records)} != {expected}")
    by_q_repeat = {}
    for record in records:
        by_q_repeat.setdefault((record["configuration_index"], record["repeat"]), {})[record["load_index"]] = record["R"]
    for values in by_q_repeat.values():
        if len(values) != LOAD_COUNT or len({json.dumps(v) for v in values.values()}) != 1:
            raise ValueError("six-load R sharing contract failed")
    return {"records": len(records), "unique_keys": len(keys), "load_shared_R": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=GLOBAL_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--fail-after-records", type=int, default=None)
    args = parser.parse_args()
    if args.validate_only:
        result = {str(path): validate_shard(path) for path in args.output_dir.glob("*.jsonl")}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    runtime = load_runtime(args.source_root, args.protocol, args.manifest)
    names = args.models or list(runtime.models_by_name)
    jobs = [(index, name, slot) for index, name in enumerate(names) for slot in range(args.slots)]
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(generate_installation, runtime, i, name, slot, args.output_dir,
                               seed=args.seed, resume=args.resume,
                               fail_after_records=args.fail_after_records) for i, name, slot in jobs]
        for future in as_completed(futures):
            results.append(future.result())
    (args.output_dir / "run_summary.json").write_text(json.dumps({"status": "complete", "jobs": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "jobs": len(results), "records": sum(r["records_written"] for r in results)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

