"""Formal three-seed orchestration. No submission side effects at import time.

The deployment supplies idempotent trainer and scorer callbacks. A training
callback returns (monitor_panel, {artifact_path: sha256}) including the primary
checkpoint and matched shadows. Scoring receives a saved seed/epoch only.
"""
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

from src.models.ger_v0.data import ROOT, digest, json_read
from src.models.ger_v0.train import revision
from .selection import Candidate, Monitor, retain
from .training import config_hash, publish, record, versions

SEEDS = (17, 29, 43)


def verify_artifacts(files):
    if not files:
        raise ValueError("A formal run requires immutable input artifacts")
    for name, expected in files.items():
        path = Path(name)
        if not path.is_absolute() or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Unverified dependency: {name}")


def _authorize(config):
    if config.get("readiness") != "PASS" or not config.get("owner_approval", "").strip():
        raise PermissionError("Missing full-training readiness or owner approval")
    model = config["model"]
    if model not in ("B", "E", "F", "G") or model == "F" and not config.get("f_promoted"):
        raise ValueError("Not an admitted candidate")
    if tuple(config["seeds"]) != SEEDS or config["training"]["epochs"] not in (30, 60, 100):
        raise ValueError("Unexpected formal seeds or epoch cap")
    if (config["commit"] != revision()
            or config_hash(config["training"]) != config["training_sha256"]):
        raise ValueError("Changing the release or training configuration requires a new run")
    verify_artifacts(config["artifacts"])


def _event(folder, seed, epoch, kind, callback):
    """Commit one complete panel and its hash together using an immutable directory."""
    path = folder / f"{kind}_{epoch:03d}_{seed}"
    if not path.exists():
        result = callback(seed, epoch)
        panel, files = result if isinstance(result, tuple) else (result, {})
        files = {str(k): v for k, v in files.items()}
        if kind == "monitor" or files:
            verify_artifacts(files)
        keys = ("core", "models", "ids")
        if any(np.asarray(panel[k]).dtype.hasobject for k in keys):
            raise ValueError("Object arrays cannot be used as immutable panels")
        stage = folder / uuid4().hex
        stage.mkdir()
        target = stage / "scores.npz"
        publish(target, lambda stream: np.savez(stream, **{k: panel[k] for k in keys}))
        record(stage / "receipt.json", dict(seed=seed, epoch=epoch, kind=kind,
                                            sha256=digest(target), artifacts=files))
        stage.rename(path)
    receipt = json_read(path / "receipt.json")
    target = path / "scores.npz"
    if ((receipt["seed"], receipt["epoch"], receipt["kind"]) != (seed, epoch, kind)
            or digest(target) != receipt["sha256"]):
        raise ValueError("Formal event mismatch")
    if receipt["artifacts"]:
        verify_artifacts(receipt["artifacts"])
    with np.load(target, allow_pickle=False) as archive:
        return dict(archive)


def _decision(output, config, train_epoch, score_full, *, phase1=False):
    seeds = (17,) if phase1 else SEEDS
    def full(epoch):
        panels = [_event(output, seed, epoch, "full", score_full) for seed in seeds]
        return Candidate(str(epoch), epoch, panels)

    monitor = Monitor(phase1=phase1, minimum_epochs=min(15, config["training"]["epochs"]) if phase1 else 15)
    for epoch in range(1, config["training"]["epochs"] + 1):
        small = [_event(output, seed, epoch, "monitor", train_epoch) for seed in seeds]
        if monitor.observe(epoch, small) and monitor.complete(full(epoch)):
            break
    candidates = monitor.history + [full(epoch) for epoch in monitor.review()]
    if phase1 and monitor.last not in {c.epoch for c in candidates}:
        raise ValueError("Final complete V1 missing at the last trained epoch")
    decision = retain(candidates, cache=monitor.cache, budget_count=monitor.budget_count)
    kept = {}
    for key in decision["keep"]:
        kept[key] = {str(seed): json_read(output / f"monitor_{int(key):03d}_{seed}"
                                          / "receipt.json")["artifacts"] for seed in seeds}
    return dict(status="V1_COMPLETE", model=config["model"], stopped=monitor.stopped,
                last_epoch=monitor.last, seeds=list(seeds), retained_artifacts=kept,
                reviewed=monitor.review(), evaluated=sorted(c.epoch for c in candidates),
                decision=decision, final_freeze=False, test_authorized=False)


def run_formal(config, output, train_epoch, score_full, *, phase1=False):
    """Replay committed events in order on resume; never substitute a partial panel."""
    if phase1:
        from .phase1 import authorize
        authorize(config)
    else:
        _authorize(config)
    output = Path(output).resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Use an independent run directory outside the deployment")
    identity = dict(run_id=output.name, config=config, dependencies=versions())
    if output.exists():
        if json_read(output / "identity.json") != identity:
            raise ValueError("Run identity mismatch")
    else:
        output.mkdir(parents=True)
        record(output / "identity.json", identity)
        record(output / "command.json", dict(command=sys.argv))
    try:
        decision = _decision(output, config, train_epoch, score_full, phase1=phase1)
        final = output / "v1.json"
        if final.exists():
            if decision != json_read(final):
                raise ValueError("Restored Validation decision differs")
        else:
            record(final, decision)
        return decision
    except Exception as error:
        record(output / f"failed_{uuid4().hex}.json",
               dict(status="FAILED", kind=type(error).__name__, message=str(error)))
        raise


def architecture_review(candidates):
    """Keep the raw V1 front as well as the V2-protected architecture decision."""
    if not candidates or not all(c.protection for c in candidates):
        raise ValueError("V2 evidence missing")
    v1 = [Candidate(c.key, c.epoch, c.panels) for c in candidates]
    return dict(v1=retain(v1, "architecture"), v2=retain(candidates, "architecture"),
                final_freeze=False, test_authorized=False)
