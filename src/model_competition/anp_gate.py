"""Phase 3 ANP gate. Reuse matched E and require the F7 warm-up diagnostic on collapse."""
import argparse
from pathlib import Path
import sys
import traceback

import torch

from src.models.ger_v0.data import ROOT, digest, json_read
from src.models.ger_v0.train import revision
from .pilot import Pilot, endpoint, refine, screen
from .selection import f_gate
from .training import config_hash, record, versions


def matched_e(config):
    legal = [c for parent in screen("F") for overfit, inactive in
             ((False, False), (True, False), (False, True))
             for c in refine(parent, overfit, inactive)]
    if config not in legal or config["epochs"] < 3:
        raise ValueError("Expected a registered ANP refinement with a three-epoch diagnostic window")
    return dict({k: v for k, v in config.items()
                 if k not in ("latent", "kl_weight", "kl_warmup")}, model="E")


def evidence(root, config, reference=None):
    candidate, folder = endpoint(root, config)
    identity = json_read(folder.parent / "config.json")
    if identity["config"] != config or identity["seed"] != 17:
        raise ValueError("Wrong configuration or seed")
    if reference and any(identity[k] != reference[k] for k in ("inputs", "reference", "seed", "commit")):
        raise ValueError("F/E provenance mismatch")
    return candidate, folder, identity


def trajectory(folder, config):
    kl, loading = [], []
    for epoch in range(config["epochs"] - 2, config["epochs"] + 1):
        pointer = json_read(folder.parent / f"completed_{epoch:03}.json")
        path = folder.parent / pointer["path"] / "main.json"
        if digest(path) != pointer["files"]["main.json"]:
            raise ValueError("Diagnostic history hash mismatch")
        meta = json_read(path)
        if meta["epoch"] != epoch:
            raise ValueError("Unmatched diagnostic epoch")
        kl.append(meta["losses"]["kl"] / config["latent"])
        loading.append(meta["losses"]["loading_rms"])
    return kl, loading


def decide(selection, root, pilot=None):
    chosen = selection["candidate"]
    control = matched_e(chosen)
    if selection["decision"]["review"] or selection["decision"]["selected"] != [config_hash(chosen)]:
        raise ValueError("Resolve configuration tradeoffs before gating F")
    candidate, folder, identity = evidence(root, chosen)
    kl, loading = trajectory(folder, chosen)
    warmups = []
    if max(kl + loading) < .001:
        warmups = [dict(chosen, kl_warmup=value) for value in (0, 5, 10)
                   if value != chosen["kl_warmup"]]
    result = dict(status="pending", required=[control, *warmups], missing=[], comparisons=[],
                  dependencies=identity, candidate_sha256=config_hash(chosen))
    if pilot is not None and (identity["commit"] != revision()
                              or identity["inputs"] != digest(pilot.args.inputs / "receipt.json")
                              or identity["reference"] != digest(pilot.args.prepared / "reference.json")):
        raise ValueError("Cannot train unmatched controls")
    for config in result["required"]:
        path = root / config_hash(config)
        if not (path / f"completed_{config['epochs']:03}.json").exists():
            if pilot is None:
                result["missing"].append(config)
            else:
                pilot.run_trial(config, path)
    if result["missing"]:
        return result
    e, e_folder, _ = evidence(root, control, identity)
    result["e_sha256"] = digest(e_folder / "main.pt")
    for c in [chosen, *warmups]:
        if c != chosen:
            candidate, folder, _ = evidence(root, c, identity)
            kl, loading = trajectory(folder, c)
        outcome = f_gate(candidate, e, kl, loading)
        result["comparisons"].append(dict(config=c, checkpoint=digest(folder / "main.pt"),
                                          kl_per_dim=kl, loading=loading, **outcome))
    initial = result["comparisons"][0]
    # F7 is a diagnostic, not permission to cherry-pick a new candidate.
    if initial["promote"]:
        result["status"] = "promote"
    elif any(r["promote"] for r in result["comparisons"][1:]):
        result["status"] = "owner_review_F7"
    else:
        result["status"] = "exit"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "trials", "output", "dataset", "inputs", "prepared", "history"):
        parser.add_argument("--"+name, type=Path, required=name in ("selection", "trials", "output"))
    parser.add_argument("--run-missing", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.run_missing and not all((args.dataset, args.inputs, args.prepared, args.history)):
        parser.error("Training controls requires --dataset --inputs --prepared --history")
    args.action, args.fallback = "trial", None
    for path in (args.trials, args.output):
        if any(path.resolve().is_relative_to(p.resolve()) for p in
               (ROOT, args.dataset, args.inputs, args.history, args.prepared) if p):
            raise ValueError("Expected independent trial and receipt directories")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    receipt = dict(commit=revision(), command=sys.argv, seed=17, selection=digest(args.selection),
                   versions=versions(), run_id=args.output.name)
    try:
        pilot = Pilot(args) if args.run_missing else None
        if pilot is not None:
            receipt.update(fingerprint=pilot.data.fingerprint,
                           gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None)
        result = decide(json_read(args.selection), args.trials, pilot)
        record(args.output / "result.json", result)
        receipt.update(status=result["status"], result_sha256=digest(args.output / "result.json"))
    except BaseException:
        receipt.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record(args.output / "receipt.json", receipt)


if __name__ == "__main__":
    main()
