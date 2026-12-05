"""Phase 3 only: five-fold versus leave-one-command-out innovation sensitivity."""
import argparse
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
import torch

from src.models.ger_neural.inputs import Inputs
from src.models.ger_probability import Stats, condition, held_out_requests, local_innovations
from src.models.ger_v0.data import BUDGETS, ROOT, digest, json_read
from src.models.ger_v0.model import features
from src.models.ger_v0.train import revision
from .crossfit import _extract
from .evaluation_scores import Panel
from .metrics import _probability
from .panels import panel_key, partition
from .pilot import FOLDS, Pilot
from .prepare_neural import CONFIG, key_hash
from .tasks import train_episodes
from .training import config_hash, load_state, peak_rss, publish, record, versions
from .validation import public_request


def sample(records, role):
    count = json_read(CONFIG)["loo_per_model"]
    if type(count) is not int or count < 1 or role not in ("Train", "Validation"):
        raise ValueError("Invalid diagnostic sampling specification")
    grouped = defaultdict(list)
    seen = set()
    for row in records:
        if row.role != role or row.directory in seen:
            raise ValueError("Invalid or repeated diagnostic key")
        grouped[row.signature].append(row)
        seen.add(row.directory)
    if len(grouped) != 53 or min(map(len, grouped.values())) < count:
        raise ValueError("Incomplete diagnostic strata")
    return [r for key in sorted(grouped) for r in sorted(grouped[key], key=panel_key)[:count]]


def _selected(pilot, selection):
    protocol = json_read(CONFIG)
    epoch = protocol["refine_epochs"]
    receipt = json_read(selection.parent / "receipt.json")
    if (receipt["status"] != "complete" or receipt["result_sha256"] != digest(selection)
            or receipt["protocol"] != digest(CONFIG) or receipt["commit"] != revision()
            or receipt["fingerprint"] != pilot.data.fingerprint or receipt["seed"] != protocol["pilot_seed"]):
        raise ValueError("Refinement decision provenance mismatch")
    chosen = json_read(selection)
    config = chosen["candidate"]
    key = config_hash(config)
    folder = Path(chosen["checkpoint"])
    if (chosen["decision"]["review"] or chosen["decision"]["selected"] != [key]
            or config["epochs"] != epoch or folder.parent.name != key or config.get("ablation")
            or chosen["endpoints"][key] != str(folder)):
        raise ValueError("Expected the approved refinement checkpoint")
    pointer = json_read(folder.parent / f"completed_{epoch:03}.json")
    if pointer["path"] != folder.name:
        raise ValueError("Checkpoint pointer changed")
    files = [f"{name}.{extension}" for name in FOLDS for extension in ("pt", "json")]
    files.append("X6b/stats.json")
    hashes = {name: digest(folder / name) for name in files}
    if any(checksum != pointer["files"][name] for name, checksum in hashes.items()):
        raise ValueError("Frozen probe dependencies differ from endpoint")
    networks = []
    for index, name in enumerate(FOLDS):
        network, identity = pilot.build(config, index)
        saved = load_state(folder / f"{name}.pt")
        if (saved["epoch"] != config["epochs"] or saved["identity"]["config"] != config
                or any(saved["identity"][k] != v for k, v in identity.items())):
            raise ValueError("Checkpoint scope, release or hyperparameters changed")
        network.load_state_dict(saved["model"])
        networks.append(network.eval().to(pilot.args.device))
    stats = {int(n): Stats.from_dict(d) for n, d in json_read(folder / files[-1]).items()}
    if set(stats) != set(BUDGETS) or any(
            (s.budget, s.mode, s.scheme) != (n, "X6b", protocol["scheme"]) for n, s in stats.items()):
        raise ValueError("Incomplete five-fold statistics")
    return networks, stats, hashes


def _nominal(model, request):
    # Cache only nominal support encodings. The dummy observation array carries
    # no pose. G's MAP and F's prior must be re-evaluated on each complement.
    rows = request.support
    data = Inputs(request.robot, features(rows, request.robot), np.zeros((len(rows), 8)),
                  np.stack([row.q for row in rows]), np.stack([row.tcp for row in rows]), ())
    if model._fallback(data):
        model = model._dependency[0].eval()
    x, _, prepared = model._encode(data)
    return model, data, x, prepared


@torch.inference_mode()
def _folds(request, nominal, leave_one_out):
    model, data, x, prepared = nominal
    n = len(request.support)
    estimates = np.empty((n, 12))
    filled = np.zeros(n, bool)
    start = perf_counter()
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
        torch.cuda.reset_peak_memory_stats(x.device)
        start = perf_counter()
    count = 0
    for held, partial_request in held_out_requests(request, leave_one_out=leave_one_out):
        count += 1
        keep = np.setdiff1d(np.arange(n), held, assume_unique=True)
        order = np.r_[keep, held]
        d, h = local_innovations(partial_request, np.zeros((len(keep), 12)))
        if h is not None:
            raise ValueError("LOO timing uses only full visibility")
        obs = np.column_stack((d / model.y_scale, np.ones((len(keep), 2))))
        subset = Inputs(data.robot, data.raw[order], obs, data.q[order], data.nominal[keep], ())
        response = None if prepared is None else replace(prepared, design=prepared.design[order])
        encoded = x[model._tensor(order, torch.long)], model._tensor(obs), response
        estimate, info = model._predict(subset, encoded, len(keep))
        if model.kind == "G":
            values = info["physical"].cpu().numpy() + model.ge_scale * info["delta"].cpu().numpy()
        else:
            values = model.ge_scale * estimate.cpu().numpy()
        if filled[held].any() or values.shape != (len(held), 12) or not np.isfinite(values).all():
            raise RuntimeError("Invalid complement predictions")
        estimates[held] = values
        filled[held] = True
    if not filled.all():
        raise RuntimeError("Incomplete held-out command groups")
    peak = torch.cuda.max_memory_allocated(x.device) if x.is_cuda else 0
    return estimates, np.array([count, perf_counter()-start, peak])


@torch.inference_mode()
def _probe(job, *, data, networks, stats, reference):
    row, index, model_id = job
    train = row.role == "Train"
    if not train and row.role != "Validation":
        raise ValueError("Only Train/Validation are accessible")
    model = networks[model_id]
    if train:
        episodes = train_episodes(data, row)
        ge, r = data.train_labels(row)
        truth = dict(G=ge[:, :, :6], E=ge[:, :, 6:], R=r)
    else:
        episodes = data.episodes(row, data.grid(row, observations=True))
        truth = data.validation_labels(row)
    results = []
    for ep in episodes:
        panel = Panel(ep, reference["cuts"], np.random.SeedSequence([731, index, ep.fold]))
        for request in public_request(ep, "full", row.directory):
            n = len(request.support)
            nominal = _nominal(model, request)
            _, query = model.centers(request)
            metrics, supports = [], []
            # Balance first-call effects without changing any folds.
            order = [0, 1] if (index + ep.fold) % 2 == 0 else [1, 0]
            for loo in order:
                support, timing = _folds(request, nominal, bool(loo))
                supports.append(support)
                start = perf_counter()
                posterior = condition(networks[0].base, request, support, query, stats[n], "X6b")
                a, b = posterior.predict("A"), posterior.predict("B")
                gp_seconds = perf_counter()-start
                # Train support-capability grids forbid query poses. Score R
                # directly from isolated query labels for both roles.
                by_task = []
                for repeat, prediction in enumerate((a, b)):
                    field = prediction.field
                    actual = truth["R"][ep.configs, repeat]
                    prob = _probability(field, actual, panel, np.asarray(reference["axis"]))
                    by_task.append(np.r_[prob["joint"], prob["coverage"].mean(1)])
                metrics.append(np.r_[timing, gp_seconds, np.concatenate(by_task)])
            delta = supports[0] - supports[1]
            results.append(np.r_[np.asarray(metrics)[order].ravel(),
                                 np.mean((delta[:, :6] + delta[:, 6:])**2, axis=0)])
    values = np.asarray(results).reshape(2, len(BUDGETS), -1)
    if not np.isfinite(values).all():
        raise FloatingPointError("Invalid LOO probe statistics")
    return values, peak_rss()


def run(pilot, selection, out, workers):
    if workers < 1 or (torch.device(pilot.args.device).type != "cpu" and workers != 1):
        raise ValueError("CUDA probes require one process")
    networks, stats, hashes = _selected(pilot, selection)
    train = sample(pilot.train, "Train")
    monitor = sample(pilot.monitor, "Validation")
    folds = {row.directory: fold+1 for fold in range(3) for row in partition(pilot.train, fold)[1]}
    indices = {r.directory: i for role in ("Train", "Validation")
               for i, r in enumerate(pilot.data.records(role))}
    jobs = [(r, indices[r.directory], folds[r.directory]) for r in train]
    jobs.extend((r, indices[r.directory], 0) for r in monitor)
    callback = partial(_probe, data=pilot.data, networks=networks, stats=stats,
                       reference=pilot.reference)
    start = perf_counter()
    results = list(_extract(callback, jobs, workers))
    elapsed = perf_counter()-start
    totals = np.stack([value for value, _ in results])
    path = out / "paired.npz"
    publish(path, lambda stream: np.savez_compressed(stream, values=totals,
            keys=np.array([r.directory for r, _, _ in jobs]),
            fold_model=np.array([f for _, _, f in jobs]), budgets=BUDGETS))
    report = dict(checkpoints=hashes, train=key_hash(train), monitor=key_hash(monitor),
                  loo_per_model=json_read(CONFIG)["loo_per_model"],
                  model=networks[0].kind, workers=workers, seconds=elapsed,
                  peak_worker_rss=max(rss for _, rss in results), paired_sha256=digest(path),
                  methods=["five_fold", "leave_one_command_out"], budgets=BUDGETS,
                  columns=["folds", "center_s", "peak_gpu_bytes", "gp_s"] +
                          [f"{task}_{metric}" for task in "AB" for metric in
                           ("joint_nll", "es", "vs", "coverage50", "coverage80", "coverage95")],
                  interpretation="Diagnostic only. Freeze five-fold X6b statistics and operator for both arms. "
                                 "Only the support center varies. Train scores reuse fitted nuisance moments.",
                  selection_eligible=False)
    for role, values in zip(("Train", "Validation"), np.split(totals, 2), strict=True):
        paired = values[..., :32].reshape(len(values), 2, 13, 2, 16)
        report[role] = dict(installations=len(values),
                            total_complement_fits=paired[..., 0].sum((0, 1, 2)).astype(int).tolist(),
                            total_center_worker_s=paired[..., 1].sum((0, 1, 2)).tolist(),
                            mean=paired.mean((0, 1)).tolist(),
                            peak_gpu_bytes=paired[..., 2].max((0, 1)).tolist(),
                            innovation_rms_delta=np.sqrt(values[..., 32:].mean((0, 1))).tolist(),
                            loo_minus_five=np.diff(paired, axis=3).mean((0, 1)).squeeze(1).tolist())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "inputs", "prepared", "selection", "output", "fallback"):
        parser.add_argument("--"+key, type=Path, required=key != "fallback")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.action = "loo_probe"
    out = args.output.resolve()
    if any(out.is_relative_to(p.resolve()) for p in (ROOT, args.dataset, args.inputs, args.prepared)):
        raise ValueError("Use an independent server artifact directory")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    info = dict(commit=revision(), run_id=out.name, command=sys.argv, seed=17, versions=versions(),
                device=args.device, protocol=digest(CONFIG), selection=digest(args.selection),
                gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None)
    record(out / "started.json", info)
    try:
        pilot = Pilot(args)
        info["fingerprint"] = pilot.data.fingerprint
        result = run(pilot, args.selection, out, args.workers)
        record(out / "result.json", result)
        info.update(status="complete", result_sha256=digest(out / "result.json"))
    except BaseException:
        info.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record(out / "receipt.json", info)


if __name__ == "__main__":
    main()
