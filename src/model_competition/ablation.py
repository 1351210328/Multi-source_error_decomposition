"""Paired Validation ablations on the frozen V1/V2 panels, with no new fit."""
import argparse
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path

import numpy as np

from src.models.ger_v0.data import BUDGETS, ROOT, Production, digest, json_read
from src.models.ger_v0.train import revision, write_json
from src.models.ger_physics.model import PhysicsModel, split
from .evaluation_report import weights, scores, METRICS, intervals, write_table
from .run import load_base, PROTOCOL
from .tasks import SupportPoses

_STATE = {}


def allocation_errors(design, mean, mixing, target):
    direct = split(design, mean, np.eye(12))
    mixed = direct @ mixing
    np.testing.assert_allclose(direct[:, :6]+direct[:, 6:], mixed[:, :6]+mixed[:, 6:],
                               atol=1e-9, rtol=1e-10)
    return np.stack([np.mean((prediction-target)**2, axis=0) for prediction in (direct, mixed)])


def installation(record):
    data, model = _STATE["data"], _STATE["model"]
    grid = data.grid(record, observations=True)
    folds = data.episodes(record, grid)
    truth = data.validation_labels(record)
    prepared = model.prepare(replace(grid, actual=None), "full")
    errors = []
    for f, episode in enumerate(folds):
        episode.grid = replace(grid, actual=SupportPoses(grid.actual, folds[1-f].query))
        q, load = episode.query.T
        target = np.column_stack([truth[k][q, load] for k in ("G", "E")])
        design = prepared.design[q * len(grid.loads) + load]
        estimates = [prepared.condition(episode, b, fit_only=True).mean for b in BUDGETS]
        errors.append(np.stack([allocation_errors(design, z, model.mixing, target) for z in estimates]))
    result = np.mean(errors, axis=0)
    stored = np.load(_STATE["detail"] / record.directory / "full.npy", mmap_mode="r",
                     max_header_size=65536, allow_pickle=False)
    for i, label in enumerate(("G", "E")):
        np.testing.assert_allclose(result[:, 1, i*6:i*6+6], stored["C/"+label+"_mse"][:, 0],
                                   atol=1e-12, rtol=1e-7)
    return result


def allocation_table(errors, w, scales):
    pooled = (w @ errors.reshape(len(errors), -1)).reshape(len(w), len(BUDGETS), 2, 2, 6)
    rmse = np.mean(np.sqrt(pooled) / np.stack([scales["G"], scales["E"]]), axis=-1)
    rows = [["budget", "component", "direct", "mixed", "direct_minus_mixed", "lo95", "hi95"]]
    for b, budget in enumerate((*BUDGETS, "mean")):
        values = rmse.mean(axis=1) if budget == "mean" else rmse[:, b]
        for i, name in enumerate(("G", "E")):
            diff = values[:, 0, i]-values[:, 1, i]
            rows.append([budget, name, *values[0, :, i], diff[0], *np.quantile(diff[1:], [.025, .975])])
    return rows


def routing_table(records, detail, w, scales):
    # The mask is constant over each view. Routing selects a complete existing
    # prediction (including its distribution) for every installation, never a blend.
    rows = [["comparison", "budget", "model", "task", "metric", "estimate", "lo95", "hi95"]]
    fields = ("G_mse", "E_mse", "Y_mse", "R_mse", "pose_mse", "joint",
              "marginal_nll", "coverage", "width", "cov", "available")
    for view in ("no_physical", "no_load", "native"):
        print("Routing", view, flush=True)
        models = ["D", "B_17", "B_29", "B_43"]
        needed = [name+"/"+k for name in models for k in fields]
        cache = {}
        for i, record in enumerate(records):
            saved = np.load(detail / record.directory / (view+".npy"), allow_pickle=False,
                            max_header_size=65536)
            for key in needed:
                if not i:
                    cache[key] = np.empty((len(records), *saved[key].shape))
                cache[key][i] = saved[key]
        changes = []
        for b, budget in enumerate(BUDGETS):
            estimates = []
            for name in models:
                values = scores({k: cache[name+"/"+k][:, b] for k in fields}, w, scales)
                estimates.append(np.stack([values[k] for k in METRICS], axis=-1))
            change = np.mean(estimates[1:], axis=0) - estimates[0]
            changes.append(change)
            intervals(rows, [view, budget, "routed-D"], change)
        intervals(rows, [view, "mean", "routed-D"], np.mean(changes, axis=0))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    data = Production(args.dataset)
    base, scales, _, _ = load_base(args.run, data)
    validation = args.run / "validation"
    detail = validation / "detail"
    identity = json_read(validation / "identity.json")
    registry = json_read(detail / "registry.json")
    records = data.records("Validation")
    if (identity["fingerprint"] != data.fingerprint or len(records) != 2120
            or registry["records"] != [r.directory for r in records]
            or registry["seed"] != PROTOCOL["panel_seed"]
            or any(not (detail / r.directory / "complete.json").is_file() for r in records)
            or digest(args.run / "C/model.npz") != identity["checkpoints"]["C"]):
        raise ValueError("Mismatched or incomplete Validation panel")
    output = ROOT.parents[2] / "reports/model_competition" / (args.run.name + "_ablation")
    output.mkdir(parents=True, exist_ok=False)
    model = PhysicsModel.load(args.run / "C/model.npz", base)
    _STATE.update(data=data, model=model, detail=detail)
    with mp.get_context("fork").Pool(args.workers) as pool:
        errors = np.stack(pool.map(installation, records, chunksize=2))
    w = weights([r.model for r in records], registry["seed"])
    write_table(output / "allocation_metrics.csv", allocation_table(errors, w, scales))
    write_table(output / "routing_metrics.csv", routing_table(records, detail, w, scales))
    write_json(output / "ablation_manifest.json", dict(commit=revision(), validation=identity,
                                                       installations=len(records), bootstrap=len(w)-1))


if __name__ == "__main__":
    main()
