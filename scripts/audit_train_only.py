"""Run with PYTHONPATH pointing at the frozen fitting release. No optimizer or scoring entry."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from scripts.build_full_training_manifest import preflight, verify
from scripts.paired_innovation_report import support_moments
from src.model_competition.crossfit import estimate
from src.model_competition.formal import verify_artifacts
from src.model_competition.full_training import FullTraining
from src.model_competition.graph_inputs import load_graph
from src.model_competition.panels import partition
from src.model_competition.pilot import FOLDS, inputs
from src.model_competition.preflight import FORMAL, LAUNCH, check_b, check_config, release_checks, require
from src.model_competition.train_only import verify_fold
from src.model_competition.training import load_state, record
from src.models.ger_probability import Stats
from src.models.ger_probability.geometry import specialize
from src.models.ger_v0.data import BUDGETS, Production, digest, json_read
from src.models.ger_v0.train import revision




def common(spec, root):
    complete = json_read(root / "complete.json")
    require(complete["status"] == "complete" and complete["identity"]["commit"] == revision(),
            "Incomplete preparation")
    verify_artifacts(complete["hashes"])
    data = Production(Path(spec["dataset"]))
    rows = data.records("Train")
    groups = json_read(root / "groups.json")
    results = {}
    for i, name in enumerate(FOLDS):
        folder = root / name
        fit, held = partition(rows, i-1)
        verify_fold(folder, fit, held)
        scope = json_read(folder / "scope.json")
        require(scope["fit_hash"] == groups[name]["fit"] and scope["held_hash"] == groups[name]["held"],
                "Incorrect fold")
        base, meta = inputs(folder, fit)
        model, _ = load_graph(folder, base)
        graph = json_read(folder / "graph_receipt.json")
        require(graph["fit_hash"] == scope["fit_hash"] and
                sum(graph["fit"]["support_tasks_by_budget"].values()) == 2*len(fit),
                "Incomplete physical support fit")
        prior = model.chol @ model.chol.T
        for branch, kernel in (("visible", base.visible_kernel), ("hidden", base.hidden_kernel)):
            grid = data.grid(fit[0])
            limits = np.asarray(grid.robot["joint_limits_rad"]["value"]) if branch == "visible" else None
            from src.models.ger_probability.geometry import canonical_law
            from src.models.ger_v0.public import Robot
            robot = Robot.from_public(grid.robot_view("full" if branch == "visible" else "no_physical"))
            kernel, span = canonical_law(base, robot, grid.q)
            q = grid.q / span
            matrix = kernel.spatial(q, q)
            np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
            np.linalg.cholesky(matrix)
            meta["kernel"][branch]["probe_min_eigenvalue"] = float(np.linalg.eigvalsh(matrix)[0])
        results[name] = dict(scope=scope, kernel=meta["kernel"], cuts=meta["cuts"],
                             prior_min_eigenvalue=float(np.linalg.eigvalsh(prior)[0]), physics=graph)
    files = {str(p):digest(p) for p in root.rglob("*") if p.is_file()}
    expected = {root / n for n in ("identity.json", "complete.json", "reference.json", "groups.json")}
    for name in FOLDS:
        index = root / name / "hashes.json"
        expected.add(index)
        expected.update(map(Path, json_read(index)))
    require(set(map(Path, files)) == expected, "Unexpected or partial files")
    if not spec.get("descriptor") and not any(Path(task["output"]).exists() for task in spec["tasks"].values()):
        replay = preflight(FORMAL / "plan_prepare_v3.json")
        for task in replay["tasks"].values():
            task.pop("approval_sha256", None)
        require(replay["tasks"] == spec["tasks"], "Cohort changed")
    return dict(commit=revision(), run_id=spec["run_id"], files=files, scopes=results, groups=groups,
                launch_sha256=digest(FORMAL / "launch_prepare_v4.json"), fingerprint=data.fingerprint, shared="PASS",
                launch_authorized=False, test_authorized=False)


def dynamic(spec, manifest, seed, epoch, destination):
    """Replay retained, signed shadow weights only. No training or Validation scoring."""
    config = json_read(manifest)
    verify(config)
    check_config(spec, config)
    if config["model"] == "G":
        check_b(config, spec)
    runner = FullTraining(config)
    runner.set_seed(seed)
    v1 = json_read(runner.out / "v1.json")
    require(v1["status"] == "V1_COMPLETE" and str(epoch) in v1["decision"]["keep"],
            "Not a retained epoch")
    folder = runner.previous(seed, epoch)
    bound = v1["retained_artifacts"][str(epoch)][str(seed)]
    verify_artifacts(bound)
    shadows = []
    for i, fold in enumerate(FOLDS[1:], 1):
        net, identity = runner.build(config["training"], i)
        path = folder / (fold + ".pt")
        state = load_state(path)
        require(bound[str(path)] == digest(path) and state["epoch"] == epoch
                and state["identity"]["config"] == config["training"]
                and all(state["identity"][k] == v for k, v in identity.items()), "Wrong shadow")
        net.load_state_dict(state["model"])
        shadows.append((net.eval(), runner.fits[i][1], runner.fits[i][2]["cuts"]))
    require(shutil.disk_usage(destination.parent).free > 64 * 2**30, "Archive space too low")
    destination.mkdir(exist_ok=False)
    _, base, meta = runner.fits[0]
    arms = {}
    for mode in ("X6a", "X6b"):
        out = destination / mode
        table = estimate(runner.data, runner.train, shadows, base, meta["cuts"], out,
                         workers=config["workers"], mode=mode, archive_support=True,
                         archive_queries=mode == "X6a")
        require(tuple(table) == BUDGETS, "Missing budget")
        for budget, stat in table.items():
            Stats.from_dict(stat.to_dict())
            require(stat.mode == mode and stat.scheme == "C" and stat.budget == budget, "Wrong mode")
        if mode == "X6a":
            original = json_read(folder / mode / "stats.json")
            for n, stat in table.items():
                prior = Stats.from_dict(original[str(n)])
                for field in ("bias", "feedback", "variance"):
                    np.testing.assert_allclose(getattr(prior, field), getattr(stat, field),
                                               rtol=1e-6, atol=1e-12)
        ledger = json_read(out / "ledger.json")
        require(ledger["installations"] == 7419, "Incomplete replay")
        verify_artifacts({str(out / k):v for k,v in ledger["sha256"].items()})
        arms[mode] = digest(out / "ledger.json")
    moments = np.zeros((len(BUDGETS), 2, 8, 6))
    streams = [(destination / mode / "installations.jsonl").read_text().splitlines() for mode in arms]
    require(all(len(stream) == 7419 for stream in streams), "Unpaired OOF rows")
    for lines in zip(*streams, strict=True):
        rows = list(map(json.loads, lines))
        require(all(rows[0][k] == rows[1][k] for k in ("directory", "truth", "fold", "index")),
                "Mixed OOF rows")
        paths = [destination / mode / row["archive"] for mode, row in zip(arms, rows)]
        verify_artifacts({str(path):row["archive_sha256"] for path,row in zip(paths,rows)})
        moments += support_moments(paths) / len(runner.train)
    error = moments[:, :, 4]
    field = moments[:, :, 5]
    covariance = moments[:, :, 6] - error * field
    variance = moments[:, :, 7] - error**2
    require(np.isfinite(moments).all() and np.all(variance >= -1e-12), "Invalid paired moments")
    record(destination / "complete.json", dict(error_field_covariance=covariance.tolist(),
           center_variance=variance.tolist(), modes=list(arms), budgets=BUDGETS, model=config["model"], seed=seed, epoch=epoch,
           commit=revision(), manifest=digest(manifest), ledgers=arms, moments=moments.tolist(),
           weights=bound, preparation=digest(Path(spec["prerequisites"]) / "complete.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seal", type=Path, help="Previously exported and reviewed shared report")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--seed", type=int, choices=(17, 29, 43))
    args = parser.parse_args()
    from src.model_competition.preflight import verify_prerequisites, verify_pin
    spec = json_read(LAUNCH)
    release_checks(spec)
    torch.set_num_threads(1)
    root = Path(spec["prerequisites"])
    target = args.output.resolve()
    require(not target.exists() and not any(target.is_relative_to(p) for p in
            (root, Path(spec["dataset"]), FORMAL.parents[1])), "Unsafe destination")
    verify_pin(spec)
    evidence = verify_prerequisites(spec)
    if args.seal:
        require(args.seal.resolve() == (FORMAL.parents[2] / spec["seal"]).resolve()
                and digest(args.seal) == spec["seal_sha256"], "Unreviewed v3 seal")
    if args.manifest:
        require(args.seal and args.seed and args.epoch, "Seal, seed and retained epoch required")
        dynamic(spec, args.manifest, args.seed, args.epoch, target)
    else:
        record(target, evidence)
