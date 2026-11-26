"""Independently evaluate every standard calibration world, never train on this cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from experiments.world_sources_v4.data.world_data import inventory
from experiments.world_sources_v4.budgets.world_budget import BUDGETS, episodes, open_world
from experiments.world_sources_v4.model.collect import schedule
from inference.predict import FrozenScenePredictor

SEED = 325483
CHUNK = 384
PARENT = ROOT / "experiments/world_sources_v4/model/best.pt"
BASE_SHA = "2542e64361c7e7642ca4036b9669e329fc5c6388acd2844a83a1e2eb072ebcb5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, data):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def init(checkpoint, model_dir, mode):
    global MODEL, MODE
    torch.set_num_threads(1)
    MODEL = FrozenScenePredictor(checkpoint, model_dir).model
    MODEL.eval()
    MODE = mode


def run(spec):
    role, fid, _, profile, layout = spec
    if role != "calibration":
        raise ValueError("Only calibration may be opened by this scorer")
    dst = HERE / f"calibration_{MODE}" / "scenes" / (fid + ".npz")
    if dst.is_file():
        return
    scene = open_world(fid, expected_split="calibration")
    n = scene.n_rows
    total = np.empty((len(BUDGETS), n, 6), dtype=np.float64)
    err = np.empty((len(BUDGETS), n, 4, 6), dtype=np.float64)
    fold_digests = []
    max_closure = 0.
    with torch.inference_mode():
        for k, budget in enumerate(BUDGETS):
            seen = np.zeros(n, np.uint8)
            for ep in episodes(scene, budget, SEED, profile=profile, layout=layout):
                fold_digests.append(ep.plan_digest)
                context = MODEL.condition(ep.context()["inputs"])
                for start in range(0, len(ep.query_rows), CHUNK):
                    ix = ep.query_rows[start:start+CHUNK]
                    pub = ep.task(ix)["inputs"]
                    y = ep.numeric(ix)[1]
                    o = MODEL(pub, support_cache=context)
                    yy = np.concatenate((y["source_position_mean_mm"], y["source_orientation_rotvec_deg"]), axis=-1)
                    yt = np.concatenate((y["total_position_mean_mm"], y["total_orientation_rotvec_deg"]), axis=-1)
                    raw_parts = o["parts"].double().numpy()
                    raw_total = o["total"].double().numpy()
                    err[k, ix] = raw_parts - yy
                    total[k, ix] = raw_total - yt
                    max_closure = max(max_closure, float(np.max(np.abs(raw_parts.sum(1) - raw_total))))
                    seen[ix] += 1
            if not (seen == 1).all():
                raise ValueError("Calibration query coverage is not exhaustive per budget")
    if not np.isfinite(err).all() or not np.isfinite(total).all() or max_closure > 5e-5:
        raise ValueError("Invalid frozen public model output")
    if MODE == "candidate":
        base = HERE / "calibration_parent/scenes" / dst.name
        with np.load(base, allow_pickle=False) as a:
            if not np.array_equal(total, a["residual"]) or list(a["fold_digests"]) != fold_digests:
                raise ValueError("Candidate changed a frozen total or a support/query plan")
    with dst.with_suffix(f".{os.getpid()}.tmp").open("wb") as f:
        np.savez(f, residual=total, source_max_abs=np.abs(err).max(2), source_abs=np.abs(err),
                 scene=fid, profile=profile, layout=layout, budgets=BUDGETS, closure=max_closure, fold_digests=fold_digests)
        tmp = Path(f.name)
    os.replace(tmp, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["parent", "candidate"])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected-sha")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    if Path(sys.executable).parent.parent.name != "genshin":
        raise ValueError("Use scripts/network_python (genshin)")
    checkpoint = (args.checkpoint or PARENT).resolve()
    expected = BASE_SHA if args.mode == "parent" else args.expected_sha
    if not expected or sha(checkpoint) != expected:
        raise ValueError("Candidate must be locked by digest before independent calibration")
    model_dir = (args.model_dir or checkpoint.parent / "code").resolve()
    specs = schedule("calibration")
    if len(specs) != 427 or sum(inventory()[s[1]]["rows"] for s in specs) != 853060:
        raise ValueError("Calibration manifest differs")
    out = HERE / f"calibration_{args.mode}"
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    settings = dict(partition="calibration", seed=SEED, budgets=list(BUDGETS), checkpoint=str(checkpoint.relative_to(ROOT)),
                    checkpoint_sha256=expected, model_files={p.name:sha(p) for p in sorted(model_dir.glob("*.py"))},
                    scene_ids_and_profile_layout=[[s[1],s[3],s[4]] for s in specs], scorer_sha256=sha(Path(__file__)),
                    rows_per_budget=853060, expected_scenes=427, rows_per_scene={s[1]:inventory()[s[1]]["rows"] for s in specs},
                    truth="simulated source means and corresponding true world total; positions mm and rotation vector deg",
                    aggregation="all physical rows once per support budget, complementary disjoint query folds")
    gate = out / "protocol.json"
    if gate.exists() and json.loads(gate.read_text()) != settings:
        raise ValueError("Differing calibration protocol in populated directory")
    put(gate, settings)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(checkpoint,model_dir,args.mode),
                             mp_context=mp.get_context("fork")) as pool:
        for i, _ in enumerate(pool.map(run, specs, chunksize=1), start=1):
            if i % 20 == 0:
                print(i, "/", len(specs), flush=True)
    files = {s[1]:sha(out/"scenes"/(s[1]+".npz")) for s in specs}
    put(out / "complete.json", dict(status="passed", protocol_sha256=sha(gate), files=files,
                                   scenes=len(specs), actual_total_identical_to_parent=(args.mode=="candidate")))
    print("Complete", args.mode, len(specs), flush=True)


if __name__ == "__main__":
    main()
