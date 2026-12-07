"""Archive only verified seed-17 phase-one results after all three V1 decisions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.models.ger_v0.data import ROOT, digest, json_read
from src.models.ger_v0.train import revision
from .evaluation_report import weights
from .formal import verify_artifacts
from .metrics import COORDINATES
from .phase1 import PLAN, plan
from .pilot import FOLDS
from .selection import Candidate, retain
from .training import record


def event(root, kind, epoch):
    receipt = root / f"{kind}_{epoch:03d}_17/receipt.json"
    data = json_read(receipt)
    if (data["epoch"], data["seed"], data["kind"]) != (epoch, 17, kind):
        raise ValueError(receipt)
    verify_artifacts(data["artifacts"])
    return {Path(p).name:Path(p) for p in data["artifacts"]}


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(out):
    scope, spec, root = plan()
    training, metrics, candidates, pins, summaries = [], [], [], {}, {}
    for kind in scope["models"]:
        model = root / kind
        cfg = json_read(model / "identity.json")["config"]
        summary = json_read(model / "v1.json")
        if (summary["model"] != kind or summary["status"] != "V1_COMPLETE"
                or summary["seeds"] != [17] or cfg["commit"] != revision()
                or cfg["phase1_sha256"] != digest(PLAN)):
            raise ValueError("Foreign or incomplete run")
        chosen = min(map(int, summary["decision"]["keep"]))
        wall = cpu = peak = 0
        for epoch in range(1,summary["last_epoch"]+1):
            files = event(model, "monitor", epoch)
            info = json_read(files["monitor.json"])
            t = json_read(files["timing.json"])
            wall += t["wall_seconds"]
            cpu += t["cpu_seconds"]
            for fold, log in info["logs"].items():
                peak = max(peak, log["gpu_peak_bytes"])
                training.append(dict(model=kind,seed=17,epoch=epoch,fold=fold,
                    installations=sum(log["tasks"].values())//2,ge_loss=log["losses"]["ge"],
                    objective=log["losses"]["loss"],lr=log["learning_rate"],grad_norm=log["gradient_norm"],
                    updates=log["update_count"],gpu_peak_bytes=log["gpu_peak_bytes"],
                    training_seconds=log["elapsed_s"],weight_sha256=log["sha256"],
                    monitor_coordinates=json.dumps(info["monitor"]),chosen=epoch==chosen))
        for epoch in summary["evaluated"]:
            t = json_read(event(model, "full", epoch)["timing.json"])
            wall += t["wall_seconds"]
            cpu += t["cpu_seconds"]
        full = event(model, "full", chosen)["full.npz"]
        with np.load(full, allow_pickle=False) as file:
            panel = dict(file)
        candidates.append(Candidate(kind, chosen, [panel]))
        w = weights(panel["models"], 731, 0)[0]
        scores = summary["decision"]["scores"][str(chosen)]
        row = dict(model=kind,seed=17,budget=512,view="full",best_epoch=chosen,
                   epochs=summary["last_epoch"],train=7419,validation=len(w),
                   wall_hours=wall/3600,cpu_core_hours=cpu/3600,gpu_peak_GiB=peak/2**30)
        row.update(zip(COORDINATES,scores,strict=True))
        for name in ("coverage","width","joint_coverage","joint_width"):
            row[name] = json.dumps(np.tensordot(w,panel[name][:,0],axes=(0,0)).tolist())
        metrics.append(row)
        files = event(model,"monitor",chosen)
        frozen = [files[f+".pt"] for f in FOLDS] + [files["stats.json"],files["innovation_binding.json"],
                 full,model/"v1.json",PLAN,ROOT / "configs/deep_learning_competition/formal" / (kind+".json")]
        pins[kind] = dict(epoch=chosen,seed=17,paths={str(p):digest(p) for p in frozen},
                         gp_seal=cfg["gp_seal"],gp_directory=cfg["prerequisites"],
                         inference="X6a, scheme C, full, budget 512, A and B",commit=revision(),
                         postprocessing_sha256=digest(ROOT/"src/model_competition/interface.py"),
                         fallback=cfg.get("fallback"))
        summaries[kind] = dict(retained=summary["decision"]["keep"],evaluated=summary["evaluated"],
                               stopped=summary["stopped"])
    decision = retain(candidates,"architecture",budget_count=1)
    owner_candidates = sorted(set(decision["raw"]) | set(decision["keep"]))
    winner = owner_candidates[0] if len(owner_candidates)==1 else None
    out.mkdir(parents=True,exist_ok=False)
    records = dict(protocol=scope,commit=revision(),weights=pins)
    record(out/"CHECKPOINT_MANIFEST.json",records)
    record(out/"FINAL_MODEL_SELECTION.json",dict(status="FROZEN" if winner else "OWNER_REVIEW",
           winner=winner,owner_candidates=owner_candidates,decision=decision,epoch_selection=summaries,coordinates=COORDINATES,
           bootstrap_replicates=2000,bootstrap_seed=731,bootstrap_unit="installation within model",
           checkpoint_manifest_sha256=digest(out/"CHECKPOINT_MANIFEST.json"),test_authorized=False))
    write_csv(out/"TRAINING_RESULTS.csv",training)
    write_csv(out/"VALIDATION_COMPARISON.csv",metrics)
    lines = ["# Phase 1 Validation comparison", "",
             f"Release `{revision()}` · seed 17 · full · budget 512 · X6a · 2,120 installations.", "",
             "Frozen model: "+winner if winner else "Owner review required: "+", ".join(owner_candidates),
             "", "Empirical Pareto front: "+", ".join(decision["raw"]),
             "Paired protected set: "+", ".join(decision["keep"]), "",
             "| Validation coordinate | B | E | G |","|---|---:|---:|---:|"]
    for key in ("best_epoch","epochs","wall_hours","cpu_core_hours","gpu_peak_GiB",*COORDINATES):
        lines.append("| "+key+" | "+" | ".join(f"{r[key]:.6g}" for r in metrics)+" |")
    lines.extend(["", "## Paired evidence", "",
                  "Simultaneous 95% bands from 2,000 installation resamples within robot model. Lower is better.", "",
                  "| Pair | Coordinate | Difference | Lower | Upper |","|---|---|---:|---:|---:|"])
    for pair in decision["pairs"]:
        for i,key in enumerate(COORDINATES):
            lines.append(f"| {pair['a']} − {pair['b']} | {key} | {pair['delta'][i]:.6g} | "
                         f"{pair['lower'][i]:.6g} | {pair['upper'][i]:.6g} |")
    lines.extend(["", "Axis-wise coverage and interval widths are in VALIDATION_COMPARISON.csv. "
                  "CHECKPOINT_MANIFEST.json binds the weights, GP and X6a statistics. Test remains sealed."])
    with (out/"PHASE1_MODEL_COMPETITION_REPORT.md").open("x",encoding="utf8") as stream:
        stream.write("\n".join(lines)+"\n")
    return winner,decision


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    winner,decision=report(args.output)
    print(json.dumps(dict(winner=winner,keep=decision["keep"])))
