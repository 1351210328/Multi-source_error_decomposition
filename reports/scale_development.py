"""Summarize the full development candidate pool and the repeated, matched-seed scale experiment."""
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ("UR5", "R2700", "R3100", "R3330")
STAGES = ("strict_growth_1200", "strict_growth_2500", "strict_standard")
HERE = ROOT / "reports" / "scale_development"


def read(path):
    return json.loads(path.read_bytes())


def emit_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(candidates):
    records = []
    by_model = {}
    for c in candidates:
        name = c["run"]
        stage, model, seed = name.rsplit("_", 2)
        run = ROOT / "runs" / name
        cfg = read(run / "config.json")
        coverage = read(run / "training_coverage.json")
        chk = read(run / "selected.json")
        panel = read(ROOT / "experiments/audited_selection_v1/results" / name / "finished.json")
        by_model[name] = panel["by_model"]
        records.append({"run":name, "stage":stage,"arch":model,"seed":int(seed[1:]),
                        "optimization_steps":coverage["step"], "best_step":chk["step"],
                        "train_installations":cfg["train_installations"], "train_rows_available":cfg["train_raw_rows"],
                        "distinct_seen_support_or_query_rows":coverage["distinct_support_or_query_records"],
                        "distinct_supervised_query_rows":coverage["distinct_labelled_query_records"],
                        "virtual_development_joint":panel["model_macro_joint_objective"],
                        "status":c["status"], **{r:c["real_axis_mae_mm"][r] for r in ROBOTS}})
    return records, by_model


def summarize(candidates, selected):
    rows, virtual = collect(candidates)
    groups = defaultdict(list)
    for r in rows:
        if r["seed"] in (17, 41) and r["arch"] in ("v009", "v012"):
            groups[(r["stage"], r["arch"])].append(r)
    if any(len(groups[k, a]) != 2 for k in STAGES for a in ("v009", "v012")):
        raise ValueError("Matched seed pair incomplete")
    common = set.intersection(*(set(virtual[r["run"]]) for vals in groups.values() for r in vals))
    if len(common) != 24:
        raise ValueError("Development robot panel differs")
    means = []
    for stage in STAGES:
        for arch in ("v009", "v012"):
            vals = groups[(stage, arch)]
            means.append({"stage":stage, "arch":arch,"n_init":2,"train_installations":vals[0]["train_installations"],
                          "steps":vals[0]["optimization_steps"],"eligible":sum(r["status"]=="eligible" for r in vals),
                          **{col:mean(r[col] for r in vals) for col in ("virtual_development_joint",*ROBOTS)}})
    rng = np.random.default_rng(19427)
    names = sorted(common)
    bootstrap = rng.integers(0,len(names),(10000,len(names)))
    contrasts = []
    for arch in ("v009", "v012"):
        for before, after in zip(STAGES,STAGES[1:]):
            a = {r["seed"]:r["run"] for r in groups[(before, arch)]}
            b = {r["seed"]:r["run"] for r in groups[(after, arch)]}
            delta = np.array([mean(virtual[b[seed]][m]-virtual[a[seed]][m] for seed in a) for m in names])
            low, high = np.quantile(delta[bootstrap].mean(axis=1), [.025,.975])
            contrasts.append(dict(arch=arch, earlier=before, later=after, models=len(names),initializations=2,
                                  virtual_joint_change=float(delta.mean()),model_resampling_low=float(low),model_resampling_high=float(high)))
    HERE.mkdir(exist_ok=True)
    emit_table(HERE/"all_candidates.csv", rows)
    emit_table(HERE/"matched_seeds.csv", means)
    emit_table(HERE/"virtual_contrasts.csv", contrasts)
    lines=["# 训练规模、预算与开发表现","",f"按预登记的开发分数选择了 `{selected}`。23个候选的逐项结果见 all_candidates.csv。下表固定使用三个规模都具备的初始化17和41，每个权重用于全部四台实机。虚拟联合目标越小越好，实机列为64条现场支持下的三轴宏平均绝对误差（mm）。","",
           "|训练安装|步数|结构|虚拟联合目标|UR5|R2700|R3100|R3330|通过开发门限的种子数|","|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for a in means:
        lines.append("|{}|{}|{}|{:.5f}|{:.5f}|{:.5f}|{:.5f}|{:.5f}|{}/2|".format(a["train_installations"],a["steps"],a["arch"],a["virtual_development_joint"],*(a[r] for r in ROBOTS),a["eligible"]))
    lines+=["", "各阶段同步增加可训练安装数和训练预算。因此相邻阶段的差值反映整个训练方案的变化。24个虚拟开发机型在各阶段一致，按机型成对重抽的区间见 virtual_contrasts.csv。区间把两个匹配训练种子视为固定，无法衡量其他随机初始化或未知机器人家族的全部变异。实机门限兼顾各现场第一篇历史点参考与同预算重建GTPN。独立实机和仿真测试见上一级 final_release。","",
            "all_candidates.csv 区分可用训练行数、全程实际见过的去重支持或查询行、实际用作监督的去重查询行。选中检查点可能早于全程的最后一步，全程覆盖用于说明训练运行的采样强度。"]
    (HERE/"README.md").write_text("\n".join(lines)+"\n")
    print(selected,len(rows),len(contrasts),flush=True)


if __name__ == "__main__":
    selection=ROOT/"experiments/final_protocol_v1/selected.json"
    while not selection.exists():
        time.sleep(40)
    # The selector writes its small receipt in one I/O operation; allow a concurrent close.
    for retry in range(10):
        try:
            spec = read(selection)
            break
        except json.JSONDecodeError:
            if retry == 9:raise
            time.sleep(1)
    if len(spec["candidates"])!=23:raise ValueError("Incomplete development cohort")
    summarize(spec["candidates"],spec["run"])

