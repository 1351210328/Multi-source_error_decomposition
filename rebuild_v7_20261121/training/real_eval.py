"""Frozen-model replay on five measured robots using only same-workspace support."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import numpy as np
import torch
from . import data
from .public_api import released, run_model

ROOT = data.R.parent
OLD = ROOT / "experiments/marginal_hits_v7/real_validation"


def init():
    global net, internal, external, manifest, db, records, base_tasks
    torch.set_num_threads(1)
    net = released()

    def module(name, path):
        sp = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m

    internal = module(
        "registered_real_tasks",
        ROOT / "experiments/full_coverage_v2/evaluation/common.py",
    )
    manifest = internal.frozen_manifest()
    records = internal.projected_records(manifest, "test")
    external = module("kr300_frozen_replay", OLD / "kr300/run.py")
    db = external.data()
    base_tasks = external.local_tasks()


def work(key):
    tag, code, mode, n, seed = key
    hist = OLD / "internal/run_20261120_world" if tag == "four" else OLD / "kr300"
    if tag == "four":
        k = f"{code}_n{n}_s{seed}"
        it = manifest[code]
        su = it["support_order"][str(seed)][:n]
        qi = it["partitions"]["test"]
        pub = internal.task_input(code, su, qi, records[code])
        if {it["group_id"][ix] for ix in su} & {it["group_id"][ix] for ix in qi}:
            raise ValueError("pose overlap")
        y = np.stack([records[code][i]["y"] for i in qi])
        groups = [it["group_id"][i] for i in qi]
    else:
        k = f"w{code}_{mode}_n{n}_s{seed}"
        it = base_tasks[k]
        qi = external.query_ids(db, int(code), mode)
        su = it["support_ids"]
        external.require_same_workspace(db, int(code), np.asarray(su), qi)
        if set(db["group"][su]) & set(db["group"][qi]):
            raise ValueError("pose overlap")
        pub = external.validate_inputs(db, su, qi, mode)
        y = db["observed"][qi] - db["nominal"][qi]
        groups = db["group"][qi]
    pub["scene"]["coordinate_system"]["output_frame"] = "world"
    for row in pub["support"] + pub["query"]:
        if tag == "four" or mode == "local_unlabelled":
            row["load_group_observed"] = False
    pub["scene"].pop(
        "installation_rotation_wxyz", None
    )  # legacy empty field; the gauge is absent in this API
    with np.load(hist / "cells" / (k + ".npz"), allow_pickle=False) as z:
        if (
            not np.array_equal(su, z["support"])
            or not np.array_equal(qi, z["query" if tag == "four" else "ids"])
            or not np.allclose(y, z["truth"], rtol=0, atol=1e-10)
        ):
            raise ValueError("Historical query or truth mismatch")
        baseline = z["total"][:, :3].copy()
    o = run_model(net, pub)
    pred = o["total"].numpy()[:, :3]
    e = pred - y
    if (
        not np.isfinite(e).all()
        or float((o["parts"].sum(1) - o["total"]).abs().max()) > 1e-7
    ):
        raise ArithmeticError("public prediction failed")
    mask = (
        ~np.isin(db["mass"][qi], [4.0, 120.0])
        if mode == "middle_mass_transfer"
        else np.ones(len(qi), bool)
    )
    if tag == "four":
        mae = np.abs(e).mean()
        bm = np.abs(baseline - y).mean()
        load = None
    else:
        _, gid = np.unique(np.asarray(groups)[mask], return_inverse=True)
        avg = lambda x: float(
            np.mean(
                np.bincount(gid, weights=np.abs(x[mask]).mean(1)) / np.bincount(gid)
            )
        )
        mae = avg(e)
        bm = avg(baseline - y)
        pairs = external.pair_ids(db, qi)
        pk = min(pairs) if mode == "middle_mass_transfer" else max(pairs)
        loc = {int(ix): i for i, ix in enumerate(qi)}
        left, right = np.asarray([(loc[int(x)], loc[int(y1)]) for x, y1 in pairs[pk]]).T
        load = float(np.square(e[right] - e[left]).sum(1).mean())
    out = data.T / "real" / tag
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out / (k + ".npz"),
        support=su,
        query=qi,
        total=o["total"].numpy(),
        parts=o["parts"].numpy(),
        truth=y,
    )
    return dict(
        key=k,
        tag=tag,
        code=code,
        mode=mode,
        budget=n,
        seed=seed,
        rows=len(qi),
        mae=float(mae),
        old_v7_mae=float(bm),
        sse=float(np.square(e[mask]).sum(1).mean()),
        mean_vector=float(np.linalg.norm(e[mask], axis=1).mean()),
        p95_vector=float(np.quantile(np.linalg.norm(e[mask], axis=1), 0.95)),
        load_sse=load,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    specs = [
        ("four", code, "local", b, s)
        for code in ("UR5", "R2700", "R3100", "R3330")
        for b in (8, 16, 32, 64)
        for s in (17, 29, 41, 53, 67)
    ]
    specs.extend(
        ("kr300", str(w), mode, b, s)
        for w in (1, 2)
        for mode in (
            "local_known",
            "local_masked",
            "local_unlabelled",
            "middle_mass_transfer",
        )
        for b in (8, 16, 32, 64)
        for s in (17, 29, 41, 53, 67)
    )
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        cells = list(pool.map(work, specs))
    groups = defaultdict(list)
    for c in cells:
        groups[(c["code"], c["mode"], c["budget"])].append(c)
    summary = []
    gates = {}
    path = ROOT / "experiments/full_coverage_v2/evaluation/common.py"
    sp = importlib.util.spec_from_file_location("frozen_bootstrap", path)
    old = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(old)
    historical = data.read(OLD / "internal/run_20261120_world/results.json")[
        "comparisons64"
    ]
    for (code, mode, n), records in groups.items():
        assert len(records) == 5
        avg = lambda k: np.mean([r[k] for r in records])
        if mode == "local" and n == 64:
            cand = []
            gtpn = []
            poses = None
            for entry in records:
                with (
                    np.load(data.T / "real/four" / (entry["key"] + ".npz")) as a,
                    np.load(
                        OLD
                        / "internal/run_20261120_world/cells"
                        / (entry["key"] + ".npz")
                    ) as b,
                ):
                    np.testing.assert_array_equal(a["truth"], b["truth"])
                    cand.append(a["total"][:, :3] - a["truth"])
                    gtpn.append(b["gtpn"] - b["truth"])
                    poses = b["group"]
            boot = old.paired_bootstrap(cand, gtpn, poses)
            limit = historical[code]["historical_marker"]
            gates[code] = {
                "absolute_marker_mm": limit,
                "absolute_marker_pass": bool(avg("mae") <= limit),
                "paired_gtpn": boot,
                "paired_gtpn_pass": bool(boot["ratio_upper95"] <= 1.10),
            }
        summary.append(
            dict(
                machine=code,
                mode=mode,
                budget=n,
                mae=avg("mae"),
                old_v7_mae=avg("old_v7_mae"),
                vector_rms=np.sqrt(avg("sse")),
                mean_per_draw_vector_rms=float(
                    np.mean([np.sqrt(r["sse"]) for r in records])
                ),
                mean_vector_mm=avg("mean_vector"),
                mean_per_draw_p95_mm=avg("p95_vector"),
                load_rms=np.sqrt(avg("load_sse"))
                if records[0]["load_sse"] is not None
                else None,
            )
        )
    data.save(
        data.T / "real/results.json",
        dict(
            cells=cells,
            summary=summary,
            gates64=gates,
            checkpoint=data.sha(data.T / "best.pt"),
            roles="Same physical workspace and disjoint query poses",
            labels="only measured total position; KR300 paired measured load response",
        ),
    )


if __name__ == "__main__":
    main()
