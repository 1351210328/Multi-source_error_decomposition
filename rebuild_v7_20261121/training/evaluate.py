"""Select on development; score every row and budget in each locked partition."""

import argparse, shutil
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from . import data
from .bridge import BUDGETS, episode, subsets, stable
from .model import load_model, predict


def init(ck):
    global net
    torch.set_num_threads(1)
    net = load_model(ck)


def evaluate_one(args):
    rec, root, budgets, verify = args
    sid = rec["scene_id"]
    dst = root / (sid + ".npz")
    if dst.exists():
        return
    scene = data.load(rec)
    pr = data.profile(rec)
    nb = len(budgets)
    hit = np.zeros((nb, 2, 4, 6), np.int64)
    sse = np.zeros_like(hit, dtype=float)
    absolute = np.zeros_like(sse)
    zero = np.zeros((nb, 4, 6))
    norm = np.zeros((nb, 2, 2))
    measured_norm = np.zeros_like(norm)
    worst = 0.0
    N = len(scene["pose"])
    rng_seed = stable(sid, "evaluation")
    with torch.no_grad():
        for bi, b in enumerate(budgets):
            visited = np.zeros(N, np.uint8)
            for si, qi in subsets(scene, b, rng_seed):
                pub, true = episode(scene, si, qi, pr, stable(sid, "evalmask"))
                base = predict(net, pub, refine=False)
                v = predict(net, pub, refine=True)
                if not torch.equal(base["total"], v["total"]) or not torch.equal(
                    base["parts"][:, :, 3:], v["parts"][:, :, 3:]
                ):
                    raise ArithmeticError("Allocation changed frozen total or angle")
                zero[bi] += np.square(true.numpy()).sum(0)
                for j, o in enumerate((base, v)):
                    err = (o["parts"] - true).numpy()
                    hit[bi, j] += (
                        np.abs(err)
                        <= np.array([0.158004] * 3 + [0.0035938768489664867] * 3)
                    ).sum(0)
                    sse[bi, j] += np.square(err).sum(0)
                    absolute[bi, j] += np.abs(err).sum(0)
                    worst = max(
                        worst, float((o["parts"].sum(1) - o["total"]).abs().max())
                    )
                err = (v["total"] - true.sum(1)).reshape(-1, 2, 3)
                mag = err.norm(dim=2).numpy()
                norm[bi] += np.stack((mag.sum(0), np.square(mag).sum(0)), axis=1)
                observed = torch.as_tensor(
                    scene["observation"][qi], dtype=v["total"].dtype
                )
                obs_mag = (v["total"] - observed).reshape(-1, 2, 3).norm(dim=2).numpy()
                measured_norm[bi] += np.stack(
                    (obs_mag.sum(0), np.square(obs_mag).sum(0)), axis=1
                )
                visited[qi] += 1
            if not (visited == 1).all():
                raise ArithmeticError("Incomplete query coverage")
    if worst > 1e-7 or not np.isfinite(sse).all():
        raise ArithmeticError("Invalid source closure")
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        hits=hit,
        sse=sse,
        absolute=absolute,
        zero=zero,
        norm=norm,
        observed_norm=measured_norm,
        n=N,
        profile=pr,
        model=rec["model"],
        budgets=budgets,
        worst=worst,
    )
    tmp.replace(dst)


def summary(root, rows, budgets):
    h = []
    s = []
    x = []
    z0 = []
    t = []
    o = []
    n = []
    p = []
    m = []
    max_cl = 0.0
    for r in rows:
        with np.load(root / (r["scene_id"] + ".npz"), allow_pickle=False) as z:
            assert np.array_equal(z["budgets"], budgets)
            h.append(z["hits"])
            s.append(z["sse"])
            x.append(z["absolute"])
            z0.append(z["zero"])
            t.append(z["norm"])
            o.append(z["observed_norm"])
            n.append(int(z["n"]))
            p.append(str(z["profile"]))
            m.append(str(z["model"]))
            max_cl = max(max_cl, float(z["worst"]))
    h, s, x, z0, t, o, n, p, m = map(np.array, (h, s, x, z0, t, o, n, p, m))

    def cut(ids, bb):
        hr = h[ids][:, bb].sum((0, 1))
        ss = s[ids][:, bb].sum((0, 1))
        nm = t[ids][:, bb].sum((0, 1))
        observed = o[ids][:, bb].sum((0, 1))
        count = int(n[ids].sum() * len(bb))
        absolute = x[ids][:, bb].sum((0, 1))
        zero = z0[ids][:, bb].sum((0, 1))
        return dict(
            source_axis_mae=(absolute / count).tolist(),
            source_axis_hit_fractions=(hr / count).tolist(),
            zero_position_source_rms=np.sqrt(zero[:, :3].sum(1) / count).tolist(),
            zero_angle_source_rms=np.sqrt(zero[:, 3:].sum(1) / count).tolist(),
            n=count,
            trials=count * 12,
            position_hits=hr[:, :, :3].sum((1, 2)).tolist(),
            position_hit_rate=(hr[:, :, :3].sum((1, 2)) / (12 * count)).tolist(),
            position_source_rates=(hr[:, :, :3].sum(2) / (3 * count)).tolist(),
            position_source_rms=np.sqrt(ss[:, :, :3].sum(2) / count).tolist(),
            angle_source_rates=(hr[:, :, 3:].sum(2) / (3 * count)).tolist(),
            angle_source_rms=np.sqrt(ss[:, :, 3:].sum(2) / count).tolist(),
            total_vector_mean=(nm[:, 0] / count).tolist(),
            total_vector_rms=np.sqrt(nm[:, 1] / count).tolist(),
            observed_total_vector_mean=(observed[:, 0] / count).tolist(),
            observed_total_vector_rms=np.sqrt(observed[:, 1] / count).tolist(),
        )

    ix = np.ones(len(n), bool)
    bs = np.arange(len(budgets))
    return dict(
        installations=len(rows),
        unique_queries=int(n.sum()),
        robot_models=len(set(m)),
        all=cut(ix, bs),
        by_budget={str(b): cut(ix, [j]) for j, b in enumerate(budgets)},
        by_profile={k: cut(p == k, bs) for k in sorted(set(p))},
        by_budget_profile={
            k: {str(b): cut(p == k, [j]) for j, b in enumerate(budgets)}
            for k in sorted(set(p))
        },
        by_model={k: cut(m == k, bs) for k in sorted(set(m))},
        all_frozen_total_exact=True,
        max_closure=max_cl,
    )


def score(ck, rows, budgets, folder, workers):
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / "scenes"
    dest.mkdir(exist_ok=True)
    protocol = {
        "checkpoint": data.sha(ck),
        "data_lock": data.sha(data.T / "data_lock.json"),
        "budgets": list(budgets),
        "program": data.sha(data.T / "evaluate.py"),
        "predictor_sha256": {
            p.name: data.sha(p)
            for p in sorted(data.T.glob("*.py"))
            if p.name not in ("report.py", "real_eval.py", "interface_check.py")
        },
        "roles": sorted({r["role"] for r in rows}),
    }
    if (folder / "protocol.json").is_file() and data.read(
        folder / "protocol.json"
    ) != protocol:
        raise ValueError("Score protocol changed")
    data.save(folder / "protocol.json", protocol)
    args = [(r, dest, budgets, True) for r in rows]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(ck,)) as pool:
        for i, _ in enumerate(pool.map(evaluate_one, args), 1):
            if i % 100 == 0:
                print(folder.name, i, len(rows), flush=True)
    out = summary(dest, rows, budgets)
    data.save(folder / "results.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=36)
    a = ap.parse_args()
    dev = data.split("development")
    selection = []
    for epoch in (1, 2, 3, 4):
        ck = data.T / "states" / f"epoch{epoch}.pt"
        d = score(
            ck, dev, [32, 128], data.T / "candidates" / f"epoch{epoch}", a.workers
        )
        selection.append(
            (
                d["all"]["position_hit_rate"][1],
                -d["all"]["total_vector_mean"][0],
                -epoch,
            )
        )
    best = -max(selection)[2]
    src = data.T / "states" / f"epoch{best}.pt"
    dst = data.T / "best.pt"
    if dst.exists() and data.sha(dst) != data.sha(src):
        raise RuntimeError("Release already frozen")
    shutil.copyfile(src, dst)
    lock = dict(
        checkpoint=str(dst.relative_to(data.R)),
        checkpoint_sha256=data.sha(dst),
        epoch=best,
        selection=selection,
        data_lock=data.sha(data.T / "data_lock.json"),
        code={p.name: data.sha(p) for p in sorted(data.T.glob("*.py"))},
        origin="random initialization and new train-only geometry/field priors",
        selection_rule="maximize development pooled source-position threshold hits over budgets 32/128; tie by total position mean then earlier epoch",
    )
    data.save(data.T / "release.json", lock)
    for role in ("development", "calibration", "test", "heldout_model"):
        d = score(
            dst,
            data.split(role),
            list(BUDGETS),
            data.T / "evaluation" / role,
            a.workers,
        )
        print(role, d["all"], flush=True)


if __name__ == "__main__":
    main()
