"""Initialize a fresh neural model and train on every row of each training installation."""

import argparse, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.distributed as dist
from . import data
from .bridge import subsets, episode, stable
from .mechanics import scale_flex
from .model import SceneModel, predict


def prior_row(r):
    scene = data.load(r)
    g = scene["geom"]
    reach = g["reach"]
    rating = g["rating"]
    theta = scene["theta"].copy()
    theta[3:9] = np.deg2rad(theta[3:9]) * reach
    theta[9:] *= scale_flex(reach, rating)
    unk = scene["truth"][:, :, 3, :3]
    amp = np.maximum(np.max(np.abs(unk), axis=(0, 1)), 0.015)
    spec = data.read(data.G / "scenes" / (r["scene_id"] + ".json"))
    log_bound = np.log(
        np.maximum(np.asarray(spec["unknown_field"]["mean_amplitude_mm"]), 0.015)
    )
    return (
        [1.0, np.log(reach / 1000), np.log(rating)],
        theta,
        float(np.mean(np.log(amp))),
        scene["com"].mean(0),
        float(scene["masses"].mean() / rating),
        float(np.mean((scene["masses"] / rating) ** 2)),
        log_bound,
    )


def initialize():
    data.seal()
    items = data.split("train")
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(prior_row, items, chunksize=6))
    X, theta, amp, com, mass, msq, log_bound = map(np.stack, zip(*rows))
    ridge = np.eye(3) * 0.001
    fit = lambda y: np.linalg.solve(X.T @ X + ridge, X.T @ y)
    c = fit(theta)
    u = theta - X @ c
    # E log|N(0,1)| = -(EulerGamma+log 2)/2; the correction estimates a Gaussian scale.
    s = fit(np.log(np.maximum(np.abs(u), 0.005)) + 0.63518)
    return {
        "center_coef": c,
        "spread_coef": s,
        "amplitude_coef": fit(amp),
        "bound_coef": fit(log_bound),
        "bound_sd": np.maximum(
            np.sqrt(np.mean((log_bound - X @ fit(log_bound)) ** 2, axis=0)), 0.15
        ),
        "com_prior": com.mean(0),
        "mass_prior": mass.mean(),
        "mass_sd": np.sqrt(msq.mean() - mass.mean() ** 2),
    }


def objective(model, pub, target):
    o = predict(model, pub, refine=False, exact_mechanics=False)
    factor = target.new_tensor([1] * 3 + [np.pi / 180 * pub["reach"]] * 3)
    # pseudo-Huber risk in reach-equivalent mm; separately supervise source and sum on every row.
    rho = lambda res: (torch.sqrt(1.0 + res.square()) - 1.0).mean()
    return rho((o["total"] - target.sum(1)) * factor) + 0.7 * rho(
        (o["parts"] - target) * factor
    )


def work(rank, world, epochs):
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261121)
    torch.manual_seed(20261121)
    if world > 1:
        dist.init_process_group("gloo")
    files = data.split("train")
    model = SceneModel()
    if rank == 0:
        pr = data.read(data.T / "train_prior.json")
        if pr["data_lock"] != data.sha(data.T / "data_lock.json"):
            raise ValueError("Wrong prior corpus")
        for k, v in pr["coefficients"].items():
            getattr(model, k).copy_(torch.as_tensor(v))
    if world > 1:
        for p in model.state_dict().values():
            dist.broadcast(p, 0)
    out = data.T / "states"
    out.mkdir(exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0002)
    corpus = data.sha(data.T / "data_lock.json")
    config = data.sha(data.T / "training_protocol.json")
    start = 0
    resume = out / "resume.pt"
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        if ck["plan"] != data.PLAN_SHA or ck.get("corpus") != corpus or ck.get("training_config") != config:
            raise RuntimeError("Changed data")
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        start = ck["epoch"]
    for epoch in range(epochs):
        indices = rng.permutation(len(files))
        if epoch < start:
            continue
        begin = time.time()
        opt.param_groups[0]["lr"] = 0.0015 * (0.35 + 0.65 * (1 - epoch / epochs))
        sumloss = 0.0
        local_records = []
        step_log = []
        model.train()
        for group in range(0, len(files), world * 2):
            batch = indices[group : group + world * 2]
            idx = batch[rank::world]
            batch_loss = 0.0
            opt.zero_grad(set_to_none=True)
            for i in idx:
                rec = files[int(i)]
                s = data.load(rec)
                n = data.budget(rec, epoch)
                prof = data.profile(rec, epoch)
                split = subsets(s, n, stable(rec["scene_id"], epoch, "train"))
                visited = np.zeros(len(s["pose"]), dtype=np.uint8)
                num = 0
                fold_loss = 0.0
                for si, qi in split:
                    pub, targets = episode(
                        s, si, qi, prof, seed=stable(rec["scene_id"], epoch, "mask")
                    )
                    loss = objective(model, pub, targets)
                    w = len(qi) / len(s["pose"])
                    if not torch.isfinite(loss):
                        raise ArithmeticError("Nonfinite loss " + rec["scene_id"])
                    (loss * (w / len(batch))).backward()
                    fold_loss += float(loss.detach()) * w
                    visited[qi] += 1
                    num += len(qi)
                if not (visited == 1).all() or num != len(s["pose"]):
                    raise ArithmeticError("Every training row must be queried exactly once each epoch")
                sumloss += fold_loss
                batch_loss += fold_loss
                local_records.append([rec["scene_id"], num, n, prof])
            for p in model.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if world > 1:
                    dist.all_reduce(p.grad)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if not torch.isfinite(norm):
                raise ArithmeticError("Nonfinite gradient")
            opt.step()
            running = torch.tensor(batch_loss, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(running)
            if rank == 0:
                step_log.append(
                    dict(
                        step=len(step_log) + 1,
                        installations=len(batch),
                        mean_scene_loss=float(running) / len(batch),
                        gradient_norm_before_clip=float(norm),
                        lr=opt.param_groups[0]["lr"],
                    )
                )
        log = data.T / "ledger"
        log.mkdir(exist_ok=True)
        data.save(log / f"e{epoch + 1}_r{rank}.json", local_records)
        if world > 1:
            dist.barrier()
        if rank == 0:
            merged = [
                z
                for r in range(world)
                for z in data.read(log / f"e{epoch + 1}_r{r}.json")
            ]
            if sorted(v[0] for v in merged) != sorted(v["scene_id"] for v in files):
                raise ArithmeticError("Incomplete scene coverage")
            weights = {
                "state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "plan": data.PLAN_SHA, "corpus": corpus, "training_config": config,
            }
            tmp_epoch = out / f"epoch{epoch + 1}.tmp"
            torch.save(weights, tmp_epoch)
            tmp_epoch.replace(out / f"epoch{epoch + 1}.pt")
            torch.save(dict(weights, optimizer=opt.state_dict()), out / "resume.tmp")
            # Publish the resume point only after the per-epoch evidence is committed.
            stats = dict(
                epoch=epoch + 1,
                optimizer="AdamW",
                torch_version=torch.__version__,
                seed=20261121,
                world_processes=world,
                train_rows=sum(v[1] for v in merged),
                train_scenes=len(merged),
                mean_scene_loss=sum(
                    x["mean_scene_loss"] * x["installations"] for x in step_log
                )
                / len(merged),
                wall_seconds=time.time() - begin,
                weights_sha256=data.sha(out / f"epoch{epoch + 1}.pt"),
                steps=step_log,
            )
            data.save(log / f"e{epoch + 1}_training.json", stats)
            (out / "resume.tmp").replace(resume)
            print(
                "epoch",
                epoch + 1,
                "mean_scene_loss",
                stats["mean_scene_loss"],
                "scenes",
                len(merged),
                "rows",
                sum(v[1] for v in merged),
                "seconds",
                time.time() - begin,
                flush=True,
            )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--prior-only", action="store_true")
    args = ap.parse_args()
    if args.prior_only:
        torch.set_num_threads(1)
        pr = initialize()
        data.save(
            data.T / "train_prior.json",
            {
                "trained_scenes": len(data.split("train")),
                "data_lock": data.sha(data.T / "data_lock.json"),
                "coefficients": {k: np.asarray(v).tolist() for k, v in pr.items()},
            },
        )
    else:
        work(
            int(os.environ.get("RANK", 0)),
            int(os.environ.get("WORLD_SIZE", 1)),
            args.epochs,
        )
