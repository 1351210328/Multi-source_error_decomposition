"""Engineering checks on a newly built train-role fixture without fitting or selection."""

import torch
import numpy as np
from . import data
from .bridge import episode, subsets, make_scene
from .fit import objective
from .model import SceneModel, predict


def main():
    torch.set_num_threads(1)
    torch.manual_seed(217)
    folder = (
        data.G
        if any((data.G / "receipts").glob("*.json"))
        else data.G / "pilots/world_identity"
    )
    row = next(
        r
        for r in data.split("train")
        if (folder / "receipts" / (r["scene_id"] + ".json")).exists()
    )
    sid = row["scene_id"]
    meta = data.read(folder / "scenes" / (sid + ".json"))
    robot = data.read(folder / "models" / (row["model"] + ".json"))
    with np.load(folder / "arrays" / (sid + ".npz")) as z:
        scene = make_scene(z, meta, robot)
    net = SceneModel()
    checks = []
    for budget in (8, 64, 256):
        splits = subsets(scene, budget, 1)
        seen = np.zeros(len(scene["pose"]), int)
        for si, qi in splits:
            seen[qi] += 1
        assert (seen == 1).all()
        a, b = splits[0]
        for prof in ("position_only", "full", "load_hidden", "mixed"):
            pack, y = episode(scene, a, b, prof)
            base = predict(net, pack, refine=False)
            out = predict(net, pack)
            assert torch.equal(base["total"], out["total"])
            assert torch.equal(base["parts"][:, :, 3:], out["parts"][:, :, 3:])
            close = float((out["total"] - out["parts"].sum(1)).abs().max().detach())
            assert close < 1e-8 and bool((out["parts"][:, 0, 3:] == 0).all())
            net.zero_grad()
            loss = objective(net, pack, y)
            loss.backward()
            assert torch.isfinite(loss) and all(
                p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()
            )
            if prof == "load_hidden":
                assert bool(
                    (out["mass_fraction"] >= 0).all()
                    and (out["mass_fraction"] <= 1).all()
                )
            if prof == "position_only":
                assert (
                    pack["support"]["group"].max() == -1
                    and pack["query"]["group"].max() == -1
                    and not pack["mask"].any()
                    and not pack["query"]["kg_mask"].any()
                    and not pack["angle_mask"].any()
                )
                alt = dict(
                    scene, group=scene["mass"] * 12 + 50, theta=scene["theta"] + 4
                )
                pub2, _ = episode(alt, a, b, prof)
                same = predict(net, pub2, refine=False)
                assert torch.equal(base["total"], same["total"])
            checks.append(
                dict(
                    budget=budget,
                    profile=prof,
                    loss=float(loss.detach()),
                    frozen_total_exact=True,
                    closure=close,
                    known_source_max_mm=(out["parts"][:, :3, :3] - y[:, :3, :3])
                    .abs()
                    .amax((0, 2))
                    .detach()
                    .tolist()
                    if prof == "full"
                    else None,
                )
            )
    data.save(
        data.T / "interface_smoke.json",
        {
            "stage": "untrained fixed random initialization; engineering input/gradient tests only",
            "scene": row,
            "rows": len(scene["pose"]),
            "checks": checks,
        },
    )
    print(
        "Fresh fixture interface checks passed",
        row["scene_id"],
        len(checks),
        flush=True,
    )


if __name__ == "__main__":
    main()
