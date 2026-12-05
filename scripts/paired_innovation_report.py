"""Reduce closed Phase 3 endpoints to paired Train OOF and monitor diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from scripts.summarize_neural_readiness import CONFIG, CORE, read, sha, write
from src.model_competition.selection import coordinates
from src.models.ger_v0.public import BUDGETS


def checked(path, files, root):
    if sha(path) != files[path.relative_to(root).as_posix()]:
        raise ValueError(f"Changed endpoint file: {path.name}")
    return path


def support_moments(paths):
    values = []
    with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
        ge, r = a["ge"], a["r"]
        if not np.array_equal(ge, b["ge"]) or not np.array_equal(r, b["r"]):
            raise ValueError("Mismatched OOF targets")
        for fold in (0, 1):
            for n in BUDGETS:
                tag = f"f{fold}_n{n}_"
                keys = a[tag+"keys"]
                if not np.array_equal(keys, b[tag+"keys"]) or len(keys) != n:
                    raise ValueError("Mismatched support")
                q, load = keys.T
                groups = b[tag+"group"]
                unique, inverse = np.unique(q, return_inverse=True)
                low, high = np.full(len(unique), n), np.full(len(unique), -1)
                np.minimum.at(low, inverse, groups)
                np.maximum.at(high, inverse, groups)
                if (not np.array_equal(low, high) or len(unique) < 2
                        or len(np.unique(groups)) != min(5, len(unique))):
                    raise ValueError("Invalid configuration groups")
                for arm in (a, b):
                    delta = ge[q, load] - arm[tag+"support_ge"]
                    innovation = arm[tag+"d"]
                    error = delta[:, :6] + delta[:, 6:]
                    field = r[q, 0]
                    np.testing.assert_allclose(innovation, field+error, atol=1e-7, rtol=1e-6)
                    values.append(np.stack([v.mean(0) for v in (
                        innovation, innovation**2, delta[:, :6], delta[:, 6:],
                        error, field, error * field, error**2)]))
    return np.array(values).reshape(2, len(BUDGETS), 2, 8, 6).mean(0)


def endpoints(folder, workers, train_count):
    identity = read(folder/"config.json")
    pointer = read(folder / f"completed_{identity['config']['epochs']:03}.json")
    root = folder / pointer["path"]
    files = pointer["files"]
    meta = read(checked(root/"report.json", files, root))
    if meta["count"] != 2120 or meta["cross"]["count"] != 424:
        raise ValueError("Incomplete endpoint")
    modes = ("X6a", "X6b")
    pairs = [[checked(root/mode/f"oof_{i:05d}.npz", files, root) for mode in modes]
             for i in range(train_count)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        moments = np.mean(list(pool.map(support_moments, pairs, chunksize=4)), axis=0)
    result = dict(config=identity["config"], commit=identity["commit"], seed=identity["seed"],
                  endpoint_sha256=sha(root/"report.json"), full_seconds=meta["full_seconds"],
                  full_x6a=meta["full"], arms={})
    for idx, mode in enumerate(modes):
        with np.load(checked(root/(mode+"_monitor.npz"), files, root), allow_pickle=False) as f:
            if len(f["ids"]) != 424 or len(np.unique(f["ids"])) != 424:
                raise ValueError("Invalid panel scope")
            if idx == 0:
                ids, models, ge = f["ids"], f["models"], f["core"][..., :4]
            else:
                if not np.array_equal(ids, f["ids"]) or not np.array_equal(models, f["models"]):
                    raise ValueError("Mismatched monitor")
                np.testing.assert_allclose(ge, f["core"][..., :4], atol=1e-5, rtol=1e-5)
            metrics = coordinates(f["core"], np.full(424, 1/424))[0]
            expected = meta["cross" if idx else "monitor"]
            np.testing.assert_allclose(metrics, expected["monitor"] if idx else expected)
            cov = f["cov"].sum(0)
            denom = f["available"].sum(0)
            if np.any(denom == 0):
                raise ValueError("Missing covariance bin")
            frobenius = np.linalg.norm(cov/denom[..., None, None], axis=(-2,-1))
            arm = {key:f[key].mean(0).tolist() for key in
                   ("joint", "marginal_nll", "coverage", "width", "joint_coverage", "joint_width")}
            d, d2, g, e, error, field, product, error2 = moments[:,idx].transpose(1,0,2)
            arm.update(monitor_core=metrics.tolist(), covariance_error=frobenius.tolist(),
                       available_folds=(denom*2).tolist(), innovation_mean=d.tolist(),
                       innovation_variance=(d2-d*d).tolist(), g_bias=g.tolist(), e_bias=e.tolist(),
                       center_variance=(error2-error**2).tolist(),
                       center_field_covariance=(product-error*field).tolist())
            result["arms"][mode] = arm
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.key) != 64 or any(c not in "0123456789abcdef" for c in args.key):
        parser.error("Expected the configuration digest")
    folder = args.trials / args.key
    from scripts.summarize_neural_readiness import config_hash
    if config_hash(read(folder/"config.json")["config"]) != args.key:
        raise ValueError("Config digest mismatch")
    protocol = read(CONFIG/"protocol.json")
    result = endpoints(folder, args.workers, protocol["pilot"])
    result.update(config_sha256=args.key, protocol_sha256=sha(CONFIG/"protocol.json"),
                  train_oof=protocol["pilot"], monitor=424, full=2120, budgets=list(BUDGETS),
                  core_order=CORE, joint_order=["Joint NLL", "ES", "VS"],
                  covariance_order=["marginal","near","mid","far"], tasks=["A","B"],
                  levels=[.5,.8,.95], units=["mm"]*3+["rad"]*3,
                  bias_direction="true minus estimated", selection_eligible=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write(args.output, result)


if __name__ == "__main__":
    main()
