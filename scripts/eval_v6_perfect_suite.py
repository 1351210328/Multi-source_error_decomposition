"""Publication-Grade Complete Frozen Test Evaluation Suite for GER-v6 (Perfect Paper Edition).

Strictly read-only evaluation on frozen Test-ID (1,060) & Test-OOD (2,400) covering:
  1. Table 1: 6-Model Progression Ladder x 5 Views @ b=512 + 2,000x Paired Bootstrap 95% CIs
     (V0_v6, DeepMLP_v6, Phys-LS_v6, Phys+MLP_v6, Phys_v6, Model_H_v6 3 seeds)
  2. Table 2: Complete 6-Module Ablations (ab1..ab6) x ALL 5 Views on Frozen Test-ID & Test-OOD
  3. Fig. 1:  13-Budget Learning Curves (b=8..512) + 8-Load Backlash Breakdown (b=128 vs b=512)
  4. Fig. 2:  Fixed-Budget Repeat Trade-off (R=1 vs R=2 vs R=3) + Module 5 Heteroscedastic
              Variance Spatial Alignment across TCP Reach-Radius Quartiles (Q1..Q4)
  5. Fig. 3:  4-Tier + 12 Unseen OOD Per-Model + G/E/R Multi-Source Decomposition Cross-Talk Matrix
  6. Table 3: Online Calibration Solve Latency (CPU & GPU ms at b=32, 128, 512) & Parameter Counts
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import ReadOnlyTestDatasetV6, RecordV6  # noqa: E402
from src.models.ger_phyj_v6.baselines_extra_v6 import (  # noqa: E402
    PhysLSBaselineV6,
    PhysMLPBaselineV6,
    PhysMLPPredictorV6,
)
from src.models.ger_phyj_v6.deep_baseline_v6 import (  # noqa: E402
    DeepMLPBaselineV6,
    DeepMLPPredictorV6,
)
from src.models.ger_phyj_v6.eval_v6 import (  # noqa: E402
    evaluate_split_v6,
    fmt_v6_row,
    paired_bootstrap_ci_v6,
    strip_raw_rows,
)
from src.models.ger_phyj_v6.phyj_v6 import PhyJDGPv6, PhyJPredictorV6  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import PhysBaselineV6, V0BaselineV6  # noqa: E402
from src.models.ger_phyj_v6.train_v6 import ALL_VIEWS_V6  # noqa: E402
from src.models.ger_v0.public import BUDGETS  # noqa: E402


# ---------------------------------------------------------------------------
# Predictor Factories (top-level picklable for ProcessPoolExecutor)
# ---------------------------------------------------------------------------
def _make_test_ds(ds_root: Path, manifest: Path, report_dir: Path) -> ReadOnlyTestDatasetV6:
    return ReadOnlyTestDatasetV6(ds_root, manifest_path=manifest, report_dir=report_dir)


def _make_v0(anchor: Path) -> V0BaselineV6:
    return V0BaselineV6(anchor)


def _make_phys_ls(anchor: Path) -> PhysLSBaselineV6:
    return PhysLSBaselineV6(anchor)


def _make_phys(anchor: Path) -> PhysBaselineV6:
    return PhysBaselineV6(anchor)


def _make_deep(ckpt: Path) -> DeepMLPPredictorV6:
    return DeepMLPPredictorV6(DeepMLPBaselineV6.load_checkpoint(ckpt, device="cpu"))


def _make_phys_mlp(ckpt: Path, anchor: Path) -> PhysMLPPredictorV6:
    return PhysMLPPredictorV6(PhysMLPBaselineV6.load_checkpoint(ckpt, device="cpu"), anchor)


def _make_phyj(ckpt: Path) -> PhyJPredictorV6:
    return PhyJPredictorV6(PhyJDGPv6.load_checkpoint(ckpt, device="cpu"))


def aggregate_seeds(seed_dicts: list[dict], budgets: tuple[int, ...]) -> dict:
    out = {}
    for b in budgets:
        bs = str(b)
        keys = list(seed_dicts[0]["metrics"][bs].keys())
        entry = {}
        for k in keys:
            vals = np.array([sd["metrics"][bs][k] for sd in seed_dicts], dtype=float)
            entry[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}
        out[bs] = entry
    return out


# ---------------------------------------------------------------------------
# Specialized Diagnostic Worker:
#   (A) 8-Load Backlash Breakdown (b=128 vs b=512)
#   (B) Module 5 Heteroscedastic Variance Spatial Alignment vs Reach Quartiles
#   (C) G/E/R Multi-Source Decomposition Cross-Talk / Leakage Matrix
# ---------------------------------------------------------------------------
_DIAG_CTX: dict = {}


def _init_diag_worker(predictor_factory, ds_factory, ref: dict) -> None:
    torch.set_num_threads(1)
    _DIAG_CTX["predictor"] = predictor_factory()
    _DIAG_CTX["ds"] = ds_factory()
    _DIAG_CTX["ref"] = ref


def _diag_one_record(job: tuple[RecordV6, str, tuple[int, ...]]) -> dict:
    rec, view, budgets = job
    ds: ReadOnlyTestDatasetV6 = _DIAG_CTX["ds"]
    pred_fn = _DIAG_CTX["predictor"]
    ref = _DIAG_CTX["ref"]
    ge_t_scale = float(ref["ge"][0])
    e_t_scale = float(ref["ge"][2])
    r_t_scale = float(ref["r"][0])

    grid = ds.grid(rec)
    truth = ds.test_labels(rec)
    ep = ds.episodes(rec, grid, repeats=1)[0]  # Fold 0 deterministic diagnostic

    q_ids, l_ids = ep.query[:, 0], ep.query[:, 1]
    n_loads = len(grid.loads)
    g_true = truth["G"][q_ids, l_ids]          # (Q, 6)
    e_true = truth["E"][q_ids, l_ids]          # (Q, 6)
    rm_true = truth["R_mean"][ep.configs]      # (M, 6)
    r_chol_true = truth["R_chol"][ep.configs]  # (M, 6, 6)
    r_cov_true = np.matmul(r_chol_true, r_chol_true.swapaxes(-1, -2))  # (M, 6, 6)
    # TCP reach radius (meters) per unique query config
    reach_m = np.linalg.norm(grid.nominal[ep.configs, 0, :3, 3], axis=-1)  # (M,)

    out = {"model": rec.model, "tier": rec.tier, "budgets": {}}
    for req in ep.public_requests(view, rec.directory, budgets=budgets):
        pred = pred_fn(req)
        b_key = str(len(req.support))
        g_err = pred.g_hat - g_true
        e_err = pred.e_hat - e_true
        r_err = pred.r_mean[pred.config_indices] - rm_true[pred.config_indices]

        # 1. Per-load breakdown of E_t^2, G_t^2, total pos_mm^2
        per_load_e2 = np.zeros(n_loads, dtype=np.float64)
        per_load_g2 = np.zeros(n_loads, dtype=np.float64)
        per_load_pos2 = np.zeros(n_loads, dtype=np.float64)
        tot_err = (pred.y_hat - (g_true + e_true + rm_true[pred.config_indices]))
        for l_idx in range(n_loads):
            mask = l_ids == l_idx
            if np.any(mask):
                per_load_e2[l_idx] = float(np.mean(np.sum(e_err[mask, :3] ** 2, axis=-1)) / (e_t_scale ** 2))
                per_load_g2[l_idx] = float(np.mean(np.sum(g_err[mask, :3] ** 2, axis=-1)) / (ge_t_scale ** 2))
                per_load_pos2[l_idx] = float(np.mean(np.sum(tot_err[mask, :3] ** 2, axis=-1)))

        # 2. Cross-talk 3x3 Gram matrix of normalized translational error vectors (G, E, R)
        # Flatten (Q, 3) into 1D vectors scaled by reference norms
        vg = (g_err[:, :3] / ge_t_scale).reshape(-1)
        ve = (e_err[:, :3] / e_t_scale).reshape(-1)
        vr = (r_err[:, :3] / r_t_scale).reshape(-1)
        V = np.stack((vg, ve, vr), axis=0)  # (3, 3Q)
        gram = (V @ V.T) / float(len(vg))   # (3, 3)

        # 3. Heteroscedastic arrival variance spatial alignment (for b == max(budgets))
        het_stats = None
        if len(req.support) == max(budgets):
            rep_cov = getattr(pred_fn, "last_rep_cov", None)
            if rep_cov is None:
                rep_cov = pred.r_marginal_cov
            true_tr_t = np.maximum(np.trace(r_cov_true[:, :3, :3], axis1=1, axis2=2), 1e-12)
            pred_tr_t = np.maximum(np.trace(rep_cov[:, :3, :3], axis1=1, axis2=2), 1e-12)
            true_tr_r = np.maximum(np.trace(r_cov_true[:, 3:, 3:], axis1=1, axis2=2), 1e-14)
            pred_tr_r = np.maximum(np.trace(rep_cov[:, 3:, 3:], axis1=1, axis2=2), 1e-14)

            # Log-determinant mismatch on 6x6 arrival covariance
            _, ld_true = np.linalg.slogdet(r_cov_true + 1e-12 * np.eye(6)[None])
            _, ld_pred = np.linalg.slogdet(rep_cov + 1e-12 * np.eye(6)[None])
            logdet_mae = float(np.mean(np.abs(ld_pred - ld_true)))

            # Spatial correlation within this installation (does variance track reach/pose?)
            x_t = np.log(true_tr_t)
            y_t = np.log(pred_tr_t)
            if np.std(y_t) > 1e-10 and np.std(x_t) > 1e-10:
                p_corr = float(pearsonr(x_t, y_t).statistic)
                s_corr = float(spearmanr(x_t, y_t).statistic)
            else:
                p_corr, s_corr = 0.0, 0.0

            # Quartiles of TCP reach within this robot
            qs = np.quantile(reach_m, [0.25, 0.50, 0.75])
            q_bins = np.digitize(reach_m, qs)  # 0, 1, 2, 3
            q_true_rms_t = np.zeros(4, dtype=np.float64)
            q_pred_rms_t = np.zeros(4, dtype=np.float64)
            q_true_rms_r = np.zeros(4, dtype=np.float64)
            q_pred_rms_r = np.zeros(4, dtype=np.float64)
            for bq in range(4):
                m_q = q_bins == bq
                if np.any(m_q):
                    q_true_rms_t[bq] = float(np.mean(true_tr_t[m_q]))
                    q_pred_rms_t[bq] = float(np.mean(pred_tr_t[m_q]))
                    q_true_rms_r[bq] = float(np.mean(true_tr_r[m_q]))
                    q_pred_rms_r[bq] = float(np.mean(pred_tr_r[m_q]))

            het_stats = {
                "pearson_log_tr_t": p_corr,
                "spearman_log_tr_t": s_corr,
                "logdet_mae": logdet_mae,
                "q_true_var_t": q_true_rms_t,
                "q_pred_var_t": q_pred_rms_t,
                "q_true_var_r": q_true_rms_r,
                "q_pred_var_r": q_pred_rms_r,
            }

        out["budgets"][b_key] = {
            "per_load_e2": per_load_e2,
            "per_load_g2": per_load_g2,
            "per_load_pos2": per_load_pos2,
            "gram": gram,
            "het": het_stats,
        }
    return out


def run_diagnostics(
    predictor_factory,
    ds_factory,
    records: list[RecordV6],
    ref: dict,
    *,
    view: str = "full",
    budgets: tuple[int, ...] = (128, 512),
    workers: int = 32,
) -> dict:
    jobs = [(r, view, budgets) for r in records]
    if workers <= 1:
        _init_diag_worker(predictor_factory, ds_factory, ref)
        rows = [_diag_one_record(j) for j in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_diag_worker,
            initargs=(predictor_factory, ds_factory, ref),
        ) as pool:
            rows = list(pool.map(_diag_one_record, jobs, chunksize=max(1, len(jobs) // (workers * 4))))

    # Model-stratified aggregation
    by_model: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    load_pcts = ["0%", "5%", "10%", "20%", "35%", "50%", "65%", "80%"]
    res = {"view": view, "n_installations": len(rows), "n_models": len(by_model), "budgets": {}}
    for b in budgets:
        bk = str(b)
        e2_m = np.mean([np.mean([r["budgets"][bk]["per_load_e2"] for r in rs], axis=0) for rs in by_model.values()], axis=0)
        g2_m = np.mean([np.mean([r["budgets"][bk]["per_load_g2"] for r in rs], axis=0) for rs in by_model.values()], axis=0)
        p2_m = np.mean([np.mean([r["budgets"][bk]["per_load_pos2"] for r in rs], axis=0) for rs in by_model.values()], axis=0)
        gram_m = np.mean([np.mean([r["budgets"][bk]["gram"] for r in rs], axis=0) for rs in by_model.values()], axis=0)

        diag_sd = np.sqrt(np.maximum(np.diag(gram_m), 1e-12))
        corr_m = gram_m / np.outer(diag_sd, diag_sd)

        b_out = {
            "per_load": {
                lbl: {
                    "E_t": float(np.sqrt(max(e2_m[i], 0.0))),
                    "G_t": float(np.sqrt(max(g2_m[i], 0.0))),
                    "pos_mm": float(np.sqrt(max(p2_m[i], 0.0))),
                }
                for i, lbl in enumerate(load_pcts)
            },
            "crosstalk": {
                "labels": ["G_err", "E_err", "R_err"],
                "gram_cov": gram_m.tolist(),
                "corr_matrix": corr_m.tolist(),
                "corr_GE": float(corr_m[0, 1]),
                "corr_GR": float(corr_m[0, 2]),
                "corr_ER": float(corr_m[1, 2]),
            },
        }
        if b == max(budgets):
            p_corr = float(np.mean([np.mean([r["budgets"][bk]["het"]["pearson_log_tr_t"] for r in rs]) for rs in by_model.values()]))
            s_corr = float(np.mean([np.mean([r["budgets"][bk]["het"]["spearman_log_tr_t"] for r in rs]) for rs in by_model.values()]))
            ld_mae = float(np.mean([np.mean([r["budgets"][bk]["het"]["logdet_mae"] for r in rs]) for rs in by_model.values()]))
            qt_t = np.mean([np.mean([r["budgets"][bk]["het"]["q_true_var_t"] for r in rs], axis=0) for rs in by_model.values()], axis=0)
            qp_t = np.mean([np.mean([r["budgets"][bk]["het"]["q_pred_var_t"] for r in rs], axis=0) for rs in by_model.values()], axis=0)
            qt_r = np.mean([np.mean([r["budgets"][bk]["het"]["q_true_var_r"] for r in rs], axis=0) for rs in by_model.values()], axis=0)
            qp_r = np.mean([np.mean([r["budgets"][bk]["het"]["q_pred_var_r"] for r in rs], axis=0) for rs in by_model.values()], axis=0)
            b_out["heteroscedastic_alignment"] = {
                "pearson_log_tr_t": p_corr,
                "spearman_log_tr_t": s_corr,
                "logdet_mae": ld_mae,
                "reach_quartiles": {
                    f"Q{i+1}": {
                        "true_rms_t_mm": float(np.sqrt(max(qt_t[i], 0.0))),
                        "pred_rms_t_mm": float(np.sqrt(max(qp_t[i], 0.0))),
                        "true_rms_r_mrad": float(1000.0 * np.sqrt(max(qt_r[i], 0.0))),
                        "pred_rms_r_mrad": float(1000.0 * np.sqrt(max(qp_r[i], 0.0))),
                    }
                    for i in range(4)
                },
            }
        res["budgets"][bk] = b_out
    return res


# ---------------------------------------------------------------------------
# Table 3: Online Inference Latency & Parameter Count Benchmark
# ---------------------------------------------------------------------------
def benchmark_latency(
    ds: ReadOnlyTestDatasetV6,
    sample_records: list[RecordV6],
    anchor: Path,
    deep_ckpt: Path | None,
    phys_mlp_ckpt: Path | None,
    phyj_ckpt: Path | None,
    gpu_device: str = "cuda:0",
) -> dict:
    # Preload 12 requests per budget (one from each of 12 OOD models)
    budgets = (32, 128, 512)
    reqs_by_b: dict[int, list] = {b: [] for b in budgets}
    for rec in sample_records:
        grid = ds.grid(rec)
        ep = ds.episodes(rec, grid, repeats=1)[0]
        for req in ep.public_requests("full", rec.directory, budgets=budgets):
            reqs_by_b[len(req.support)].append(req)

    def _time_predictor(pred_fn, use_cuda: bool = False) -> dict:
        out = {}
        for b in budgets:
            # Warmup
            _ = pred_fn(reqs_by_b[b][0])
            if use_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            times_ms = []
            for req in reqs_by_b[b]:
                t0 = time.perf_counter()
                _ = pred_fn(req)
                if use_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(times_ms, dtype=np.float64)
            out[str(b)] = {
                "median_ms": float(np.median(arr)),
                "mean_ms": float(np.mean(arr)),
                "p95_ms": float(np.percentile(arr, 95)),
            }
        return out

    results = {}
    for name, fn, n_params in [
        ("V0_v6", V0BaselineV6(anchor), 0),
        ("Phys-LS_v6", PhysLSBaselineV6(anchor), 0),
        ("Phys_v6", PhysBaselineV6(anchor), 0),
    ]:
        results[name] = {"num_parameters": n_params, "cpu_ms": _time_predictor(fn, False)}

    has_gpu = torch.cuda.is_available() and gpu_device.startswith("cuda")
    if deep_ckpt and deep_ckpt.exists():
        m_cpu = DeepMLPBaselineV6.load_checkpoint(deep_ckpt, device="cpu")
        entry = {"num_parameters": sum(p.numel() for p in m_cpu.parameters()), "cpu_ms": _time_predictor(DeepMLPPredictorV6(m_cpu), False)}
        if has_gpu:
            m_gpu = DeepMLPBaselineV6.load_checkpoint(deep_ckpt, device=gpu_device)
            entry["gpu_ms"] = _time_predictor(DeepMLPPredictorV6(m_gpu), True)
        results["DeepMLP_v6"] = entry

    if phys_mlp_ckpt and phys_mlp_ckpt.exists():
        m_cpu = PhysMLPBaselineV6.load_checkpoint(phys_mlp_ckpt, device="cpu")
        entry = {"num_parameters": sum(p.numel() for p in m_cpu.parameters()), "cpu_ms": _time_predictor(PhysMLPPredictorV6(m_cpu, anchor), False)}
        if has_gpu:
            m_gpu = PhysMLPBaselineV6.load_checkpoint(phys_mlp_ckpt, device=gpu_device)
            entry["gpu_ms"] = _time_predictor(PhysMLPPredictorV6(m_gpu, anchor), True)
        results["Phys+MLP_v6"] = entry

    if phyj_ckpt and phyj_ckpt.exists():
        m_cpu = PhyJDGPv6.load_checkpoint(phyj_ckpt, device="cpu")
        entry = {"num_parameters": sum(p.numel() for p in m_cpu.parameters()), "cpu_ms": _time_predictor(PhyJPredictorV6(m_cpu), False)}
        if has_gpu:
            m_gpu = PhyJDGPv6.load_checkpoint(phyj_ckpt, device=gpu_device)
            entry["gpu_ms"] = _time_predictor(PhyJPredictorV6(m_gpu), True)
        results["Model_H_v6"] = entry

    return results


# ---------------------------------------------------------------------------
# Main Complete Frozen Evaluation Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/split_manifest_v6.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--gpu-device", default="cuda:0")
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    artifacts = args.exp_root / "artifacts"
    ref = json.loads((artifacts / "reference_v6.json").read_text(encoding="utf-8"))
    anchor = artifacts / "phys_anchor_v6.npz"

    ds_factory = partial(_make_test_ds, args.dataset, args.manifest, args.report_dir)
    ds = ds_factory()
    splits = {
        "Test-ID": (ds.records("Test-ID"), 1001),
        "Test-OOD": (ds.records("Test-OOD"), 2002),
    }

    deep_ckpt = artifacts / "deep_mlp_v6/best.pt"
    phys_mlp_ckpt = artifacts / "phys_mlp_v6/best.pt"
    seed_ckpts = {
        f"seed_{s}": args.exp_root / f"phyj_v6_formal/seed_{s}/best.pt"
        for s in (17, 29, 43)
        if (args.exp_root / f"phyj_v6_formal/seed_{s}/best.pt").exists()
    }
    ab_names = (
        "H_v6_ab1_no_hyperprior",
        "H_v6_ab2_single_gn",
        "H_v6_ab3_no_eb",
        "H_v6_ab4_no_joint_marg",
        "H_v6_ab5_no_het_rep",
        "H_v6_ab6_no_noload_phys",
    )
    ab_ckpts = {
        name: args.exp_root / f"ablations/{name}/best.pt"
        for name in ab_names
        if (args.exp_root / f"ablations/{name}/best.pt").exists()
    }
    print(
        f"Discovered: DeepMLP={deep_ckpt.exists()} | Phys+MLP={phys_mlp_ckpt.exists()} | "
        f"seeds={list(seed_ckpts)} | ablations={list(ab_ckpts)}",
        flush=True,
    )

    summary = {
        "version": "6.1.0-perfect-paper",
        "splits": {k: len(v[0]) for k, v in splits.items()},
        "views_b512": {"Test-ID": {}, "Test-OOD": {}},
        "phyj_v6_3seed_mean_std": {"Test-ID": {}, "Test-OOD": {}},
        "bootstrap_full_b512": {"Test-ID": {}, "Test-OOD": {}},
        "budget_curves_full": {"Test-ID": {}, "Test-OOD": {}},
        "ablations_all5views_b512": {"Test-ID": {}, "Test-OOD": {}},
        "repeat_tradeoff_full": {"Test-ID": {}, "Test-OOD": {}},
        "diagnostics": {"Test-ID": {}, "Test-OOD": {}},
        "latency_benchmark": {},
    }

    for split_name, (recs, rtag) in splits.items():
        print(f"\n================ {split_name} ({len(recs)} installs): Table 1 — 6 Models x 5 Views @ b=512 ================", flush=True)
        raw_full_cache = {}

        base_factories: dict = {
            "V0_v6": partial(_make_v0, anchor),
            "Phys-LS_v6": partial(_make_phys_ls, anchor),
            "Phys_v6": partial(_make_phys, anchor),
        }
        if deep_ckpt.exists():
            base_factories["DeepMLP_v6"] = partial(_make_deep, deep_ckpt)
        if phys_mlp_ckpt.exists():
            base_factories["Phys+MLP_v6"] = partial(_make_phys_mlp, phys_mlp_ckpt, anchor)

        for m_name, fac in base_factories.items():
            summary["views_b512"][split_name][m_name] = {}
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                if view == "full":
                    raw_full_cache[m_name] = ev
                summary["views_b512"][split_name][m_name][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {m_name:11s} {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        # Model H_v6 3 formal seeds across all 5 views
        seed_view_evals = {v: [] for v in ALL_VIEWS_V6}
        for s_name, ckpt in seed_ckpts.items():
            m_key = f"Model_H_v6_{s_name}"
            summary["views_b512"][split_name][m_key] = {}
            fac = partial(_make_phyj, ckpt)
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                if view == "full" and s_name == "seed_17":
                    raw_full_cache["Model_H_v6_seed_17"] = ev
                seed_view_evals[view].append(strip_raw_rows(ev))
                summary["views_b512"][split_name][m_key][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {m_key:18s} {view:14s}] ({ev['seconds']:.1f}s) | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        if seed_ckpts:
            for view in ALL_VIEWS_V6:
                summary["phyj_v6_3seed_mean_std"][split_name][view] = aggregate_seeds(seed_view_evals[view], (512,))

        # 2,000x Model-Stratified Paired Bootstrap vs ALL 5 baselines
        if "Model_H_v6_seed_17" in raw_full_cache:
            for comp_name in ("Phys_v6", "Phys+MLP_v6", "Phys-LS_v6", "DeepMLP_v6", "V0_v6"):
                if comp_name in raw_full_cache:
                    ci = paired_bootstrap_ci_v6(
                        raw_full_cache["Model_H_v6_seed_17"], raw_full_cache[comp_name],
                        budget_index=0, n_boot=2000,
                    )
                    summary["bootstrap_full_b512"][split_name][f"H_v6_vs_{comp_name}"] = ci
                    print(
                        f"  [Bootstrap {split_name} H_v6 vs {comp_name:11s}] "
                        f"dG_t={ci['G_t']['diff']:+.4f} | dE_t={ci['E_t']['diff']:+.4f} | "
                        f"dPos={ci['position_mm']['diff']:+.4f}mm | djNLL={ci['joint_nll']['diff']:+.4f} | dKL={ci['field_kl']['diff']:+.4f}",
                        flush=True,
                    )

        # Table 2: Complete 6-Module Ablations x ALL 5 Views on Frozen Test
        print(f"\n================ {split_name}: Table 2 — 6 Ablations x ALL 5 Views @ b=512 ================", flush=True)
        for ab_name, ckpt in ab_ckpts.items():
            summary["ablations_all5views_b512"][split_name][ab_name] = {}
            fac = partial(_make_phyj, ckpt)
            for view in ALL_VIEWS_V6:
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view=view, budgets=(512,), workers=args.workers, role_tag=rtag
                )
                summary["ablations_all5views_b512"][split_name][ab_name][view] = strip_raw_rows(ev)
                print(f"  [{split_name} {ab_name:24s} {view:14s}] | {fmt_v6_row(ev['metrics']['512'])}", flush=True)

        # Fig. 1: 13-Budget Learning Curve (full)
        print(f"\n================ {split_name}: Fig. 1 — 13-Budget Learning Curves (full) ================", flush=True)
        curve_models = [
            ("Phys-LS_v6", partial(_make_phys_ls, anchor)),
            ("Phys_v6", partial(_make_phys, anchor)),
        ]
        if deep_ckpt.exists():
            curve_models.append(("DeepMLP_v6", partial(_make_deep, deep_ckpt)))
        if phys_mlp_ckpt.exists():
            curve_models.append(("Phys+MLP_v6", partial(_make_phys_mlp, phys_mlp_ckpt, anchor)))
        if "seed_17" in seed_ckpts:
            curve_models.append(("Model_H_v6_seed_17", partial(_make_phyj, seed_ckpts["seed_17"])))
        for c_name, fac in curve_models:
            ev = evaluate_split_v6(
                fac, ds_factory, recs, ref, view="full", budgets=BUDGETS, workers=args.workers, role_tag=rtag
            )
            summary["budget_curves_full"][split_name][c_name] = strip_raw_rows(ev)
            print(f"  [Curve {split_name} {c_name:18s}] ({ev['seconds']:.1f}s) done.", flush=True)

        # Fig. 2a: Fixed-Budget Repeat Trade-off (R=1 vs R=2 vs R=3 at b=48, 96, 192, 384)
        print(f"\n================ {split_name}: Fig. 2a — Repeat Trade-off (R=1,2,3) ================", flush=True)
        rep_budgets = (48, 96, 192, 384)
        rep_models = [("Phys_v6", partial(_make_phys, anchor))]
        if "H_v6_ab5_no_het_rep" in ab_ckpts:
            rep_models.append(("H_v6_ab5_no_het_rep", partial(_make_phyj, ab_ckpts["H_v6_ab5_no_het_rep"])))
        if "seed_17" in seed_ckpts:
            rep_models.append(("Model_H_v6_seed_17", partial(_make_phyj, seed_ckpts["seed_17"])))
        for r_name, fac in rep_models:
            summary["repeat_tradeoff_full"][split_name][r_name] = {}
            for r_cnt in (1, 2, 3):
                ev = evaluate_split_v6(
                    fac, ds_factory, recs, ref, view="full", budgets=rep_budgets,
                    workers=args.workers, role_tag=rtag, repeats=r_cnt,
                )
                summary["repeat_tradeoff_full"][split_name][r_name][f"R{r_cnt}"] = strip_raw_rows(ev)
                print(
                    f"  [Repeat {split_name} {r_name:20s} R={r_cnt}] b=192: {fmt_v6_row(ev['metrics']['192'])}",
                    flush=True,
                )

        # Fig. 1b / 2b / 3b: 8-Load Backlash + Heteroscedastic Variance Alignment + Cross-Talk Matrix
        print(f"\n================ {split_name}: Diagnostics (8-Load Backlash, Heteroscedastic Alignment, Cross-Talk) ================", flush=True)
        diag_models = [
            ("Phys-LS_v6", partial(_make_phys_ls, anchor), ("full", "no_orientation")),
            ("Phys_v6", partial(_make_phys, anchor), ("full", "no_orientation")),
        ]
        if deep_ckpt.exists():
            diag_models.append(("DeepMLP_v6", partial(_make_deep, deep_ckpt), ("full",)))
        if phys_mlp_ckpt.exists():
            diag_models.append(("Phys+MLP_v6", partial(_make_phys_mlp, phys_mlp_ckpt, anchor), ("full", "no_load")))
        if "H_v6_ab5_no_het_rep" in ab_ckpts:
            diag_models.append(("H_v6_ab5_no_het_rep", partial(_make_phyj, ab_ckpts["H_v6_ab5_no_het_rep"]), ("full",)))
        if "seed_17" in seed_ckpts:
            diag_models.append(("Model_H_v6_seed_17", partial(_make_phyj, seed_ckpts["seed_17"]), ("full", "no_orientation", "no_load")))

        for d_name, fac, d_views in diag_models:
            summary["diagnostics"][split_name][d_name] = {}
            for dv in d_views:
                bs = (128, 512) if dv == "full" else (512,)
                diag = run_diagnostics(fac, ds_factory, recs, ref, view=dv, budgets=bs, workers=args.workers)
                summary["diagnostics"][split_name][d_name][dv] = diag
                ct = diag["budgets"]["512"]["crosstalk"]
                het = diag["budgets"]["512"].get("heteroscedastic_alignment", {})
                print(
                    f"  [Diag {split_name} {d_name:20s} {dv:14s}] "
                    f"corr(GE/GR/ER)=({ct['corr_GE']:+.3f}/{ct['corr_GR']:+.3f}/{ct['corr_ER']:+.3f}) | "
                    f"het_pearson={het.get('pearson_log_tr_t', 0.0):+.3f} spearman={het.get('spearman_log_tr_t', 0.0):+.3f} "
                    f"logdet_mae={het.get('logdet_mae', 0.0):.3f}",
                    flush=True,
                )

        # Save incremental checkpoint JSON after each split completes
        out_json = out / "ger_v6_perfect_summary.json"
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Table 3: Online Calibration Solve Latency Benchmark (12 distinct OOD models)
    print("\n================ Table 3: Online Calibration Solve Latency Benchmark ================", flush=True)
    ood_recs = splits["Test-OOD"][0]
    seen_m = set()
    sample_12 = []
    for r in ood_recs:
        if r.model not in seen_m:
            seen_m.add(r.model)
            sample_12.append(r)
    summary["latency_benchmark"] = benchmark_latency(
        ds, sample_12, anchor,
        deep_ckpt if deep_ckpt.exists() else None,
        phys_mlp_ckpt if phys_mlp_ckpt.exists() else None,
        seed_ckpts.get("seed_17"),
        gpu_device=args.gpu_device,
    )
    for k, v in summary["latency_benchmark"].items():
        c = v["cpu_ms"]
        g_str = ""
        if "gpu_ms" in v:
            g = v["gpu_ms"]
            g_str = f" | GPU(32/128/512)={g['32']['median_ms']:.1f}/{g['128']['median_ms']:.1f}/{g['512']['median_ms']:.1f}ms"
        print(
            f"  [Latency {k:12s}] params={v['num_parameters']:9,d} | "
            f"CPU(32/128/512)={c['32']['median_ms']:.1f}/{c['128']['median_ms']:.1f}/{c['512']['median_ms']:.1f}ms{g_str}",
            flush=True,
        )

    out_json = out / "ger_v6_perfect_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete GER-v6 perfect-paper benchmark JSON -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
