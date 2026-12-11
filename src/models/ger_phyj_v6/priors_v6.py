"""Train-only reference scales, global physics prior, V0_v6 baseline, and Phys_v6 baseline.

All fitting strictly uses GER-v6 Train (7,420 installations, 53 ID models) and never touches
Validation or Test splits.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky
from scipy.spatial.distance import cdist, pdist

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log  # noqa: E402
from src.ger_v6.data_v6 import ProductionV6, RecordV6, UnifiedRequestV6  # noqa: E402
from src.ger_v6.metrics_v6 import UnifiedPredictionV6  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import extract_chainless_features  # noqa: E402
from src.models.ger_phyj.robot_graph import extract_robot_graph  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402


def matern32_ard_np(a: np.ndarray, b: np.ndarray, length: np.ndarray) -> np.ndarray:
    xa = a / length[None, :]
    xb = b / length[None, :]
    d = cdist(xa, xb, metric="euclidean")
    u = np.sqrt(3.0) * d
    return (1.0 + u) * np.exp(-u)


def _safe_scale(std: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Prevent OOD feature division explosion on near-constant rotation/binary entries."""
    return np.maximum(np.asarray(std, dtype=np.float64), floor)


def _extract_public_span(robot: Robot, q_sup: np.ndarray) -> np.ndarray:
    if robot.limits is not None:
        span = np.ptp(np.asarray(robot.limits, dtype=np.float64), axis=1)
        if np.all(span > 1e-6):
            return span
    return np.full(6, 2.0 * np.pi, dtype=np.float64)


# ---------------------------------------------------------------------------
# Parallel Train-only Statistics, Global Physics Anchor & V0 Linear Fit
# ---------------------------------------------------------------------------
_FIT_DS: ProductionV6 | None = None


def _init_fit_worker(ds_root: str, manifest_path: str, report_dir: str) -> None:
    global _FIT_DS
    _FIT_DS = ProductionV6(
        Path(ds_root),
        manifest_path=Path(manifest_path),
        report_dir=Path(report_dir),
    )


def _process_train_record(rec: RecordV6) -> dict:
    assert _FIT_DS is not None
    grid = _FIT_DS.grid(rec, observations=False)
    truth = _FIT_DS.train_labels(rec)
    robot = Robot.from_public(grid.robot)

    g = truth["G"]            # (400, 8, 6)
    e = truth["E"]            # (400, 8, 6)
    r = truth["R"]            # (400, 8, 3, 6)
    r_mean = truth["R_mean"]  # (400, 6)
    r_chol = truth["R_chol"]  # (400, 6, 6)

    # 1. Pooled squared moments for reference normalization scales
    ge_sq = np.r_[(g ** 2).mean(axis=(0, 1)), (e ** 2).mean(axis=(0, 1))]  # (12,)
    r_sq = (r ** 2).mean(axis=(0, 1, 2))                                   # (6,)
    rm_sq = (r_mean ** 2).mean(axis=0)                                     # (6,)
    r_cov_diag = np.einsum("nij,nij->ni", r_chol, r_chol).mean(axis=0)     # (6,)

    # 2. Normalized pairwise joint distances (subsampled 120 configs for fast exact quantiles)
    span = np.ptp(grid.robot["joint_limits_rad"]["value"], axis=1)
    q_u = grid.q / span
    dists = pdist(q_u[:120])

    # 3. Fit exact 48-DoF physical parameters z_I on this Train installation's true (G, E)
    nq, nl = g.shape[:2]
    q_rep = np.repeat(grid.q, nl, axis=0)
    m_rep = np.tile(grid.loads, nq)
    c_rep = np.tile(grid.com, (nq, 1))
    design, mode, _ = build_basis(robot, q_rep, m_rep, c_rep)
    assert design is not None and mode == "full"

    # Weighted ridge fit separately for G (42) and E (6) in chart units
    w_ax = np.array([1.0, 1.0, 1.0, 1000.0, 1000.0, 1000.0], dtype=np.float64)
    Bg = (design[:, :, :GEOMETRY_DIM] * w_ax[None, :, None]).reshape(-1, GEOMETRY_DIM)
    yg = (g.reshape(-1, 6) * w_ax[None, :]).reshape(-1)
    zg = np.linalg.solve(Bg.T @ Bg + 1e-4 * np.eye(GEOMETRY_DIM), Bg.T @ yg)

    Be = (design[:, :, GEOMETRY_DIM:] * w_ax[None, :, None]).reshape(-1, 6)
    ye = (e.reshape(-1, 6) * w_ax[None, :]).reshape(-1)
    ze = np.linalg.solve(Be.T @ Be + 1e-4 * np.eye(6), Be.T @ ye)
    z_inst = np.r_[zg, ze]

    # Basis discrepancy (includes lost-motion nonlinearity on E & second-order SE(3) curvature)
    g_fit = np.einsum("nab,b->na", design[:, :, :GEOMETRY_DIM], zg)
    e_fit = np.einsum("nab,b->na", design[:, :, GEOMETRY_DIM:], ze)
    g_res_sq = ((g.reshape(-1, 6) - g_fit) ** 2).mean(axis=0)
    e_res_sq = ((e.reshape(-1, 6) - e_fit) ** 2).mean(axis=0)

    # 4. Compact chainless feature moments for V0 linear regression (subsample 40 configs x 8 loads)
    q_sub = np.repeat(grid.q[:40], nl, axis=0)
    nom_sub = grid.nominal[:40].reshape(-1, 4, 4)
    m_sub = np.tile(grid.loads, 40)
    c_sub = np.tile(grid.com, (40, 1))
    rating = float(grid.robot["payload_rating_kg"]["value"])
    rx, _ = extract_chainless_features(q_sub, nom_sub, m_sub, c_sub, rating)
    rx64 = rx.astype(np.float64)
    g_sub = g[:40].reshape(-1, 6)
    e_sub = e[:40].reshape(-1, 6)

    return {
        "model": rec.model,
        "tier": rec.tier,
        "ge_sq": ge_sq,
        "r_sq": r_sq,
        "rm_sq": rm_sq,
        "r_cov_diag": r_cov_diag,
        "dists_q": np.quantile(dists, [1.0 / 3.0, 2.0 / 3.0]),
        "z_inst": z_inst,
        "g_res_sq": g_res_sq,
        "e_res_sq": e_res_sq,
        "rx_sum": rx64.sum(axis=0),
        "rx_sq": (rx64 ** 2).sum(axis=0),
        "rx_n": len(rx64),
        "xtx": rx64.T @ rx64,
        "xtg": rx64.T @ g_sub,
        "xte": rx64.T @ e_sub,
        "g_sum": g_sub.sum(axis=0),
        "e_sum": e_sub.sum(axis=0),
    }


def fit_train_artifacts_v6(
    ds_root: Path,
    out_dir: Path,
    *,
    manifest_path: Path = ROOT / "configs/split_manifest_v6.json",
    report_dir: Path = ROOT / "reports/ger_v6_formal",
    workers: int = 32,
) -> dict:
    """Compute all Train-only normalization scales, physics prior anchors, graph stats & V0 weights."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ProductionV6(ds_root, manifest_path=manifest_path, report_dir=report_dir)
    train_recs = ds.records("Train")
    if len(train_recs) != 7420:
        raise ValueError(f"Expected 7420 Train records, got {len(train_recs)}")

    # Fit robot graph standardization stats over the 53 Train robots (unique signatures)
    seen_sigs = set()
    node_list, edge_list = [], []
    for rec in train_recs:
        if rec.signature not in seen_sigs:
            seen_sigs.add(rec.signature)
            robot = Robot.from_public(ds.assets[rec.signature])
            n, e = extract_robot_graph(robot)
            node_list.append(n)
            edge_list.append(e)
    nodes_all = np.concatenate(node_list, axis=0)
    edges_all = np.concatenate(edge_list, axis=0)
    graph_stats = {
        "node_center": nodes_all.mean(axis=0).tolist(),
        "node_scale": _safe_scale(nodes_all.std(axis=0), floor=1e-3).tolist(),
        "edge_center": edges_all.mean(axis=0).tolist(),
        "edge_scale": _safe_scale(edges_all.std(axis=0), floor=1e-3).tolist(),
    }

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_fit_worker,
        initargs=(str(ds_root), str(manifest_path), str(report_dir)),
    ) as pool:
        results = list(pool.map(_process_train_record, train_recs))

    # Model-stratified pooling across the 53 Train models
    by_model: dict[str, list[dict]] = {}
    for item in results:
        by_model.setdefault(item["model"], []).append(item)
    if len(by_model) != 53:
        raise ValueError(f"Expected 53 Train models, got {len(by_model)}")

    ge_pooled = np.mean([np.mean([x["ge_sq"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    r_pooled = np.mean([np.mean([x["r_sq"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    rm_pooled = np.mean([np.mean([x["rm_sq"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    rcov_pooled = np.mean([np.mean([x["r_cov_diag"] for x in rows], axis=0) for rows in by_model.values()], axis=0)
    cuts = np.mean([np.mean([x["dists_q"] for x in rows], axis=0) for rows in by_model.values()], axis=0)

    ge_scales_3d = np.sqrt(ge_pooled.reshape(4, 3).sum(axis=1))
    r_scales_3d = np.sqrt(r_pooled.reshape(2, 3).sum(axis=1))
    reference = {
        "version": "6.0.0",
        "train_installations": len(train_recs),
        "train_models": len(by_model),
        "ge": ge_scales_3d.tolist(),
        "r": r_scales_3d.tolist(),
        "axis": np.sqrt(r_pooled).tolist(),
        "ge_axis": np.sqrt(ge_pooled).tolist(),
        "r_mean_axis": np.sqrt(rm_pooled).tolist(),
        "r_arrival_axis": np.sqrt(rcov_pooled).tolist(),
        "cuts": cuts.tolist(),
    }

    # Global empirical physics prior (mean [48], chol [48, 48]) over all 7,420 Train installations
    z_all = np.stack([x["z_inst"] for x in results], axis=0)  # (7420, 48)
    phys_mean = np.zeros(48, dtype=np.float64)
    phys_mean[GEOMETRY_DIM:] = np.maximum(z_all[:, GEOMETRY_DIM:].mean(axis=0), 1e-4)
    z_centered = z_all - phys_mean[None, :]
    cov_g = (z_centered[:, :GEOMETRY_DIM].T @ z_centered[:, :GEOMETRY_DIM]) / len(z_all)
    cov_g = 0.5 * (cov_g + cov_g.T) + 1e-6 * np.eye(GEOMETRY_DIM)
    cov_e = (z_centered[:, GEOMETRY_DIM:].T @ z_centered[:, GEOMETRY_DIM:]) / len(z_all)
    cov_e = 0.5 * (cov_e + cov_e.T) + 1e-6 * np.eye(6)
    phys_cov = np.zeros((48, 48), dtype=np.float64)
    phys_cov[:GEOMETRY_DIM, :GEOMETRY_DIM] = cov_g
    phys_cov[GEOMETRY_DIM:, GEOMETRY_DIM:] = cov_e
    phys_chol = cholesky(phys_cov, lower=True)

    g_res_var = np.mean([x["g_res_sq"] for x in results], axis=0)
    e_res_var = np.mean([x["e_res_sq"] for x in results], axis=0)

    # Fit V0 linear prior on standardized 35-dim chainless features (safe floor >= 1e-3!)
    rx_n = sum(x["rx_n"] for x in results)
    rx_mean = sum(x["rx_sum"] for x in results) / rx_n
    rx_var = np.maximum(sum(x["rx_sq"] for x in results) / rx_n - rx_mean ** 2, 0.0)
    rx_sd = _safe_scale(np.sqrt(rx_var), floor=1e-3)

    # Convert raw X^T X, X^T Y to standardized design normal equations
    xtx_raw = sum(x["xtx"] for x in results)
    xtg_raw = sum(x["xtg"] for x in results)
    xte_raw = sum(x["xte"] for x in results)
    g_mean = sum(x["g_sum"] for x in results) / rx_n
    e_mean = sum(x["e_sum"] for x in results) / rx_n

    xc_txc = (xtx_raw - rx_n * np.outer(rx_mean, rx_mean)) / np.outer(rx_sd, rx_sd)
    xc_tg = (xtg_raw - rx_n * np.outer(rx_mean, g_mean)) / rx_sd[:, None]
    xc_te = (xte_raw - rx_n * np.outer(rx_mean, e_mean)) / rx_sd[:, None]
    reg = 10.0 * np.eye(len(rx_mean))
    w_g_v0 = np.linalg.solve(xc_txc + reg, xc_tg)
    w_e_v0 = np.linalg.solve(xc_txc + reg, xc_te)

    # Save artifacts
    (out_dir / "reference_v6.json").write_text(
        json.dumps(reference, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "graph_stats_v6.json").write_text(
        json.dumps(graph_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / "phys_anchor_v6.npz",
        phys_mean=phys_mean,
        phys_chol=phys_chol,
        phys_shared=g_res_var,
        phys_row=rcov_pooled + e_res_var,
        r_mean_sd=np.sqrt(rm_pooled),
        r_arrival_sd=np.sqrt(rcov_pooled),
        r_length=np.array([0.35, 0.40, 0.44, 0.48, 0.52, 0.58], dtype=np.float64),
        v0_rx_mean=rx_mean,
        v0_rx_sd=rx_sd,
        v0_w_g=w_g_v0,
        v0_b_g=g_mean,
        v0_w_e=w_e_v0,
        v0_b_e=e_mean,
    )
    return {"reference": reference, "graph_stats": graph_stats}


# ---------------------------------------------------------------------------
# Baseline 1: V0_v6 (Linear Feature Prior + Static Isotropic Matern-3/2 GP)
# ---------------------------------------------------------------------------
class V0BaselineV6:
    """GER-v6 counterpart of Model A / ger_v0: linear prior + static isotropic GP."""

    def __init__(self, anchor_path: Path):
        with np.load(anchor_path, allow_pickle=False) as d:
            self.rx_mean = d["v0_rx_mean"].astype(np.float64)
            self.rx_sd = d["v0_rx_sd"].astype(np.float64)
            self.w_g = d["v0_w_g"].astype(np.float64)
            self.b_g = d["v0_b_g"].astype(np.float64)
            self.w_e = d["v0_w_e"].astype(np.float64)
            self.b_e = d["v0_b_e"].astype(np.float64)
            self.r_length = d["r_length"].astype(np.float64)
            # Total residual scale when no physics basis is solved: absorbs unmodeled G+E+R
            self.gp_sd = np.maximum(d["r_mean_sd"].astype(np.float64) * 2.8, 1e-4)
            self.nugget_var = np.maximum(d["r_arrival_sd"].astype(np.float64) ** 2 * 4.0, 1e-8)

    def _row_feats(self, rows, rating: float | None) -> np.ndarray:
        q = np.stack([r.q for r in rows])
        tcp = np.stack([r.tcp for r in rows])
        has_load = all(r.mass is not None and r.com is not None for r in rows)
        mass = np.array([float(r.mass) for r in rows]) if has_load else None
        com = np.stack([r.com for r in rows]) if has_load else None
        rx, _ = extract_chainless_features(q, tcp, mass, com, rating)
        return (rx.astype(np.float64) - self.rx_mean[None, :]) / self.rx_sd[None, :]

    def __call__(self, req: UnifiedRequestV6) -> UnifiedPredictionV6:
        rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
        n = len(req.support)
        rows_all = list(req.support) + list(req.query)
        x_all = self._row_feats(rows_all, rating)
        g_all = x_all @ self.w_g + self.b_g[None, :]
        e_all = x_all @ self.w_e + self.b_e[None, :]

        # Observed 6D residuals on support (if no_orientation, infer position residual only on dims 0..2)
        y_sup = np.zeros((n, 6), dtype=np.float64)
        has_rot = all(obs.orientation is not None for obs in req.observations)
        for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
            if has_rot:
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation
                T_obs[:3, 3] = obs.position
                y_sup[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
            else:
                y_sup[i, :3] = 1000.0 * (obs.position - row.tcp[:3, 3])

        res_sup = y_sup - (g_all[:n] + e_all[:n])
        q_sup = np.stack([r.q for r in req.support])
        span = _extract_public_span(req.robot, q_sup)
        x_sup_u = q_sup / span[None, :]
        x_qry_u = req.query_q / span[None, :]

        k_ss = matern32_ard_np(x_sup_u, x_sup_u, self.r_length)
        k_sq = matern32_ard_np(x_sup_u, x_qry_u, self.r_length)
        k_qq = matern32_ard_np(x_qry_u, x_qry_u, self.r_length)

        m_cfg = len(x_qry_u)
        r_mean = np.zeros((m_cfg, 6), dtype=np.float64)
        r_marg_var = np.zeros((m_cfg, 6), dtype=np.float64)
        post_cov_by_axis = []

        for a in range(6):
            s2 = float(self.gp_sd[a] ** 2)
            nv = float(self.nugget_var[a])
            if not has_rot and a >= 3:
                r_marg_var[:, a] = s2 + nv
                post_cov_by_axis.append(s2 * k_qq + nv * np.eye(m_cfg))
                continue
            mat = s2 * k_ss + (nv + 1e-8 * s2) * np.eye(n)
            cf = cho_factor(mat, lower=True)
            alpha = cho_solve(cf, res_sup[:, a])
            r_mean[:, a] = (s2 * k_sq.T) @ alpha
            v = cho_solve(cf, s2 * k_sq)
            post_c = s2 * k_qq - (s2 * k_sq.T) @ v + nv * np.eye(m_cfg)
            post_c = 0.5 * (post_c + post_c.T)
            r_marg_var[:, a] = np.maximum(np.diag(post_c), 1e-10)
            post_cov_by_axis.append(post_c)

        r_marg_cov = np.zeros((m_cfg, 6, 6), dtype=np.float64)
        for a in range(6):
            r_marg_cov[:, a, a] = r_marg_var[:, a]

        def block_cov(blk: np.ndarray) -> np.ndarray:
            b = len(blk)
            out = np.zeros((6 * b, 6 * b), dtype=np.float64)
            for a in range(6):
                out[a::6, a::6] = post_cov_by_axis[a][np.ix_(blk, blk)]
            return out

        g_hat = g_all[n:]
        e_hat = e_all[n:]
        y_hat = g_hat + e_hat + r_mean[req.indices]
        return UnifiedPredictionV6(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=y_hat,
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            r_marginal_cov=r_marg_cov,
            block_covariance_fn=block_cov,
        )


# ---------------------------------------------------------------------------
# Baseline 2: Phys_v6 (Global Static-Prior 48-DoF Physics + Joint GP, D_v4)
# ---------------------------------------------------------------------------
class PhysBaselineV6:
    """GER-v6 counterpart of Model D_v4: exact 48-DoF physical basis + global static prior + Joint GP."""

    def __init__(self, anchor_path: Path):
        self.fallback = V0BaselineV6(anchor_path)
        with np.load(anchor_path, allow_pickle=False) as d:
            self.mu_z = d["phys_mean"].astype(np.float64)         # (48,)
            self.chol_z = d["phys_chol"].astype(np.float64)       # (48, 48)
            self.r_sd = d["r_mean_sd"].astype(np.float64)         # (6,)
            self.row_var = np.maximum(d["phys_row"].astype(np.float64), 1e-10)  # (6,)
            self.shared_var = np.maximum(d["phys_shared"].astype(np.float64), 1e-10)
            self.r_length = d["r_length"].astype(np.float64)      # (6,)

    def __call__(self, req: UnifiedRequestV6) -> UnifiedPredictionV6:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        design_all, mode, _ = build_basis(req.robot, q_all, mass_all, com_all)
        if design_all is None or mode != "full":
            # Classical physics baseline cannot form load-dependent basis in no_load / no_physical / native
            return self.fallback(req)

        has_rot = all(obs.orientation is not None for obs in req.observations)
        B_sup = design_all[:n]
        B_qry = design_all[n:]
        q_sup = q_all[:n]
        span = _extract_public_span(req.robot, q_sup)
        u_q, inv_idx, counts = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = u_q / span[None, :]
        X_qry_u = req.query_q / span[None, :]
        K_uu = matern32_ard_np(X_sup_u, X_sup_u, self.r_length)
        K_uq = matern32_ard_np(X_sup_u, X_qry_u, self.r_length)
        K_qq = matern32_ard_np(X_qry_u, X_qry_u, self.r_length)

        d = len(self.mu_z)
        U = len(u_q)
        M = len(X_qry_u)

        if has_rot:
            y_obs = np.empty((n, 6), dtype=np.float64)
            for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation
                T_obs[:3, 3] = obs.position
                y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))

            d0 = y_obs - np.einsum("nab,b->na", B_sup, self.mu_z)
            P_sup = np.matmul(B_sup, self.chol_z)
            V = np.concatenate((d0[..., None], P_sup), axis=-1)  # (n, 6, d+1)

            sums = np.zeros((U, 6, d + 1), dtype=np.float64)
            np.add.at(sums, inv_idx, V)
            means = sums / counts[:, None, None]

            dev = (V - means[inv_idx]) / np.sqrt(self.row_var)[None, :, None]
            dev_flat = dev.reshape(-1, d + 1)
            info = dev_flat.T @ dev_flat

            white_list = []
            root_list = []
            for a in range(6):
                s2 = float(self.r_sd[a] ** 2)
                V_mat = s2 * K_uu + np.diag(self.shared_var[a] + self.row_var[a] / counts + 1e-10 * s2)
                F_c = cholesky(V_mat, lower=True)
                w_a = np.linalg.solve(F_c, means[:, a, :])
                info = info + w_a.T @ w_a
                white_list.append(w_a)
                root_list.append(np.linalg.solve(F_c, float(self.r_sd[a]) * K_uq))

            prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + np.eye(d)
            L_p = cholesky(prec, lower=True)
            inv_root = np.linalg.solve(L_p, np.eye(d))
            u_map = inv_root.T @ (inv_root @ info[1:, 0])
            z_map = self.mu_z + self.chol_z @ u_map

            r_mean = np.zeros((M, 6), dtype=np.float64)
            epi = np.zeros((d, M, 6), dtype=np.float64)
            for a in range(6):
                prod = white_list[a].T @ root_list[a]  # (d+1, M)
                r_mean[:, a] = (prod[0] - u_map @ prod[1:]) * self.r_sd[a]
                epi[:, :, a] = (inv_root @ prod[1:]) * self.r_sd[a]

            r_marg_cov = np.zeros((M, 6, 6), dtype=np.float64)
            for a in range(6):
                s2 = float(self.r_sd[a] ** 2)
                red_diag = np.sum(root_list[a] ** 2, axis=0) * s2
                epi_diag = np.sum(epi[:, :, a] ** 2, axis=0)
                r_marg_cov[:, a, a] = np.maximum(s2 - red_diag, 0.0) + epi_diag + self.row_var[a]
            self.last_rep_cov = np.broadcast_to(np.diag(self.row_var), (M, 6, 6)).copy()

            def block_cov_full(blk: np.ndarray) -> np.ndarray:
                b = len(blk)
                out = np.zeros((6 * b, 6 * b), dtype=np.float64)
                k_bb = K_qq[np.ix_(blk, blk)]
                for a in range(6):
                    s2 = float(self.r_sd[a] ** 2)
                    ra = root_list[a][:, blk]
                    cov_a = s2 * (k_bb - ra.T @ ra) + self.row_var[a] * np.eye(b)
                    out[a::6, a::6] = cov_a
                epi_b = epi[:, blk, :].reshape(d, 6 * b)
                out = out + epi_b.T @ epi_b
                return 0.5 * (out + out.T)

            g_hat = np.einsum("qab,b->qa", B_qry[:, :, :GEOMETRY_DIM], z_map[:GEOMETRY_DIM])
            e_hat = np.einsum("qab,b->qa", B_qry[:, :, GEOMETRY_DIM:], z_map[GEOMETRY_DIM:])
            return UnifiedPredictionV6(
                g_hat=g_hat,
                e_hat=e_hat,
                y_hat=g_hat + e_hat + r_mean[req.indices],
                config_indices=req.indices.copy(),
                r_mean=r_mean,
                r_marginal_cov=r_marg_cov,
                block_covariance_fn=block_cov_full,
            )

        # Position-only view (single-step linearized classical physics+GP baseline)
        y_pos_mm = np.stack([1000.0 * (obs.position - row.tcp[:3, 3])
                             for obs, row in zip(req.observations, req.support, strict=True)])
        p00_m = np.stack([row.tcp[:3, 3] for row in req.support])
        # First-order Jacobian at xi=0: H = [I_3, -1000 * skew(p00_m)]
        from docs.geu_v5.geu_v5.physics import skew
        H = np.zeros((n, 3, 6), dtype=np.float64)
        H[:, :, :3] = np.eye(3)[None]
        H[:, :, 3:] = -1000.0 * skew(p00_m)

        d0 = y_pos_mm - np.einsum("nka,nab,b->nk", H, B_sup, self.mu_z)
        HP = np.matmul(H, np.matmul(B_sup, self.chol_z))  # (n, 3, d)
        # Joint observation covariance across n x 3 position measurements
        H_r = H * self.r_sd[None, None, :]  # (n, 3, 6)
        K_ss_row = K_uu[np.ix_(inv_idx, inv_idx)]
        cov_y = np.einsum("nik,mjk,nm->nimj", H_r, H_r, K_ss_row).reshape(3 * n, 3 * n)
        H_rw = H * np.sqrt(self.row_var)[None, None, :]
        row_blk = np.matmul(H_rw, H_rw.swapaxes(-1, -2))
        for i in range(n):
            cov_y[3 * i:3 * i + 3, 3 * i:3 * i + 3] += row_blk[i] + 1e-6 * np.eye(3)
        F_y = cholesky(0.5 * (cov_y + cov_y.T), lower=True)
        W = np.linalg.solve(F_y, np.concatenate((d0.reshape(-1, 1), HP.reshape(3 * n, d)), axis=-1))
        info = W.T @ W
        prec = 0.5 * (info[1:, 1:] + info[1:, 1:].T) + np.eye(d)
        L_p = cholesky(prec, lower=True)
        inv_root = np.linalg.solve(L_p, np.eye(d))
        u_map = inv_root.T @ (inv_root @ info[1:, 0])
        z_map = self.mu_z + self.chol_z @ u_map

        # Cross covariance between (n x 3) pos obs and (M x 6) query R
        K_sq_row = K_uq[inv_idx, :]  # (n, M)
        cross = (H_r[:, :, None, :] * self.r_sd[None, None, None, :] * K_sq_row[:, None, :, None]).reshape(3 * n, 6 * M)
        red = np.linalg.solve(F_y, cross)  # (3n, 6M)
        prod = W.T @ red  # (d+1, 6M)
        r_mean = (prod[0] - u_map @ prod[1:]).reshape(M, 6)
        epi = (inv_root @ prod[1:]).reshape(d, M, 6)

        red_m = red.reshape(3 * n, M, 6)
        r_marg_cov = np.zeros((M, 6, 6), dtype=np.float64)
        for m in range(M):
            c_m = np.diag(self.r_sd ** 2 + self.row_var) - red_m[:, m, :].T @ red_m[:, m, :] + epi[:, m, :].T @ epi[:, m, :]
            vals, vecs = np.linalg.eigh(0.5 * (c_m + c_m.T))
            r_marg_cov[m] = (vecs * np.maximum(vals, 1e-10)) @ vecs.T
        self.last_rep_cov = np.broadcast_to(np.diag(self.row_var), (M, 6, 6)).copy()

        def block_cov_pos(blk: np.ndarray) -> np.ndarray:
            b = len(blk)
            prior_b = np.kron(K_qq[np.ix_(blk, blk)], np.diag(self.r_sd ** 2)) + np.kron(np.eye(b), np.diag(self.row_var))
            rb = red_m[:, blk, :].reshape(3 * n, 6 * b)
            eb = epi[:, blk, :].reshape(d, 6 * b)
            c = prior_b - rb.T @ rb + eb.T @ eb
            c = 0.5 * (c + c.T)
            vals, vecs = np.linalg.eigh(c)
            return (vecs * np.maximum(vals, 1e-10)) @ vecs.T

        g_hat = np.einsum("qab,b->qa", B_qry[:, :, :GEOMETRY_DIM], z_map[:GEOMETRY_DIM])
        e_hat = np.einsum("qab,b->qa", B_qry[:, :, GEOMETRY_DIM:], z_map[GEOMETRY_DIM:])
        return UnifiedPredictionV6(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            r_marginal_cov=r_marg_cov,
            block_covariance_fn=block_cov_pos,
        )
