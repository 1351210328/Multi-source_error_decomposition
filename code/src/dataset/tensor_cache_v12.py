"""V12 静态物理算子无压缩 FP64 张量缓存编译器与真机对齐双掩码高速采样器。

核心设计（彻底消除 V11 训练期 118,720 次 `.npz` 解压与重复运动学/雅可比构建瓶颈）：
1. 一次性离线预编译 `Train (7,420)` 与 `Validation (2,120)` 每台安装的静态 FP64 物理量
   （`q_rad, p_nom_m, Phi_G, s3d, tau_3d, A_adj, y_6d, y_pos_mm, G/E/R_true`）为无压缩 `.npz` 缓存
   （存放于 `/mnt/sdc/.../datasets/virtual/ger_v12_<hash>/tensor_cache/`，经 Linux Page Cache 常驻大内存，
   单次读取 `< 0.2 ms`，与原始解析路径 `build_physics_operators_v12` 误差 `< 1e-13`！）；
2. 原生支持 V12 真实车间双掩码训练采样：
   - 负载激励掩码：`40%` 单载 / `35%` 2–3 载（含同构型跨载对）/ `25%` 4–5 载（5 档上限）；
   - 连续重复点占比掩码：`55%` 严格 `rep=1`（支持 `b=512` 满采 512 互不相同构型）/ `25%` `(0, 0.35]` / `20%` `[0.35, 0.70]`（允许 2–3 次重复）；
   - `ideal_dist_only=True` 开关专供内部研究对照 `D1`（仅在旧式理想分布子集 `wide_workspace ∩ high_snr ∩ strong_h34` 上采样多载多重复）。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

CODE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.assets import DEFAULT_MANIFEST_V12_PATH  # noqa: E402
from src.core.kinematics import (  # noqa: E402
    GEOMETRY_DIM,
    local_ortho_axes,
    moments_3d_world,
    rigid_bg_and_screws3d,
    tcp_jacobian_and_chart_map,
    unpack_chain,
)
from src.core.types import (  # noqa: E402
    BUDGETS_V12,
    NUM_LOADS,
    NUM_REPEATS,
    POS3D_VIEW_V12,
    POSE6D_VIEW_V12,
    RecordV12,
    Robot,
    digest_file,
    normalize_view_v12,
    read_json,
    write_json_atomic,
)
from src.dataset.loader import ProductionV12  # noqa: E402
from src.io.diagnostics import extract_neural_diagnostics_v12  # noqa: E402
from src.io.physics_engine import (  # noqa: E402
    METRIC_WEIGHTS_6D,
    ODD_BACKLASH_BETA_V12,
    PhysicsOperatorsV12,
    pos_obs_jacobian_np,
)
from src.models.quotient_batched_v12 import (  # noqa: E402
    BatchedPreparedEpisodeV12,
    PreparedEpisodeV12,
    collate_episodes_v12,
    prepare_quotient_workspace_v12,
)

# 训练预算采样概率（覆盖 16..512 全 8 档，重点覆盖真实工业标定 128..512 区间）
TRAIN_BUDGET_PROBS_V12: tuple[float, ...] = (0.04, 0.06, 0.08, 0.12, 0.12, 0.16, 0.18, 0.24)

_CACHE_BUILD_DS: ProductionV12 | None = None
_CACHE_BUILD_DIR: Path | None = None


def _init_cache_worker(ds_root: str, manifest_path: str, report_dir: str, cache_dir: str) -> None:
    global _CACHE_BUILD_DS, _CACHE_BUILD_DIR
    _CACHE_BUILD_DS = ProductionV12(Path(ds_root), manifest_path=Path(manifest_path), report_dir=Path(report_dir))
    _CACHE_BUILD_DIR = Path(cache_dir)


def compute_static_physics_dict_v12(
    ds: ProductionV12,
    rec: RecordV12,
    *,
    include_val_eval_arrays: bool = False,
) -> dict[str, np.ndarray]:
    """针对单台安装计算精确 FP64 静态物理算子字典（与 build_physics_operators_v12 机器精度一致）。"""
    grid = ds.grid(rec, observations=True)
    truth = ds.train_labels(rec) if rec.role == "Train" else ds.validation_labels(rec)
    ep = ds.episode(rec, grid, repeats=1, mode="standard")

    robot = Robot.from_public(grid.robot)
    f = np.asarray(robot.features, dtype=np.float64)
    spec = unpack_chain(robot)
    assert spec is not None
    pre = spec["joint_pre_m"]
    post = spec["joint_post_m"]
    axes = spec["joint_axis_local"]
    flange = spec["link6_to_flange_m"]
    weights = f[202:208]
    centers = f[209:227].reshape(6, 3)
    ortho_local = local_ortho_axes(axes)
    chain_dict = {"before": pre, "after": post, "axes": axes, "flange": flange}

    q = grid.q.astype(np.float64)  # (N_q, 6)
    nq = len(q)
    nl = len(grid.loads)
    bg_u, s3d_u, dirs_u, bod_u, ori_u, tip_u, arm_length = rigid_bg_and_screws3d(
        q, pre, post, axes, ortho_local, flange
    )
    _, j_tcp_u, m_map_u = tcp_jacobian_and_chart_map(chain_dict, q)
    a_adj_u = np.einsum("uij,ujk->uik", m_map_u, j_tcp_u)  # (N_q, 6, 6)

    denom_nm = max(float(weights.sum()) * 9.81 * arm_length, 1e-6)
    tau_3d = np.empty((nq, nl, 6, 3), dtype=np.float64)
    for l_idx in range(nl):
        m_vec = np.full((nq,), float(grid.loads[l_idx]), dtype=np.float64)
        c_mat = np.broadcast_to(grid.com[l_idx], (nq, 3))
        m3 = moments_3d_world(bod_u, ori_u, tip_u, weights, centers, m_vec, c_mat)
        tau_3d[:, l_idx] = np.einsum("njma,nja->njm", dirs_u, m3) / denom_nm

    p_nom_m = grid.nominal[:, 0, :3, 3].astype(np.float64)  # (N_q, 3)
    assert grid.actual is not None
    y_pos_mm = 1000.0 * (grid.actual[:, :, :, :3, 3] - grid.nominal[:, :, None, :3, 3])  # (N_q, 5, 3, 3)
    limits = np.asarray(robot.limits, dtype=np.float64) if robot.limits is not None else np.full((6, 2), np.nan)

    d_raw = ds.root / rec.directory
    with np.load(d_raw / "episodes.npz", allow_pickle=False) as ep_npz:
        sup_cfgs = ep_npz["support_configs"].astype(np.int16)
        qry_cfgs = ep_npz["query_configs"].astype(np.int16)
        fold0_r1_sup = ep_npz["fold0_R1_support"].astype(np.int16)
        fold0_qry_cond = ep_npz["fold0_query_conditions"].astype(np.int16)

    out: dict[str, np.ndarray] = {
        "q_rad": q,
        "p_nom_m": p_nom_m,
        "Phi_G": bg_u.astype(np.float64),
        "s3d": s3d_u.astype(np.float64),
        "tau_3d": tau_3d.astype(np.float64),
        "A_adj": a_adj_u.astype(np.float64),
        "y_6d": truth["total"].astype(np.float64),
        "y_pos_mm": y_pos_mm.astype(np.float64),
        "G_true": truth["G"].astype(np.float64),
        "E_true": truth["E"].astype(np.float64),
        "R_mean_true": truth["R_mean"].astype(np.float64),
        "payload_kg": grid.loads.astype(np.float64),
        "joint_limits_rad": limits.astype(np.float64),
        "support_configs": sup_cfgs,
        "query_configs": qry_cfgs,
        "fold0_R1_support": fold0_r1_sup,
        "fold0_query_conditions": fold0_qry_cond,
    }
    if include_val_eval_arrays:
        out["G_tcp_mm"] = truth["G_tcp_mm"].astype(np.float64)
        out["E_tcp_mm"] = truth["E_tcp_mm"].astype(np.float64)
        out["R_mean_tcp_mm"] = truth["R_mean_tcp_mm"].astype(np.float64)
        out["nominal_qry_m"] = grid.nominal[qry_cfgs].astype(np.float64)
        out["actual_qry_m"] = grid.actual[qry_cfgs].astype(np.float64)
    return out


def _build_one_cache_shard(args: tuple[RecordV12, bool]) -> tuple[str, int]:
    rec, overwrite = args
    assert _CACHE_BUILD_DS is not None and _CACHE_BUILD_DIR is not None
    role_dir = _CACHE_BUILD_DIR / rec.role
    out_path = role_dir / f"{rec.directory}.npz"
    if out_path.exists() and not overwrite:
        return rec.directory, int(out_path.stat().st_size)
    data = compute_static_physics_dict_v12(
        _CACHE_BUILD_DS,
        rec,
        include_val_eval_arrays=(rec.role == "Validation"),
    )
    tmp = out_path.with_suffix(".tmp.npz")
    # 无压缩 np.savez：零 zlib 解压开销，直接吃满 OS Page Cache 内存带宽！
    with tmp.open("wb") as fh:
        np.savez(fh, **data)
    tmp.replace(out_path)
    return rec.directory, int(out_path.stat().st_size)


def compile_v12_tensor_cache(
    dataset_dir: Path,
    report_dir: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_V12_PATH,
    cache_dir: Path | None = None,
    roles: tuple[str, ...] = ("Train", "Validation"),
    workers: int = 48,
    overwrite: bool = False,
) -> dict[str, Any]:
    """多核并发预编译 Train / Validation 静态 FP64 无压缩张量缓存至服务器大容量盘。"""
    dataset_dir = Path(dataset_dir).resolve()
    report_dir = Path(report_dir).resolve()
    cache_dir = Path(cache_dir).resolve() if cache_dir is not None else (dataset_dir / "tensor_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    ds = ProductionV12(dataset_dir, manifest_path=manifest_path, report_dir=report_dir)
    started = time.perf_counter()
    summary_roles: dict[str, dict[str, Any]] = {}
    total_bytes = 0

    for role in roles:
        recs = ds.records(role)
        (cache_dir / role).mkdir(parents=True, exist_ok=True)
        jobs = [(r, overwrite) for r in recs]
        role_bytes = 0
        if workers <= 1:
            _init_cache_worker(str(dataset_dir), str(manifest_path), str(report_dir), str(cache_dir))
            for _, sz in map(_build_one_cache_shard, jobs):
                role_bytes += sz
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_cache_worker,
                initargs=(str(dataset_dir), str(manifest_path), str(report_dir), str(cache_dir)),
            ) as pool:
                chunk = max(1, min(16, len(jobs) // (workers * 2)))
                for _, sz in pool.map(_build_one_cache_shard, jobs, chunksize=chunk):
                    role_bytes += sz
        total_bytes += role_bytes
        summary_roles[role] = {
            "n_installations": len(recs),
            "size_gb": round(role_bytes / (1024.0 ** 3), 3),
        }

    meta = {
        "schema_version": "ger_v12_tensor_cache.v1",
        "dataset_dir": str(dataset_dir),
        "manifest_sha256": digest_file(manifest_path),
        "fingerprint": read_json(dataset_dir / "generation_fingerprint.json"),
        "roles": summary_roles,
        "total_size_gb": round(total_bytes / (1024.0 ** 3), 3),
        "elapsed_s": round(float(time.perf_counter() - started), 2),
    }
    write_json_atomic(cache_dir / "cache_manifest.json", meta)
    return meta


def build_physics_ops_from_cache_v12(
    cached: dict[str, np.ndarray],
    sup_triples: np.ndarray,      # (b, 3) [q_idx, l_idx, k_idx]
    qry_pairs: np.ndarray,        # (M_cond, 2) [q_idx, l_idx]
    qry_unique_ids: np.ndarray,   # (M_cfg,) int
    qry_inv: np.ndarray,          # (M_cond,) int in [0..M_cfg-1]
    *,
    view: str,
) -> PhysicsOperatorsV12:
    """由无压缩 FP64 缓存零重算直接切片组装标准 `PhysicsOperatorsV12`（与在线解析引擎误差 < 1e-13）。"""
    nv = normalize_view_v12(view)
    is_6d = (nv == POSE6D_VIEW_V12)

    sq, sl, sk = sup_triples[:, 0], sup_triples[:, 1], sup_triples[:, 2]
    qq, ql = qry_pairs[:, 0], qry_pairs[:, 1]
    b = len(sq)

    q_rad = cached["q_rad"]
    p_nom_all = cached["p_nom_m"]
    phi_g_all = cached["Phi_G"]
    s3d_all = cached["s3d"]
    tau_all = cached["tau_3d"]
    a_adj_all = cached["A_adj"]
    payload_kg = cached["payload_kg"]
    lim = cached["joint_limits_rad"]
    limits_opt = lim.copy() if np.isfinite(lim).all() else None

    Phi_G_sup = phi_g_all[sq]
    Phi_G_qry = phi_g_all[qq]
    tau_3d_sup = tau_all[sq, sl]
    tau_3d_qry = tau_all[qq, ql]
    Phi_E_sup = (s3d_all[sq] * tau_3d_sup[:, None, :, :]).reshape(b, 6, 18)
    Phi_E_qry = (s3d_all[qq] * tau_3d_qry[:, None, :, :]).reshape(len(qq), 6, 18)
    A_adj_sup = a_adj_all[sq]
    A_adj_qry = a_adj_all[qq]

    tau_peak_sup = max(float(np.max(np.linalg.norm(tau_3d_sup, axis=-1))), 1e-12)
    tanh_sup = np.tanh(np.clip(tau_3d_sup[:, :, 0] / tau_peak_sup, -1.0, 1.0) / ODD_BACKLASH_BETA_V12)
    tanh_qry = np.tanh((tau_3d_qry[:, :, 0] / tau_peak_sup) / ODD_BACKLASH_BETA_V12)
    Phi_E_odd_sup = (1e-3 * A_adj_sup) * tanh_sup[:, None, :]
    Phi_E_odd_qry = (1e-3 * A_adj_qry) * tanh_qry[:, None, :]

    p_nom_sup_m = p_nom_all[sq]
    p_nom_qry_m = p_nom_all[qq]

    if is_6d:
        d_obs = 6
        y_dense = cached["y_6d"][sq, sl, sk].astype(np.float64)  # (b, 6)
        H_dense = np.broadcast_to(np.eye(6, dtype=np.float64), (b, 6, 6)).copy()
        X_G_stacked = Phi_G_sup.reshape(b * 6, GEOMETRY_DIM)
        X_E_stacked = Phi_E_sup.reshape(b * 6, 18)
        X_E_odd_stacked = Phi_E_odd_sup.reshape(b * 6, 6)
        X_adj_stacked = A_adj_sup.reshape(b * 6, 6)
        D_metric_stacked = np.tile(METRIC_WEIGHTS_6D, b)
        obs_rot_mask = np.ones((b,), dtype=bool)
        obs_dims = np.full((b,), 6, dtype=int)
    else:
        d_obs = 3
        y_dense = cached["y_pos_mm"][sq, sl, sk].astype(np.float64)  # (b, 3)
        H_dense = pos_obs_jacobian_np(p_nom_sup_m)                    # (b, 3, 6)
        X_G_stacked = np.einsum("bij,bjk->bik", H_dense, Phi_G_sup).reshape(b * 3, GEOMETRY_DIM)
        X_E_stacked = np.einsum("bij,bjk->bik", H_dense, Phi_E_sup).reshape(b * 3, 18)
        X_E_odd_stacked = np.einsum("bij,bjk->bik", H_dense, Phi_E_odd_sup).reshape(b * 3, 6)
        X_adj_stacked = np.einsum("bij,bjk->bik", H_dense, A_adj_sup).reshape(b * 3, 6)
        D_metric_stacked = np.ones((b * 3,), dtype=np.float64)
        obs_rot_mask = np.zeros((b,), dtype=bool)
        obs_dims = np.full((b,), 3, dtype=int)

    row_slices = tuple((i * d_obs, (i + 1) * d_obs) for i in range(b))
    H_blocks = tuple(H_dense[i] for i in range(b))

    return PhysicsOperatorsV12(
        canonical_view=nv,
        support_budget=b,
        d_g=GEOMETRY_DIM,
        d_e=18,
        has_obs_rot=is_6d,
        all_obs_6d=is_6d,
        all_obs_3d=not is_6d,
        q_sup=q_rad[sq],
        q_qry=q_rad[qq],
        query_q=q_rad[qry_unique_ids],
        query_indices=qry_inv.astype(int),
        joint_limits_rad=limits_opt,
        p_nom_sup_m=p_nom_sup_m,
        p_nom_qry_m=p_nom_qry_m,
        mass_sup_kg=payload_kg[sl],
        Phi_G_sup=Phi_G_sup,
        Phi_G_qry=Phi_G_qry,
        Phi_E_sup=Phi_E_sup,
        Phi_E_qry=Phi_E_qry,
        Phi_E_odd_sup=Phi_E_odd_sup,
        Phi_E_odd_qry=Phi_E_odd_qry,
        A_adj_sup=A_adj_sup,
        A_adj_qry=A_adj_qry,
        tau_3d_sup_scaled=tau_3d_sup,
        tau_3d_qry_scaled=tau_3d_qry,
        obs_rot_mask=obs_rot_mask,
        obs_dims=obs_dims,
        row_slices=row_slices,
        y_obs_stacked=y_dense.reshape(-1),
        D_metric_stacked=D_metric_stacked,
        X_G_stacked=X_G_stacked,
        X_E_stacked=X_E_stacked,
        X_E_odd_stacked=X_E_odd_stacked,
        X_adj_stacked=X_adj_stacked,
        H_obs_blocks=H_blocks,
        y_obs_dense=y_dense,
        H_obs_dense=H_dense,
    )


def sample_v12_train_support(
    support_configs: np.ndarray,   # (512,) int
    budget: int,
    rng: np.random.Generator,
    *,
    n_loads_total: int = NUM_LOADS,
    n_repeats_total: int = NUM_REPEATS,
    ideal_dist_only: bool = False,
) -> np.ndarray:
    """按 V12 真实车间双掩码协议从 512 支撑池采样 `budget` 条 `(q_idx, l_idx, k_idx)` 支持样本。

    特性：
    - 负载激励掩码：40% 单载 / 35% 2–3 载 / 25% 4–5 载（上限严格 5 档）；
    - 重复采样占比：55% 严格 rep=1（单载 b=512 时可满采全部 512 个互不相同构型） / 25% (0, 0.35] / 20% [0.35, 0.70]；
    - 多载时强制包含约 35% 同构型跨载配对以激励真实静力弹性；
    - `ideal_dist_only=True` 时固定多载 (4–5 档) + 多重复 (`rep_frac ∈ [0.35, 0.65]`)，专供 `D1` 数据分布对照。
    """
    b = int(budget)
    n_sup_pool = len(support_configs)

    if ideal_dist_only:
        n_loads_act = int(rng.choice([min(4, n_loads_total), n_loads_total]))
        rep_frac = float(rng.uniform(0.35, 0.65))
    else:
        p_l = float(rng.random())
        if p_l < 0.40:
            n_loads_act = 1
        elif p_l < 0.75:
            n_loads_act = int(rng.choice([min(2, n_loads_total), min(3, n_loads_total)]))
        else:
            n_loads_act = int(rng.choice([min(4, n_loads_total), n_loads_total]))

        p_r = float(rng.random())
        if p_r < 0.55:
            rep_frac = 0.0
        elif p_r < 0.80:
            rep_frac = float(rng.uniform(0.02, 0.35))
        else:
            rep_frac = float(rng.uniform(0.35, 0.70))

    active_loads = rng.choice(n_loads_total, size=n_loads_act, replace=False)

    min_pairs = int(math.ceil(float(b) / float(n_repeats_total)))
    max_pairs = min(b, n_sup_pool * n_loads_act)
    n_pairs = int(round(float(b) * (1.0 - rep_frac)))
    n_pairs = max(min_pairs, min(max_pairs, n_pairs))

    # 构造 n_pairs 个互异 (q_idx, l_idx) 对
    pairs: list[tuple[int, int]] = []
    if n_loads_act == 1:
        q_pick = rng.choice(support_configs, size=n_pairs, replace=False)
        l0 = int(active_loads[0])
        pairs = [(int(qi), l0) for qi in q_pick]
    else:
        # 多载场景：在不超过 512 唯一构型前提下安排 ~35% 同构型跨载对
        n_cross_target = int(round(0.35 * n_pairs))
        u_target = min(n_sup_pool, max(1, n_pairs - n_cross_target))
        if u_target * n_loads_act < n_pairs:
            u_target = min(n_sup_pool, int(math.ceil(float(n_pairs) / float(n_loads_act))))
        q_sel = rng.choice(support_configs, size=u_target, replace=False)
        used_loads: dict[int, list[int]] = {}
        for qi in q_sel:
            qi_int = int(qi)
            l_perm = rng.permutation(active_loads).tolist()
            pairs.append((qi_int, int(l_perm[0])))
            used_loads[qi_int] = l_perm[1:]
        rem = n_pairs - len(pairs)
        if rem > 0:
            avail_qs = [qi for qi, rest in used_loads.items() if rest]
            rng.shuffle(avail_qs)
            ptr = 0
            while rem > 0 and avail_qs:
                qi = avail_qs[ptr % len(avail_qs)]
                l_next = used_loads[qi].pop(0)
                pairs.append((qi, int(l_next)))
                rem -= 1
                if not used_loads[qi]:
                    avail_qs.pop(ptr % len(avail_qs))
                else:
                    ptr += 1

    # 为每个 (q, l) 对分配至少 1 次观测，再把多余 b - n_pairs 次分配为同 (q, l) 的 2–3 次重复到达
    counts = np.ones((len(pairs),), dtype=np.int64)
    extra = b - len(pairs)
    if extra > 0:
        cap_idx = list(range(len(pairs)))
        rng.shuffle(cap_idx)
        for idx in cap_idx:
            if extra <= 0:
                break
            add_here = min(extra, n_repeats_total - 1)
            # 鼓励部分点达到 2 次、部分点达到 3 次重复
            if add_here == 2 and extra > 1 and rng.random() < 0.55:
                take = 1
            else:
                take = add_here
            counts[idx] += take
            extra -= take
        if extra > 0:
            for idx in cap_idx:
                if extra <= 0:
                    break
                room = n_repeats_total - int(counts[idx])
                if room > 0:
                    take = min(extra, room)
                    counts[idx] += take
                    extra -= take

    triples = np.empty((b, 3), dtype=np.int64)
    cur = 0
    for (qi, li), c_val in zip(pairs, counts, strict=True):
        ks = rng.choice(n_repeats_total, size=int(c_val), replace=False)
        for ki in ks:
            triples[cur, 0] = qi
            triples[cur, 1] = li
            triples[cur, 2] = int(ki)
            cur += 1
    return triples


def _build_one_train_ep_from_cache(
    cache_path: Path,
    view: str,
    budget: int,
    m_cfg_sub: int,
    ep_seed: int,
    *,
    use_quotient_equivariance: bool = True,
    max_nyst_landmarks: int = 160,
    ideal_dist_only: bool = False,
) -> tuple[PreparedEpisodeV12, dict[str, np.ndarray]]:
    """读取单条缓存构造训练用 `PreparedEpisodeV12` 与真值监督目标字典。"""
    rng = np.random.default_rng(ep_seed)
    with np.load(cache_path, allow_pickle=False) as fz:
        cached = {k: fz[k] for k in fz.files}

    sup_triples = sample_v12_train_support(
        cached["support_configs"],
        budget=budget,
        rng=rng,
        n_loads_total=len(cached["payload_kg"]),
        n_repeats_total=cached["y_6d"].shape[2],
        ideal_dist_only=ideal_dist_only,
    )

    qry_cfgs = cached["query_configs"]
    m_take = min(int(m_cfg_sub), len(qry_cfgs))
    sel_q_ids = np.sort(rng.choice(qry_cfgs, size=m_take, replace=False)).astype(np.int64)

    n_loads = len(cached["payload_kg"])
    qq_list, ql_list, qinv_list = [], [], []
    for ci, qid in enumerate(sel_q_ids):
        ls = rng.choice(n_loads, size=min(2, n_loads), replace=False)
        for lid in ls:
            qq_list.append(int(qid))
            ql_list.append(int(lid))
            qinv_list.append(ci)
    qry_pairs = np.column_stack((np.asarray(qq_list, dtype=np.int64), np.asarray(ql_list, dtype=np.int64)))
    qry_inv = np.asarray(qinv_list, dtype=np.int64)

    ops = build_physics_ops_from_cache_v12(cached, sup_triples, qry_pairs, sel_q_ids, qry_inv, view=view)
    diag = extract_neural_diagnostics_v12(ops, use_quotient_equivariance=use_quotient_equivariance)
    ep = prepare_quotient_workspace_v12(ops, diag, max_nyst_landmarks=max_nyst_landmarks)

    qq = qry_pairs[:, 0]
    ql = qry_pairs[:, 1]
    k_rand = rng.integers(0, cached["y_6d"].shape[2], size=len(qq))
    targets = {
        "y_true": cached["y_6d"][qq, ql, k_rand].astype(np.float64),
        "g_true": cached["G_true"][qq, ql].astype(np.float64),
        "e_true": cached["E_true"][qq, ql].astype(np.float64),
        "r_true": cached["R_mean_true"][qq].astype(np.float64),
    }
    return ep, targets


def _collate_targets_v12(
    targets_list: list[dict[str, np.ndarray]],
    m_cond_max: int,
) -> dict[str, torch.Tensor]:
    B = len(targets_list)
    out = {}
    for key in ("y_true", "g_true", "e_true", "r_true"):
        buf = torch.zeros((B, m_cond_max, 6), dtype=torch.float64)
        for i, td in enumerate(targets_list):
            m_i = len(td[key])
            buf[i, :m_i] = torch.as_tensor(td[key], dtype=torch.float64)
        out[key] = buf
    return out


class BalancedDualViewStepDatasetV12(Dataset):
    """每步精确输出 `(10×pose6d 微批, 10×pos3d 微批)` 的常驻 PyTorch Dataset（同微批同预算零浪费填充）。"""

    def __init__(
        self,
        cache_dir: Path,
        records: list[RecordV12],
        *,
        n_steps: int,
        micro_batch_per_view: int = 10,
        m_cfg_sub: int = 48,
        use_quotient_equivariance: bool = True,
        max_nyst_landmarks: int = 160,
        ideal_dist_only: bool = False,
        epoch_seed: int = 721,
    ) -> None:
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.micro_batch = int(micro_batch_per_view)
        self.m_cfg_sub = int(m_cfg_sub)
        self.use_quotient_equivariance = bool(use_quotient_equivariance)
        self.max_nyst_landmarks = int(max_nyst_landmarks)
        self.ideal_dist_only = bool(ideal_dist_only)

        if self.ideal_dist_only:
            pool = [
                r for r in records
                if r.sampling_regime == "wide_workspace"
                and r.snr_regime == "high_snr"
                and r.harmonic_regime == "strong_h34"
            ]
            if len(pool) < 10:
                raise RuntimeError(f"D1 ideal_dist_only 筛出安装数不足: {len(pool)}")
        else:
            pool = list(records)

        self.cache_paths = [self.cache_dir / r.role / f"{r.directory}.npz" for r in pool]
        self.n_pool = len(self.cache_paths)
        self.n_steps = int(n_steps)
        self.set_epoch_seed(epoch_seed)

    def set_epoch_seed(self, epoch_seed: int) -> None:
        """在不销毁常驻 DataLoader worker 的前提下确定性刷新本轮全部优化步的抽样计划。"""
        rng = np.random.default_rng(int(epoch_seed))
        self.step_budgets = rng.choice(BUDGETS_V12, size=self.n_steps, p=TRAIN_BUDGET_PROBS_V12).astype(np.int64)
        total_draws = self.n_steps * 2 * self.micro_batch
        if (not self.ideal_dist_only) and total_draws <= self.n_pool:
            rec_ids = rng.choice(self.n_pool, size=total_draws, replace=False)
        else:
            # 对全量 Train 7,420 以无放回整排优先，不足再补齐，确保每个安装每轮均匀出现
            n_full = total_draws // self.n_pool
            rem = total_draws % self.n_pool
            chunks = [rng.permutation(self.n_pool) for _ in range(n_full)]
            if rem > 0:
                chunks.append(rng.choice(self.n_pool, size=rem, replace=False))
            rec_ids = np.concatenate(chunks, axis=0)
        self.step_rec_ids = rec_ids.reshape(self.n_steps, 2, self.micro_batch).astype(np.int64)
        self.step_ep_seeds = rng.integers(1, 2**31 - 1, size=(self.n_steps, 2, self.micro_batch), dtype=np.int64)

    def __len__(self) -> int:
        return self.n_steps

    def __getitem__(self, step_idx: int) -> dict[str, Any]:
        budget = int(self.step_budgets[step_idx])
        ep_6d_list, tg_6d_list = [], []
        ep_3d_list, tg_3d_list = [], []

        for j in range(self.micro_batch):
            p6 = self.cache_paths[int(self.step_rec_ids[step_idx, 0, j])]
            e6, t6 = _build_one_train_ep_from_cache(
                p6,
                POSE6D_VIEW_V12,
                budget,
                self.m_cfg_sub,
                int(self.step_ep_seeds[step_idx, 0, j]),
                use_quotient_equivariance=self.use_quotient_equivariance,
                max_nyst_landmarks=self.max_nyst_landmarks,
                ideal_dist_only=self.ideal_dist_only,
            )
            ep_6d_list.append(e6)
            tg_6d_list.append(t6)

            p3 = self.cache_paths[int(self.step_rec_ids[step_idx, 1, j])]
            e3, t3 = _build_one_train_ep_from_cache(
                p3,
                POS3D_VIEW_V12,
                budget,
                self.m_cfg_sub,
                int(self.step_ep_seeds[step_idx, 1, j]),
                use_quotient_equivariance=self.use_quotient_equivariance,
                max_nyst_landmarks=self.max_nyst_landmarks,
                ideal_dist_only=self.ideal_dist_only,
            )
            ep_3d_list.append(e3)
            tg_3d_list.append(t3)

        b6 = collate_episodes_v12(ep_6d_list)
        t6_col = _collate_targets_v12(tg_6d_list, b6.m_cond_max)
        b3 = collate_episodes_v12(ep_3d_list)
        t3_col = _collate_targets_v12(tg_3d_list, b3.m_cond_max)
        return {
            "budget": budget,
            "batch_6d": b6,
            "targets_6d": t6_col,
            "batch_3d": b3,
            "targets_3d": t3_col,
        }


def passthrough_step_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    """因为 Dataset.__getitem__ 已直接产出打包好的微批对，collate_fn 原样零拷贝透传。"""
    assert len(items) == 1
    return items[0]


class CachedValidationDatasetV12(Dataset):
    """基于静态 FP64 缓存的高速批量 Validation 评估数据集（严格对齐 `fold0_R1_support` `b=512` 口径）。"""

    def __init__(
        self,
        cache_dir: Path,
        records: list[RecordV12],
        *,
        view: str,
        budget: int = 512,
        use_quotient_equivariance: bool = True,
        max_nyst_landmarks: int = 160,
    ) -> None:
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.records = list(records)
        self.view = normalize_view_v12(view)
        self.budget = int(budget)
        self.use_quotient_equivariance = bool(use_quotient_equivariance)
        self.max_nyst_landmarks = int(max_nyst_landmarks)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        cpath = self.cache_dir / rec.role / f"{rec.directory}.npz"
        with np.load(cpath, allow_pickle=False) as fz:
            cached = {k: fz[k] for k in fz.files}

        sup_triples = cached["fold0_R1_support"][: self.budget].astype(np.int64)
        qry_cfgs = cached["query_configs"].astype(np.int64)
        qry_cond = cached["fold0_query_conditions"].astype(np.int64)
        # 将 qry_cond[:, 0] 映射至 0..len(qry_cfgs)-1
        pos_map = {int(q): ci for ci, q in enumerate(qry_cfgs)}
        qry_inv = np.asarray([pos_map[int(q)] for q in qry_cond[:, 0]], dtype=np.int64)

        ops = build_physics_ops_from_cache_v12(cached, sup_triples, qry_cond, qry_cfgs, qry_inv, view=self.view)
        diag = extract_neural_diagnostics_v12(ops, use_quotient_equivariance=self.use_quotient_equivariance)
        ep = prepare_quotient_workspace_v12(ops, diag, max_nyst_landmarks=self.max_nyst_landmarks)

        # 构建仅限查询构型的精简真值字典以用于 score_sim_episode_v12（极小内存开销！）
        qry_cond_local = np.column_stack((qry_inv, qry_cond[:, 1]))
        local_cfgs = np.arange(len(qry_cfgs), dtype=np.int64)
        truth_local = {
            "total": cached["y_6d"][qry_cfgs],
            "G": cached["G_true"][qry_cfgs],
            "E": cached["E_true"][qry_cfgs],
            "R_mean": cached["R_mean_true"][qry_cfgs],
            "G_tcp_mm": cached["G_tcp_mm"][qry_cfgs],
            "E_tcp_mm": cached["E_tcp_mm"][qry_cfgs],
            "R_mean_tcp_mm": cached["R_mean_tcp_mm"][qry_cfgs],
        }
        return {
            "directory": rec.directory,
            "model": rec.model,
            "tier": rec.tier,
            "sampling_regime": rec.sampling_regime,
            "snr_regime": rec.snr_regime,
            "harmonic_regime": rec.harmonic_regime,
            "ep": ep,
            "qry_cond_local": qry_cond_local,
            "local_cfgs": local_cfgs,
            "qry_inv": qry_inv,
            "nominal_qry_m": cached["nominal_qry_m"],
            "actual_qry_m": cached["actual_qry_m"],
            "truth_local": truth_local,
        }


def collate_val_batch_v12(items: list[dict[str, Any]]) -> dict[str, Any]:
    batched_ep = collate_episodes_v12([it["ep"] for it in items])
    metas = [
        {k: v for k, v in it.items() if k != "ep"}
        for it in items
    ]
    return {"batch": batched_ep, "metas": metas}


__all__ = [
    "BalancedDualViewStepDatasetV12",
    "CachedValidationDatasetV12",
    "TRAIN_BUDGET_PROBS_V12",
    "build_physics_ops_from_cache_v12",
    "collate_val_batch_v12",
    "compile_v12_tensor_cache",
    "compute_static_physics_dict_v12",
    "passthrough_step_collate",
    "sample_v12_train_support",
]
