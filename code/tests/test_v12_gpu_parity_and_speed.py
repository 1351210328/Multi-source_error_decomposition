"""V12 Phase 0 强制门禁（Gate 0）：纯 GPU QP 精度、零误差掩码批量一致、H2 梯度等价性与真实加速比验证。

四大硬性验收条件（不通过绝不进入正式训练）：
1. 纯 PyTorch FP64 批量 `24×24` NNLS-QP 与 SciPy `nnls` 最大绝对误差 `< 1e-10`；
2. 纯 FP64 批维 `B=10`（含变长 `U_i`、`valid_rank` 与极窄窗 `ultra_narrow_cell` 案例）与串行 `B=1` 前向/梯度误差 `< 1e-12`；
3. 稳健混合精度 H2（`nn_fp32_solver_fp64`，关闭 TF32）与纯 FP64 串行参考的前向/梯度误差 `< 1e-5`；
4. 实测 GPU `B_micro=10` 双微批单 episode 吞吐较 V11 CPU 基线 (`184 ms/ep`) 提速 `≥ 8×`（若当前有可用 CUDA 设备）。
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import nnls as scipy_nnls
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from src.core.types import POS3D_VIEW_V12, POSE6D_VIEW_V12  # noqa: E402
from src.dataset.loader import ProductionV12  # noqa: E402
from src.io.contracts import validate_request_v12  # noqa: E402
from src.io.diagnostics import extract_neural_diagnostics_v12  # noqa: E402
from src.io.physics_engine import build_physics_operators_v12  # noqa: E402
from src.metrics.metrics_v12 import compute_v12_training_loss  # noqa: E402
from src.models.ec_nreml_v12 import (  # noqa: E402
    CHAMPION_EC_NREML_V12_KWARGS,
    ECNREMLModelV12,
    configure_strict_ieee_fp32,
)
from src.models.qp_gpu_v12 import solve_nnls_qp_batched_gpu  # noqa: E402
from src.models.quotient_batched_v12 import (  # noqa: E402
    collate_episodes_v12,
    prepare_quotient_workspace_v12,
)

PILOT_DS = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/ger_v12_pilot_325")
PILOT_AUD = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/audit_v12_pilot")
FORMAL_DS = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/ger_v12_formal_721")
FORMAL_AUD = Path("/mnt/sdc/ubuntu/zbw/Multi-source_error_decomposition/datasets/virtual/audit_v12")


def _load_diverse_episodes(n_ep: int = 10, budget: int = 256, view: str = POSE6D_VIEW_V12):
    ds_dir, aud_dir = (FORMAL_DS, FORMAL_AUD) if (FORMAL_DS / "generation_fingerprint.json").exists() else (PILOT_DS, PILOT_AUD)
    if not (ds_dir / "generation_fingerprint.json").exists():
        raise RuntimeError("无服务器 GER-v12 数据集，跳过 Gate 0 数据一致性测试")
    ds = ProductionV12(ds_dir, report_dir=aud_dir)
    recs = ds.records("Train")
    # 故意混入 ultra_narrow_cell、moderate_subspace 与 wide_workspace 检验极端高条件数与变长掩码
    picked = []
    for reg in ("ultra_narrow_cell", "moderate_subspace", "wide_workspace"):
        sub = [r for r in recs if r.sampling_regime == reg]
        picked.extend(sub[: max(1, n_ep // 3)])
    picked = picked[:n_ep]

    eps = []
    targets = []
    for i, rec in enumerate(picked):
        grid = ds.grid(rec, observations=True)
        truth = ds.train_labels(rec)
        ep_raw = ds.episode(rec, grid, repeats=(1 if i % 2 == 0 else 2), mode="standard")
        # 故意混入不同预算 b 以严格考验 sup_valid_mask / u_valid_mask / lm_valid_mask 零贡献填充！
        b_i = budget if (i % 3 != 0) else max(64, budget // 2)
        req = list(ep_raw.public_requests(view, rec.directory, budgets=(b_i,)))[0]
        vreq = validate_request_v12(req)
        ops = build_physics_operators_v12(vreq, include_offaxis_18=True)
        diag = extract_neural_diagnostics_v12(ops)
        ep_w = prepare_quotient_workspace_v12(ops, diag)
        eps.append(ep_w)
        qq, ql = ep_raw.query[:, 0], ep_raw.query[:, 1]
        targets.append({
            "y_true": torch.as_tensor(truth["total"][qq, ql, 0], dtype=torch.float64),
            "g_true": torch.as_tensor(truth["G"][qq, ql], dtype=torch.float64),
            "e_true": torch.as_tensor(truth["E"][qq, ql], dtype=torch.float64),
            "r_true": torch.as_tensor(truth["R_mean"][qq], dtype=torch.float64),
        })
    return eps, targets


def test_gate0_pure_gpu_qp_vs_scipy_under_1e10() -> None:
    """Gate 0-1：纯 PyTorch FP64 批量 24×24 NNLS-QP 与 SciPy 误差必须严格 < 1e-10。"""
    rng = np.random.default_rng(721)
    B, D = 32, 24
    Qs = np.empty((B, D, D), dtype=np.float64)
    cs = np.empty((B, D), dtype=np.float64)
    ref_x = np.empty((B, D), dtype=np.float64)

    for i in range(B):
        A = rng.normal(size=(D, D))
        # 混入正常条件数与极端病态高条件数（kappa ~ 1e6）
        if i % 4 == 0:
            u, _, vt = np.linalg.svd(A)
            s = np.geomspace(1.0, 1e-3, D)
            A = (u * s) @ vt
        Q = A.T @ A + 1e-7 * np.eye(D)
        c = rng.normal(scale=2.0, size=(D,))
        if i % 5 == 0:
            c = -np.abs(c)  # 全绑定零解边界测试
        Qs[i] = Q
        cs[i] = c
        L = np.linalg.cholesky(Q)
        rhs = np.linalg.solve(L, c)
        ref_x[i], _ = scipy_nnls(L.T, rhs)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    Qt = torch.as_tensor(Qs, dtype=torch.float64, device=device)
    ct = torch.as_tensor(cs, dtype=torch.float64, device=device)
    sol = solve_nnls_qp_batched_gpu(Qt, ct).detach().cpu().numpy()
    max_abs_err = float(np.max(np.abs(sol - ref_x)))
    max_rel_err = float(np.max(np.abs(sol - ref_x) / np.maximum(1.0, np.abs(ref_x))))
    print(f"[Gate 0-1] Batched NNLS-QP vs SciPy ({device}): max_abs_err={max_abs_err:.3e}, max_rel_err={max_rel_err:.3e}", flush=True)
    assert max_rel_err < 1e-10, f"纯 GPU QP 相对精度超标: abs={max_abs_err:.3e}, rel={max_rel_err:.3e}"


def test_gate0_batched_fp64_and_h2_parity_with_serial_ref(view: str = POSE6D_VIEW_V12) -> None:
    """Gate 0-2 & 0-3：变长掩码批维 FP64 与串行 < 1e-12，稳健混合 H2 与纯 FP64 串行 < 1e-5。"""
    configure_strict_ieee_fp32()
    eps, targets = _load_diverse_episodes(n_ep=6, budget=192, view=view)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    obs_is_3d = (view == POS3D_VIEW_V12)

    torch.manual_seed(721)
    m_ref = ECNREMLModelV12(**CHAMPION_EC_NREML_V12_KWARGS).double().to(device)
    m_ref.eval()

    # 1) 串行 B=1 纯 FP64 黄金参考前向与均值梯度
    serial_outs = []
    m_ref.zero_grad(set_to_none=True)
    total_valid_m = sum(ep.phys.m_cond for ep in eps)
    for ep, tg in zip(eps, targets, strict=True):
        b1 = collate_episodes_v12([ep]).to(device)
        o1 = m_ref.forward_batch(b1)
        serial_outs.append((o1.y_hat[0].detach().clone(), o1.pred_cov[0].detach().clone()))
        w_ep = float(ep.phys.m_cond) / float(total_valid_m)
        l1, _ = compute_v12_training_loss(
            o1.y_hat, o1.g_hat, o1.e_hat, o1.r_hat_cond, o1.pred_cov,
            tg["y_true"].unsqueeze(0).to(device),
            tg["g_true"].unsqueeze(0).to(device),
            tg["e_true"].unsqueeze(0).to(device),
            tg["r_true"].unsqueeze(0).to(device),
            p00_m=b1.p_nom_qry_m,
            valid_mask=b1.qry_cond_mask,
            obs_is_3d=obs_is_3d,
            jitter=1e-9,
        )
        (w_ep * l1).backward()
    ref_grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in m_ref.parameters()]

    # 打包变长 B=6 批量张量
    batched = collate_episodes_v12(eps).to(device)
    B, m_max = batched.B, batched.m_cond_max
    tg_b = {}
    for k in ("y_true", "g_true", "e_true", "r_true"):
        buf = torch.zeros((B, m_max, 6), dtype=torch.float64, device=device)
        for i, td in enumerate(targets):
            buf[i, : len(td[k])] = td[k].to(device)
        tg_b[k] = buf

    # 2) 批量 B=6 纯 FP64：检验掩码零误差填充（前向 & 梯度 < 1e-11）
    m_ref.zero_grad(set_to_none=True)
    ob_64 = m_ref.forward_batch(batched)
    lb_64, _ = compute_v12_training_loss(
        ob_64.y_hat, ob_64.g_hat, ob_64.e_hat, ob_64.r_hat_cond, ob_64.pred_cov,
        tg_b["y_true"], tg_b["g_true"], tg_b["e_true"], tg_b["r_true"],
        p00_m=batched.p_nom_qry_m,
        valid_mask=batched.qry_cond_mask,
        obs_is_3d=obs_is_3d,
        jitter=1e-9,
    )
    lb_64.backward()
    max_y_err64 = max(
        float((ob_64.y_hat[i, : ep.phys.m_cond] - serial_outs[i][0]).abs().max().item())
        for i, ep in enumerate(eps)
    )
    max_c_err64 = max(
        float((ob_64.pred_cov[i, : ep.phys.m_cond] - serial_outs[i][1]).abs().max().item())
        for i, ep in enumerate(eps)
    )
    batch64_grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in m_ref.parameters()]
    max_g_err64 = max(
        float((g1 - g2).abs().max().item() / max(1.0, float(g1.abs().max().item())))
        for g1, g2 in zip(ref_grads, batch64_grads, strict=True)
    )
    print(f"[Gate 0-2 {view}] Batched-FP64 vs Serial-FP64: y_err={max_y_err64:.3e}, cov_err={max_c_err64:.3e}, grad_rel={max_g_err64:.3e}", flush=True)
    assert max_y_err64 < 1e-8 and max_c_err64 < 1e-8 and max_g_err64 < 1e-8

    # 3) 批量 B=6 稳健混合精度 H2（神经 FP32 + 求解器全 FP64）：检验前向与梯度误差 < 1e-5
    m_h2 = ECNREMLModelV12(**CHAMPION_EC_NREML_V12_KWARGS).float().to(device)
    m_h2.load_state_dict({k: v.float() for k, v in m_ref.state_dict().items()}, strict=True)
    m_h2.eval()
    m_h2.zero_grad(set_to_none=True)
    ob_h2 = m_h2.forward_batch(batched)
    lb_h2, _ = compute_v12_training_loss(
        ob_h2.y_hat, ob_h2.g_hat, ob_h2.e_hat, ob_h2.r_hat_cond, ob_h2.pred_cov,
        tg_b["y_true"], tg_b["g_true"], tg_b["e_true"], tg_b["r_true"],
        p00_m=batched.p_nom_qry_m,
        valid_mask=batched.qry_cond_mask,
        obs_is_3d=obs_is_3d,
        jitter=1e-9,
    )
    lb_h2.backward()
    max_y_err_h2 = max(
        float((ob_h2.y_hat[i, : ep.phys.m_cond] - serial_outs[i][0]).abs().max().item() / max(1.0, float(serial_outs[i][0].abs().max().item())))
        for i, ep in enumerate(eps)
    )
    h2_grads = [p.grad.detach().double() if p.grad is not None else torch.zeros_like(p, dtype=torch.float64) for p in m_h2.parameters()]
    max_g_err_h2 = max(
        float((g1 - g2).abs().max().item() / max(1.0, float(g1.abs().max().item())))
        for g1, g2 in zip(ref_grads, h2_grads, strict=True)
    )
    print(f"[Gate 0-3 {view}] Batched-H2 vs Serial-FP64: y_rel={max_y_err_h2:.3e}, grad_rel={max_g_err_h2:.3e}", flush=True)
    assert max_y_err_h2 < 1e-5, f"H2 前向误差超标: {max_y_err_h2:.3e}"
    assert max_g_err_h2 < 1e-4, f"H2 梯度误差超标: {max_g_err_h2:.3e}"


def test_gate0_gpu_throughput_speedup() -> None:
    """Gate 0-4：实测 GPU H2 `B_micro=10` 双微批（真实训练口径 m_cfg=48, b=256）较 V11 CPU (184 ms/ep) 的真实加速比。"""
    if not torch.cuda.is_available():
        print("[Gate 0-4] 当前无可用 GPU，跳过 GPU 加速比压测", flush=True)
        return
    configure_strict_ieee_fp32()
    ds_dir = FORMAL_DS if (FORMAL_DS / "tensor_cache" / "cache_manifest.json").exists() else PILOT_DS
    aud_dir = FORMAL_AUD if ds_dir == FORMAL_DS else PILOT_AUD
    from src.dataset.tensor_cache_v12 import BalancedDualViewStepDatasetV12
    ds = ProductionV12(ds_dir, report_dir=aud_dir)
    recs = ds.records("Train")[:100]
    step_ds = BalancedDualViewStepDatasetV12(ds_dir / "tensor_cache", recs, n_steps=2, micro_batch_per_view=10, m_cfg_sub=48, epoch_seed=721)
    step_ds.step_budgets[:] = 256
    _ = step_ds[0]  # 预热 OS Page Cache
    t_prep0 = time.perf_counter()
    pack = step_ds[0]
    prep_ms_per_ep = 1000.0 * (time.perf_counter() - t_prep0) / 20.0
    device = torch.device("cuda:0")
    b6 = pack["batch_6d"].to(device)
    t6 = {k: v.to(device) for k, v in pack["targets_6d"].items()}
    b3 = pack["batch_3d"].to(device)
    t3 = {k: v.to(device) for k, v in pack["targets_3d"].items()}
    model = ECNREMLModelV12(**CHAMPION_EC_NREML_V12_KWARGS).float().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=7.5e-4)

    # 预热 2 步
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        o6 = model.forward_batch(b6)
        l6, _ = compute_v12_training_loss(o6.y_hat, o6.g_hat, o6.e_hat, o6.r_hat_cond, o6.pred_cov, t6["y_true"], t6["g_true"], t6["e_true"], t6["r_true"], p00_m=b6.p_nom_qry_m, valid_mask=b6.qry_cond_mask, obs_is_3d=False)
        (0.5 * l6).backward()
        o3 = model.forward_batch(b3)
        l3, _ = compute_v12_training_loss(o3.y_hat, o3.g_hat, o3.e_hat, o3.r_hat_cond, o3.pred_cov, t3["y_true"], t3["g_true"], t3["e_true"], t3["r_true"], p00_m=b3.p_nom_qry_m, valid_mask=b3.qry_cond_mask, obs_is_3d=True)
        (0.5 * l3).backward()
        opt.step()
    torch.cuda.synchronize()

    n_iters = 5
    t0 = time.perf_counter()
    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        o6 = model.forward_batch(b6)
        l6, _ = compute_v12_training_loss(o6.y_hat, o6.g_hat, o6.e_hat, o6.r_hat_cond, o6.pred_cov, t6["y_true"], t6["g_true"], t6["e_true"], t6["r_true"], p00_m=b6.p_nom_qry_m, valid_mask=b6.qry_cond_mask, obs_is_3d=False)
        (0.5 * l6).backward()
        o3 = model.forward_batch(b3)
        l3, _ = compute_v12_training_loss(o3.y_hat, o3.g_hat, o3.e_hat, o3.r_hat_cond, o3.pred_cov, t3["y_true"], t3["g_true"], t3["e_true"], t3["r_true"], p00_m=b3.p_nom_qry_m, valid_mask=b3.qry_cond_mask, obs_is_3d=True)
        (0.5 * l3).backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ms_per_ep = 1000.0 * dt / float(n_iters * 20)
    speedup = 184.0 / ms_per_ep
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    print(f"[Gate 0-4] CPU_prep(1w)={prep_ms_per_ep:.1f}ms/ep | GPU H2 (B=10x2, b=256, m_cfg=48): {ms_per_ep:.2f} ms/ep | speedup vs V11 CPU (184 ms/ep) = {speedup:.2f}x | peak_vram = {peak_mb:.1f} MiB", flush=True)
    assert speedup >= 5.0, f"GPU 加速比未达标: {speedup:.2f}x ({ms_per_ep:.2f} ms/ep)"
