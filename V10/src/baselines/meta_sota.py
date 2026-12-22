"""V10 外部全球顶会/顶刊元学习与算子学习 SOTA 对照基线（在 GER-v10 Train 7,420 统一元训练、Val-2120 择优）。

包含 4 个来自机器学习与科学计算顶会/顶刊、分属不同技术路线的权威 SOTA 模型：
1. `PhysTNPDModel`（S5: `phys_tnp_d`）
   - 文献依据：T. Nguyen & A. Grover (2022), *ICML 2022*,
     "Transformer Neural Processes: Uncertainty-Aware Meta Learning Via Sequence Modeling".
   - 官方架构超参：d_model=128, n_layers=6, n_heads=4, d_ff=256, lr=5e-4, AdamW + Cosine, grad_clip=1.0。
   - V10 适配：在零参数 Pitman 物理商空间基底之上，以标准 TNP-D 上下文自注意 + 查询交叉注意（严格目标间屏蔽）
     推断构型残差 R 均值与异方差 6×6 协方差，并输出轻量门控精修 G/E。
2. `ANPMultiHeadModel`（S6: `anp_multihead`）
   - 文献依据：H. Kim et al. (2019), *ICLR 2019*, "Attentive Neural Processes".
   - 官方架构超参（DeepMind）：d=128, 8 头多头注意力（Deterministic 路径）+ 全局潜变量路径（Latent 路径）
     + 3 层编解码 MLP, Adam lr=5e-4。
   - V10 适配：纯数据驱动上下文元学习代表（不调用解析物理求解器），直接从支持集上下文三头预测 G/E/R 与协方差，
     正面对比“纯数据元学习 vs 机理-数据耦合”在跨拓扑 Test-OOD 与 9 台真机上的本质差距。
3. `PhysDKTModel`（S7: `phys_dkt`）
   - 文献依据：M. Patacchiola et al. (2020), *NeurIPS 2020 Spotlight*,
     "Bayesian Meta-Learning for the Few-Shot Setting via Deep Kernels".
   - 官方架构超参：共享 3 层 MLP 深度核特征提取器（hidden=128, d_emb=32）+ 精确高斯过程（Matérn-3/2 深度核）
     跨任务联合元训练（Adam lr=1e-3, Cosine），推理期零内循环闭式 GP 后验推断。
   - V10 适配：耦合标准物理 POE+VJM 基底分离 G/E，后端采用标准共享深度核 GP（不含变差图 GAT、伴随算子核与异方差网）。
4. `PhysDeepONetModel`（S8: `phys_deeponet`）
   - 文献依据：L. Lu, P. Jin, G. Pang, Z. Zhang, & G. E. Karniadakis (2021), *Nature Machine Intelligence*, 3:218–229,
     "Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators".
   - 官方架构超参：Branch Net（置换不变集合传感器编码器，3 层 MLP, hidden=128）+ Trunk Net（4 层平滑 tanh/GELU MLP,
     hidden=128）+ p=128 潜维双线性内积算子融合，Adam lr=1e-3 + Cosine。
   - V10 适配：耦合标准物理 POE+VJM 基底分离 G/E，由 Branch-Trunk 算子网络直接映射支持集残余场至查询构型非刚体误差 R。

所有模型均严格满足 V10 层 5 闭环输出契约（y_hat == g_hat + e_hat + r_hat_cond、协方差对称严格正定、
R 严格只依赖构型 q 零负载泄漏），并原生支持 full / missing_obs_q / missing_obs_q_rot 三档视图。
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from V10.src.models.quotient_base import (
    ModelForwardOutputV10,
    PreparedEpisodeV10,
    V10ModelBase,
    build_tcp_obs_system,
    ensure_spd_6x6,
    restore_from_quotient_v10,
    safe_cholesky,
    solve_nnls_qp_diff,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


def _solve_phys_ge_base_torch(
    y_tcp: torch.Tensor,          # (b, d_obs) float64
    xg_tcp: torch.Tensor,         # (b, d_obs, r_g)
    xe_tcp: torch.Tensor,         # (b, d_obs, d_e)
    well_rank: int,
    lam_g2: torch.Tensor,         # scalar > 0
    lam_e: torch.Tensor,          # scalar > 0
) -> dict[str, torch.Tensor]:
    """统一可微解析物理 POE+VJM 基底求解（Schur 补 + KKT NNLS-QP），返回 G/E 系数、支持集残余与认知协方差。"""
    b, d_obs = y_tcp.shape
    r_g = xg_tcp.shape[-1]
    d_e = xe_tcp.shape[-1]
    dev = y_tcp.device

    G_flat = xg_tcp.reshape(b * d_obs, r_g)
    E_flat = xe_tcp.reshape(b * d_obs, d_e)
    y_flat = y_tcp.reshape(b * d_obs)

    H_GG = G_flat.T @ G_flat
    H_GE = G_flat.T @ E_flat
    H_EE = E_flat.T @ E_flat
    g_G = G_flat.T @ y_flat
    g_E = E_flat.T @ y_flat

    if r_g > 0:
        tr_g = torch.clamp(torch.trace(H_GG) / max(r_g, 1), min=1e-12)
        pen_g = torch.zeros((r_g,), dtype=torch.float64, device=dev)
        if well_rank < r_g:
            pen_g[well_rank:] = lam_g2 * tr_g
        H_GG_reg = 0.5 * (H_GG + H_GG.T) + torch.diag(pen_g) + (1e-10 * tr_g) * torch.eye(r_g, dtype=torch.float64, device=dev)
        L_GG = safe_cholesky(H_GG_reg)
        A_inv_GE = torch.cholesky_solve(H_GE, L_GG)
        A_inv_gG = torch.cholesky_solve(g_G.unsqueeze(-1), L_GG).squeeze(-1)
    else:
        tr_g = torch.tensor(1.0, dtype=torch.float64, device=dev)
        H_GG_reg = torch.zeros((0, 0), dtype=torch.float64, device=dev)
        A_inv_GE = torch.zeros((0, d_e), dtype=torch.float64, device=dev)
        A_inv_gG = torch.zeros((0,), dtype=torch.float64, device=dev)

    tr_e = torch.clamp(torch.trace(H_EE) / max(d_e, 1), min=1e-12)
    Q_E = 0.5 * (H_EE + H_EE.T) - H_GE.T @ A_inv_GE + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)
    Q_E = 0.5 * (Q_E + Q_E.T)
    c_E = g_E - H_GE.T @ A_inv_gG

    theta_E = solve_nnls_qp_diff(Q_E, c_E)
    gamma_G = A_inv_gG - A_inv_GE @ theta_E if r_g > 0 else torch.zeros((0,), dtype=torch.float64, device=dev)
    res_flat = y_flat - (G_flat @ gamma_G if r_g > 0 else 0.0) - E_flat @ theta_E
    res_bd = res_flat.view(b, d_obs)

    dof = float(max(b * d_obs - well_rank - min(d_e, b // 2), d_obs))
    sigma2 = torch.clamp(torch.dot(res_flat, res_flat) / dof, min=1e-5)

    d_tot = r_g + d_e
    H_tot = torch.zeros((d_tot, d_tot), dtype=torch.float64, device=dev)
    if r_g > 0:
        H_tot[:r_g, :r_g] = H_GG_reg
        H_tot[:r_g, r_g:] = H_GE
        H_tot[r_g:, :r_g] = H_GE.T
    H_tot[r_g:, r_g:] = 0.5 * (H_EE + H_EE.T) + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)
    H_tot = 0.5 * (H_tot + H_tot.T) + (1e-9 * torch.maximum(tr_g, tr_e)) * torch.eye(d_tot, dtype=torch.float64, device=dev)
    L_tot = safe_cholesky(H_tot)
    Sigma_GE = sigma2 * torch.cholesky_inverse(L_tot)

    return {
        "gamma_G": gamma_G,
        "theta_E": theta_E,
        "res_bd": res_bd,
        "sigma2": sigma2,
        "Sigma_GE": Sigma_GE,
    }


def _aggregate_res_unique(res_bd: torch.Tensor, u_inv: torch.Tensor, u_cnt: int) -> tuple[torch.Tensor, torch.Tensor]:
    """按唯一构型聚合支持集物理残余均值 (U, d) 与每构型采样计数 (U, 1)。"""
    d = res_bd.shape[1]
    dev = res_bd.device
    cnt = torch.zeros((u_cnt, 1), dtype=res_bd.dtype, device=dev)
    cnt.scatter_add_(0, u_inv.unsqueeze(-1), torch.ones((res_bd.shape[0], 1), dtype=res_bd.dtype, device=dev))
    cnt_safe = torch.clamp(cnt, min=1.0)
    r_u = torch.zeros((u_cnt, d), dtype=res_bd.dtype, device=dev)
    r_u.scatter_add_(0, u_inv.unsqueeze(-1).expand(-1, d), res_bd)
    r_u = r_u / cnt_safe
    return r_u, cnt_safe


def _pad_to_6d(arr: torch.Tensor) -> torch.Tensor:
    """将 (N, d_obs)（3 或 6 维）补齐至 (N, 6)。"""
    if arr.shape[-1] == 6:
        return arr
    out = torch.zeros((arr.shape[0], 6), dtype=arr.dtype, device=arr.device)
    out[:, : arr.shape[-1]] = arr
    return out


def _diag_logvar_to_cov6(logvar_6: torch.Tensor, min_var: float = 1e-4) -> torch.Tensor:
    """将 (N, 6) 对数方差转化为对称正定 (N, 6, 6) 协方差矩阵。"""
    v = torch.exp(logvar_6.clamp(-7.0, 4.0)).to(dtype=torch.float64) + min_var
    return torch.diag_embed(v)


def _solve_joint_phys_base(ep: PreparedEpisodeV10, lam_g2: torch.Tensor, lam_e: torch.Tensor) -> dict[str, Any]:
    """在 full 双编码器视图下同步求解关节域与末端域解析物理基底，返回统一字典。"""
    phys = ep.phys
    dev = phys.y_work_norm.device
    d_obs, y_tcp, xg_tcp, xe_tcp, _ = build_tcp_obs_system(phys)
    sol_end = _solve_phys_ge_base_torch(y_tcp, xg_tcp, xe_tcp, phys.well_rank, lam_g2, lam_e)
    r_end_u, cnt_u = _aggregate_res_unique(sol_end["res_bd"], phys.sup_unique_inv, phys.u_cnt)
    r_end_u6 = _pad_to_6d(r_end_u)

    sol_jnt = None
    r_jnt_u6 = None
    if phys.has_dual_encoder:
        assert phys.dq_enc_work_norm is not None and phys.tau_drv_bal_sup is not None
        assert phys.tanh_drv_bal_sup is not None and phys.Phi_E_jnt_bal_qry is not None
        b = phys.b
        X_G_j = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0).expand(b, 6, 6)
        X_E_j = torch.zeros((b, 6, 12), dtype=torch.float64, device=dev)
        j_idx = torch.arange(6, device=dev)
        X_E_j[:, j_idx, j_idx] = phys.tau_drv_bal_sup
        X_E_j[:, j_idx, 6 + j_idx] = phys.tanh_drv_bal_sup
        sol_jnt = _solve_phys_ge_base_torch(phys.dq_enc_work_norm, X_G_j, X_E_j, 6, lam_g2, lam_e)
        r_jnt_u6, _ = _aggregate_res_unique(sol_jnt["res_bd"], phys.sup_unique_inv, phys.u_cnt)

    return {
        "d_obs": d_obs,
        "sol_end": sol_end,
        "r_end_u6": r_end_u6,
        "cnt_u": cnt_u,
        "sol_jnt": sol_jnt,
        "r_jnt_u6": r_jnt_u6,
    }


def _restore_hybrid_residual(
    ep: PreparedEpisodeV10,
    base: dict[str, Any],
    *,
    r_end_tcp_cfg: torch.Tensor,          # (M_cfg, 6) float64
    cov_end_tcp_cfg: torch.Tensor,        # (M_cfg, 6, 6) float64
    r_jnt_cfg: torch.Tensor | None = None,
    cov_jnt_cfg: torch.Tensor | None = None,
) -> ModelForwardOutputV10:
    """将 S5/S7/S8 的残差预测与解析物理基底精确合成层 5 闭合输出。"""
    phys = ep.phys
    sol_end = base["sol_end"]
    if base["d_obs"] == 3:
        # 3D 视图下保持不可观旋转残差均值为 0，旋转方差保底
        r_end_tcp = torch.zeros_like(r_end_tcp_cfg)
        r_end_tcp[:, :3] = r_end_tcp_cfg[:, :3]
    else:
        r_end_tcp = r_end_tcp_cfg

    r_end_left = tcp_bal_to_left_phys_torch(r_end_tcp, phys.p_nom_qry_u_m)
    cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(cov_end_tcp_cfg, phys.p_nom_qry_u_m)
    Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
    cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, sol_end["Sigma_GE"], Phi_GE_qry)
    cov_end_cond = cov_krig_left[phys.query_indices] + cov_epi_end

    dq0_jnt, theta_e_jnt, cov_jnt_cond = None, None, None
    if phys.has_dual_encoder and base["sol_jnt"] is not None:
        sol_jnt = base["sol_jnt"]
        assert phys.Phi_E_jnt_bal_qry is not None
        dq0_jnt = sol_jnt["gamma_G"]
        theta_e_jnt = sol_jnt["theta_E"]
        Phi_GE_j = torch.cat((1e-3 * phys.A_adj_qry, phys.Phi_E_jnt_bal_qry), dim=-1)
        cov_end_cond = cov_end_cond + torch.einsum("mab,bc,mdc->mad", Phi_GE_j, sol_jnt["Sigma_GE"], Phi_GE_j)
        if cov_jnt_cfg is not None:
            cov_jnt_cond = cov_jnt_cfg[phys.query_indices]

    return restore_from_quotient_v10(
        phys,
        gamma_g_end=sol_end["gamma_G"],
        theta_e_end=sol_end["theta_E"],
        r_end_cfg_left=r_end_left,
        cov_end_cond_left=cov_end_cond,
        dq0_jnt_mrad=dq0_jnt,
        theta_e_jnt=theta_e_jnt,
        r_jnt_cfg_mrad=r_jnt_cfg,
        cov_jnt_cond_mrad2=cov_jnt_cond,
    )


# ==============================================================================
# S5: Phys-TNP-D (Nguyen & Grover, ICML 2022 - Transformer Neural Processes)
# ==============================================================================
class _TNPDBlock(nn.Module):
    """官方 TNP-D 注意力块（Pre-LN 稳定版）：支持集全自注意力 + 查询集仅向支持集交叉注意力（零目标间泄漏）。"""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1_c = nn.LayerNorm(d_model)
        self.norm1_t = nn.LayerNorm(d_model)
        self.ffn_c = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.ffn_t = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.norm2_c = nn.LayerNorm(d_model)
        self.norm2_t = nn.LayerNorm(d_model)

    def forward(self, h_ctx: torch.Tensor, h_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Pre-LN 结构确保 6 层 TNP-D 跨注意梯度畅通，避免 Post-LN 深层注意力塌缩
        nc = self.norm1_c(h_ctx)
        nt = self.norm1_t(h_tgt)
        c_att, _ = self.self_attn(nc, nc, nc, need_weights=False)
        t_att, _ = self.self_attn(nt, nc, nc, need_weights=False)
        h_ctx = h_ctx + c_att
        h_tgt = h_tgt + t_att

        h_ctx = h_ctx + self.ffn_c(self.norm2_c(h_ctx))
        h_tgt = h_tgt + self.ffn_t(self.norm2_t(h_tgt))
        return h_ctx, h_tgt


class _TNPDDomainHead(nn.Module):
    """单域 6 层官方超参 TNP-D 序列神经过程（d_model=128, n_layers=6, n_heads=4, d_ff=256）。

    严格遵循 Nguyen & Grover (ICML 2022) 官方实现：
    上下文点 [x_c, y_c, is_ctx=1] 与目标点 [x_t, 0, is_ctx=0] 经由同一共享 embedder 映射至对齐几何嵌入空间，
    并经 6 层 Pre-LN TNP-D 注意力块输出查询残差均值与 6×6 对角协方差。
    """

    def __init__(self, x_dim: int = 30, y_dim: int = 6, d_model: int = 128, n_layers: int = 6, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        # 共享嵌入输入：[x(30), y_or_0(6), is_ctx_flag(1), log_cnt(1), budget_vis(5)] = 43
        in_dim = x_dim + y_dim + 7
        self.shared_embed = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([_TNPDBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, y_dim * 2))

    def forward(
        self,
        x_sup: torch.Tensor,    # (U, 30) f32
        y_sup: torch.Tensor,    # (U, 6) f32
        cnt_u: torch.Tensor,    # (U, 1) f32
        x_qry: torch.Tensor,    # (M, 30) f32
        bv: torch.Tensor,       # (5,) f32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u, m = x_sup.shape[0], x_qry.shape[0]
        bv_u = bv.unsqueeze(0).expand(u, -1)
        bv_m = bv.unsqueeze(0).expand(m, -1)
        ones_u = torch.ones((u, 1), dtype=x_sup.dtype, device=x_sup.device)
        zeros_m_y = torch.zeros((m, y_sup.shape[1]), dtype=x_sup.dtype, device=x_sup.device)
        zeros_m_2 = torch.zeros((m, 2), dtype=x_sup.dtype, device=x_sup.device)

        ctx_in = torch.cat((x_sup, y_sup, ones_u, torch.log1p(cnt_u), bv_u), dim=-1)
        tgt_in = torch.cat((x_qry, zeros_m_y, zeros_m_2, bv_m), dim=-1)
        h_c = self.shared_embed(ctx_in).unsqueeze(0)
        h_t = self.shared_embed(tgt_in).unsqueeze(0)
        for blk in self.blocks:
            h_c, h_t = blk(h_c, h_t)
        out = self.out_head(self.final_norm(h_t.squeeze(0)))  # (M, 12)
        mu = out[:, :6].to(dtype=torch.float64)
        cov6 = _diag_logvar_to_cov6(out[:, 6:])
        return mu, cov6


class PhysTNPDModel(V10ModelBase):
    """S5：物理基底 + 官方 6 层 Transformer Neural Processes（Nguyen & Grover, ICML 2022）。"""

    route_name: str = "phys_tnp_d"

    def __init__(self, d_model: int = 128, n_layers: int = 6, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.log_lam_g2 = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float64))
        self.log_lam_e = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float64))
        self.end_tnp = _TNPDDomainHead(30, 6, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff)
        self.jnt_tnp = _TNPDDomainHead(30, 6, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.end_tnp, self.jnt_tnp)

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        lam_g2 = torch.exp(self.log_lam_g2.clamp(math.log(1e-4), math.log(1.0)))
        lam_e = torch.exp(self.log_lam_e.clamp(math.log(1e-4), math.log(1.0)))
        base = _solve_joint_phys_base(ep, lam_g2, lam_e)
        gr, phys = ep.gr, ep.phys

        x_sup = gr.cfg_feat_sup_u
        x_qry = gr.cfg_feat_qry_u
        bv = gr.budget_visibility_vec
        cnt_f32 = base["cnt_u"].to(dtype=torch.float32)

        r_end_tcp, cov_end_tcp = self.end_tnp(x_sup, base["r_end_u6"].to(dtype=torch.float32), cnt_f32, x_qry, bv)
        r_jnt_cfg, cov_jnt_cfg = None, None
        if phys.has_dual_encoder and base["r_jnt_u6"] is not None:
            r_jnt_cfg, cov_jnt_cfg = self.jnt_tnp(x_sup, base["r_jnt_u6"].to(dtype=torch.float32), cnt_f32, x_qry, bv)
        return _restore_hybrid_residual(
            ep, base,
            r_end_tcp_cfg=r_end_tcp, cov_end_tcp_cfg=cov_end_tcp,
            r_jnt_cfg=r_jnt_cfg, cov_jnt_cfg=cov_jnt_cfg,
        )


# ==============================================================================
# S6: ANP-MultiHead (Kim et al., ICLR 2019 - Pure Data-Driven Attentive Neural Processes)
# ==============================================================================
class ANPMultiHeadModel(V10ModelBase):
    """S6：纯数据驱动多头注意力神经过程（Kim et al., ICLR 2019，DeepMind 官方 d=128, 8 头超参）。

    不嵌入解析物理运动学/弹性求解器，直接以支持集构型、归一化静力矩代理与观测为上下文，
    经 Deterministic 8 头注意力路径 + Latent 全局潜路径三头预测 G / E / R 与 6×6 协方差
    （其中 R 解码头严格仅吃查询构型特征，保障物理零负载泄漏契约）。
    """

    route_name: str = "anp_multihead"

    def __init__(self, d_model: int = 128, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        # 上下文点特征：cfg_feat(30) + tau_load_norm(6) + y_tcp6(6) + obs_mask(6) + dq_enc(6) + bv(5) = 59
        self.det_enc = nn.Sequential(
            nn.Linear(59, d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.lat_enc = nn.Sequential(
            nn.Linear(59, d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.lat_to_mu = nn.Linear(d_model, d_model)
        self.lat_to_logstd = nn.Linear(d_model, d_model)

        # Deterministic 路径：2 层 8 头自注意力 + 8 头交叉注意力（遵循官方 ANP）
        self.ctx_sa1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ctx_sa2 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_sa1 = nn.LayerNorm(d_model)
        self.norm_sa2 = nn.LayerNorm(d_model)

        self.k_proj = nn.Sequential(nn.Linear(36, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_proj = nn.Sequential(nn.Linear(36, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ca = nn.LayerNorm(d_model)

        # 查询构型专用交叉注意力（供 R 头使用，零负载输入！）
        self.k_proj_cfg = nn.Sequential(nn.Linear(30, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_proj_cfg = nn.Sequential(nn.Linear(30, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cross_attn_cfg = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ca_cfg = nn.LayerNorm(d_model)

        # 三源独立 3 层解码器（G 头与 R 头仅依构型，E 头依构型+负载特征）
        def _dec(in_d: int, out_d: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_d, d_model), nn.GELU(),
                nn.Linear(d_model, d_model), nn.GELU(),
                nn.Linear(d_model, out_d),
            )

        self.dec_g = _dec(30 + d_model * 2, 6)
        self.dec_r = _dec(30 + d_model * 2, 6)
        self.dec_e = _dec(36 + d_model * 2, 6)
        self.dec_logvar = _dec(36 + d_model * 2, 6)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self,)

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        gr, eb, phys = ep.gr, ep.eb, ep.phys
        dev = phys.y_work_norm.device
        b, m_cfg, m_cond = phys.b, phys.m_cfg, phys.m_cond

        # 支持集与查询集纯数据构型 + 归一化负载力矩特征（不调用任何物理求解器！）
        cfg_sup = gr.cfg_feat_sup_u[phys.sup_unique_inv]  # (b, 30)
        cfg_qry_u = gr.cfg_feat_qry_u                     # (M_cfg, 30)
        cfg_qry_c = cfg_qry_u[phys.query_indices]         # (M_cond, 30)

        tau_sup = eb.tau_tilde_sup[:, :, 0]               # (b, 6) 驱动力矩无量纲特征
        tau_qry = eb.tau_tilde_qry[:, :, 0]               # (M_cond, 6)
        x_sup_36 = torch.cat((cfg_sup, tau_sup), dim=-1)
        x_qry_36 = torch.cat((cfg_qry_c, tau_qry), dim=-1)

        # 商空间白化观测（TCP 均衡坐标，不含物理刚体分解，仅作基本量纲归一化以便跨机型训练稳定）
        y_tcp6 = phys.y_work_tcp_dense.to(dtype=torch.float32)  # (b, 6)
        dq_sup = gr.dq_enc_norm if gr.dq_enc_norm is not None else torch.zeros((b, 6), dtype=torch.float32, device=dev)
        bv_b = gr.budget_visibility_vec.unsqueeze(0).expand(b, -1)
        ctx_in = torch.cat((x_sup_36, y_tcp6, gr.obs_dim_mask, dq_sup, bv_b), dim=-1)  # (b, 59)

        # 1) Deterministic 路径
        h_d = self.det_enc(ctx_in).unsqueeze(0)  # (1, b, D)
        sa1, _ = self.ctx_sa1(h_d, h_d, h_d, need_weights=False)
        h_d = self.norm_sa1(h_d + sa1)
        sa2, _ = self.ctx_sa2(h_d, h_d, h_d, need_weights=False)
        h_d = self.norm_sa2(h_d + sa2)

        # 2) Latent 路径（全局均值聚合）
        h_l = self.lat_enc(ctx_in).mean(dim=0)  # (D,)
        z_mu = self.lat_to_mu(h_l)
        if self.training:
            z_std = 0.1 + 0.9 * torch.sigmoid(self.lat_to_logstd(h_l))
            z = z_mu + z_std * torch.randn_like(z_mu)
        else:
            z = z_mu

        # 3) 构型-负载交叉注意（用于 E 与协方差）+ 纯构型交叉注意（用于 G 与 R）
        q_c = self.q_proj(x_qry_36).unsqueeze(0)
        k_c = self.k_proj(x_sup_36).unsqueeze(0)
        r_cond_att, _ = self.cross_attn(q_c, k_c, h_d, need_weights=False)
        r_cond_att = self.norm_ca(r_cond_att.squeeze(0))

        q_u = self.q_proj_cfg(cfg_qry_u).unsqueeze(0)
        k_u = self.k_proj_cfg(cfg_sup).unsqueeze(0)
        r_cfg_att, _ = self.cross_attn_cfg(q_u, k_u, h_d, need_weights=False)
        r_cfg_att = self.norm_ca_cfg(r_cfg_att.squeeze(0))

        z_u = z.unsqueeze(0).expand(m_cfg, -1)
        z_c = z.unsqueeze(0).expand(m_cond, -1)
        in_cfg = torch.cat((cfg_qry_u, r_cfg_att, z_u), dim=-1)
        in_cond = torch.cat((x_qry_36, r_cond_att, z_c), dim=-1)

        g_delta_tcp_u = self.dec_g(in_cfg).to(dtype=torch.float64)
        r_tcp_u = self.dec_r(in_cfg).to(dtype=torch.float64)
        e_tcp_c = self.dec_e(in_cond).to(dtype=torch.float64)
        cov_tcp_c = _diag_logvar_to_cov6(self.dec_logvar(in_cond))

        if phys.all_obs_3d:
            r_tcp_u = torch.cat((r_tcp_u[:, :3], torch.zeros((m_cfg, 3), dtype=torch.float64, device=dev)), dim=-1)

        # 映射回左坐标卡物理单位（叠加商空间零参数初始平移量，保持严格闭合 y_hat = g_hat + e_hat + r_cond）
        s = phys.scale_work
        s2 = s * s
        g_base = torch.einsum("qab,b->qa", phys.Phi_G_qry, phys.theta_G_init)
        if phys.has_dual_encoder and phys.dq0_init_rad is not None:
            g_base = g_base + torch.einsum("qab,b->qa", phys.A_adj_qry, phys.dq0_init_rad)

        g_delta_left = s * tcp_bal_to_left_phys_torch(g_delta_tcp_u, phys.p_nom_qry_u_m)[phys.query_indices]
        g_hat = g_base + g_delta_left
        e_hat = s * tcp_bal_to_left_phys_torch(e_tcp_c, phys.p_nom_qry_u_m[phys.query_indices])
        r_mean = s * tcp_bal_to_left_phys_torch(r_tcp_u, phys.p_nom_qry_u_m)
        cov_left = s2 * tcp_bal_cov_to_left_phys_cov_torch(cov_tcp_c, phys.p_nom_qry_u_m[phys.query_indices])
        pred_cov = ensure_spd_6x6(cov_left, scale2_floor=1e-8 * s2)
        y_hat = g_hat + e_hat + r_mean[phys.query_indices]

        return ModelForwardOutputV10(
            y_hat=y_hat, g_hat=g_hat, e_hat=e_hat, r_mean=r_mean, pred_cov=pred_cov,
        )


# ==============================================================================
# S7: Phys-DKT (Patacchiola et al., NeurIPS 2020 - Deep Kernel Transfer)
# ==============================================================================
class _DKTExactGPHead(nn.Module):
    """官方 Deep Kernel Transfer 精确高斯过程层（共享 3 层 MLP 特征提取器 + Matérn-3/2 深度核）。"""

    def __init__(self, in_dim: int = 30, hidden: int = 128, emb_dim: int = 32, out_dim: int = 6) -> None:
        super().__init__()
        self.feat_net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, emb_dim),
        )
        self.log_ell = nn.Parameter(torch.zeros((emb_dim,), dtype=torch.float64))
        self.log_sig2 = nn.Parameter(torch.zeros((out_dim,), dtype=torch.float64))
        self.log_noise = nn.Parameter(torch.full((out_dim,), math.log(0.1), dtype=torch.float64))

    def forward(
        self,
        x_sup: torch.Tensor,   # (U, 30) f32
        r_sup: torch.Tensor,   # (U, 6) f64
        cnt_u: torch.Tensor,   # (U, 1) f64
        x_qry: torch.Tensor,   # (M, 30) f32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = r_sup.device
        u, m = x_sup.shape[0], x_qry.shape[0]
        z_s = self.feat_net(x_sup).to(dtype=torch.float64)
        z_q = self.feat_net(x_qry).to(dtype=torch.float64)
        inv_l = torch.exp(-self.log_ell.clamp(-2.5, 3.0))

        # 精确 Matérn-3/2 深度核（向量化欧氏距离）
        zs_sc = z_s * inv_l[None, :]
        zq_sc = z_q * inv_l[None, :]
        d_ss = torch.cdist(zs_sc, zs_sc, p=2.0).clamp_min(0.0)
        d_qs = torch.cdist(zq_sc, zs_sc, p=2.0).clamp_min(0.0)
        s_ss = math.sqrt(3.0) * d_ss
        s_qs = math.sqrt(3.0) * d_qs
        K_ss = (1.0 + s_ss) * torch.exp(-s_ss)
        K_qs = (1.0 + s_qs) * torch.exp(-s_qs)

        sig2 = torch.exp(self.log_sig2.clamp(-5.0, 4.0))       # (6,)
        noise = torch.exp(self.log_noise.clamp(-6.0, 3.0))     # (6,)
        inv_cnt = (1.0 / cnt_u.squeeze(-1)).clamp_min(1e-6)    # (U,)

        eye_u = torch.eye(u, dtype=torch.float64, device=dev)
        # 6 通道并行精确 Cholesky：C_c = sig2_c * K_ss + noise_c * diag(1/cnt_u)
        C_batch = sig2[:, None, None] * K_ss.unsqueeze(0) + (noise[:, None] * inv_cnt[None, :]).diag_embed() + 1e-5 * eye_u.unsqueeze(0)
        L_batch = safe_cholesky(C_batch)  # (6, U, U)

        rhs = r_sup.T.unsqueeze(-1)       # (6, U, 1)
        alpha = torch.cholesky_solve(rhs, L_batch).squeeze(-1)  # (6, U)
        mu_q = (sig2[:, None] * (alpha @ K_qs.T)).T             # (M, 6)

        # 精确 GP 后验方差（含观测噪声项以覆盖单点新观测）
        rhs_k = (sig2[:, None, None] * K_qs.T.unsqueeze(0))     # (6, U, M)
        v_k = torch.linalg.solve_triangular(L_batch, rhs_k, upper=False)
        var_q = torch.clamp(sig2[:, None] - torch.sum(v_k ** 2, dim=1), min=1e-5) + noise[:, None]  # (6, M)
        cov_q = torch.diag_embed(var_q.T)  # (M, 6, 6)
        return mu_q, cov_q


class PhysDKTModel(V10ModelBase):
    """S7：物理基底 + 官方 Deep Kernel Transfer 精确高斯过程元学习（Patacchiola et al., NeurIPS 2020）。"""

    route_name: str = "phys_dkt"

    def __init__(self, hidden: int = 128, emb_dim: int = 32) -> None:
        super().__init__()
        self.log_lam_g2 = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float64))
        self.log_lam_e = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float64))
        self.end_dkt = _DKTExactGPHead(in_dim=30, hidden=hidden, emb_dim=emb_dim, out_dim=6)
        self.jnt_dkt = _DKTExactGPHead(in_dim=30, hidden=hidden, emb_dim=emb_dim, out_dim=6)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.end_dkt, self.jnt_dkt)

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        lam_g2 = torch.exp(self.log_lam_g2.clamp(math.log(1e-4), math.log(1.0)))
        lam_e = torch.exp(self.log_lam_e.clamp(math.log(1e-4), math.log(1.0)))
        base = _solve_joint_phys_base(ep, lam_g2, lam_e)
        gr, phys = ep.gr, ep.phys

        r_end_tcp, cov_end_tcp = self.end_dkt(gr.cfg_feat_sup_u, base["r_end_u6"], base["cnt_u"], gr.cfg_feat_qry_u)
        r_jnt_cfg, cov_jnt_cfg = None, None
        if phys.has_dual_encoder and base["r_jnt_u6"] is not None:
            r_jnt_cfg, cov_jnt_cfg = self.jnt_dkt(gr.cfg_feat_sup_u, base["r_jnt_u6"], base["cnt_u"], gr.cfg_feat_qry_u)
        return _restore_hybrid_residual(
            ep, base,
            r_end_tcp_cfg=r_end_tcp, cov_end_tcp_cfg=cov_end_tcp,
            r_jnt_cfg=r_jnt_cfg, cov_jnt_cfg=cov_jnt_cfg,
        )


# ==============================================================================
# S8: Phys-DeepONet (Lu et al., Nature Machine Intelligence 2021 - Deep Operator Network)
# ==============================================================================
class _SetDeepONetHead(nn.Module):
    """官方 Branch-Trunk 深度算子网络（Lu et al., Nature MI 2021：虚拟规范传感器网格 Branch + 4 层平滑 Trunk + p=128 双线性内积）。

    针对非规则散乱支持集，先用可学习多头虚拟传感器探针（M_sen=64）以归一化空间核插值出固定维传感器网格读数
    u_grid = W(x_sup) @ r_sup（严格保留零均值高频空间场而不在均值池化中抵消），再送入标准 3 层 Branch MLP
    并与标准 4 层 Tanh Trunk MLP 做 p=128 潜维内积输出算子预测。
    """

    def __init__(self, x_dim: int = 30, y_dim: int = 6, hidden: int = 128, p_dim: int = 128, n_sensors: int = 64) -> None:
        super().__init__()
        self.y_dim = y_dim
        self.p_dim = p_dim
        self.n_sensors = n_sensors
        # 将不规则支持点坐标软插值至 M_sen 个固定虚拟传感器探针（忠实还原 DeepONet 固定传感器网格输入）
        self.sensor_key = nn.Sequential(
            nn.Linear(x_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),
        )
        self.sensor_probes = nn.Parameter(torch.randn(n_sensors, hidden) * (1.0 / math.sqrt(hidden)))
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.25), dtype=torch.float32))

        # 官方 Lu et al. (2021) 3 层 Branch MLP（输入为 64 个传感器网格读数 × 6 维 + 密度 + 预算可见度）
        branch_in = n_sensors * (y_dim + 1) + 5
        self.branch_mlp = nn.Sequential(
            nn.Linear(branch_in, hidden * 2), nn.GELU(),
            nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Linear(hidden, y_dim * p_dim),
        )
        # 官方 4 层平滑 Trunk Net（编码连续查询构型坐标）
        self.trunk = nn.Sequential(
            nn.Linear(x_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, p_dim),
        )
        self.bias_out = nn.Parameter(torch.zeros((y_dim,), dtype=torch.float32))
        self.logvar_head = nn.Sequential(
            nn.Linear(p_dim + y_dim + 5, hidden), nn.GELU(),
            nn.Linear(hidden, y_dim),
        )

    def forward(
        self,
        x_sup: torch.Tensor,    # (U, 30) f32
        y_sup: torch.Tensor,    # (U, 6) f32
        cnt_u: torch.Tensor,    # (U, 1) f32
        x_qry: torch.Tensor,    # (M, 30) f32
        bv: torch.Tensor,       # (5,) f32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = x_qry.shape[0]
        k_s = F.normalize(self.sensor_key(x_sup), dim=-1)                # (U, H)
        q_p = F.normalize(self.sensor_probes, dim=-1)                    # (S, H)
        temp = torch.exp(self.log_temp.clamp(math.log(0.05), math.log(2.0)))
        logits = (q_p @ k_s.T) / temp                                    # (S, U)
        w_sen = torch.softmax(logits, dim=-1)                            # (S, U)
        u_grid = w_sen @ y_sup                                           # (S, 6) 严格线性保幅值！
        c_grid = w_sen @ torch.log1p(cnt_u)                              # (S, 1)

        branch_vec = torch.cat((u_grid.reshape(-1), c_grid.reshape(-1), bv), dim=-1)
        b_coef = self.branch_mlp(branch_vec).view(self.y_dim, self.p_dim)  # (6, P)

        t_qry = self.trunk(x_qry)  # (M, P)
        # 官方 DeepONet 双线性内积算子输出：G(u)(q_*) = sum_k b_k(u) * t_k(q_*) + b_0
        mu = (t_qry @ b_coef.T) / math.sqrt(float(self.p_dim)) + self.bias_out[None, :]  # (M, 6)

        y_std = torch.sqrt(torch.mean(y_sup ** 2, dim=0) + 1e-4).unsqueeze(0).expand(m, -1)
        bv_m = bv.unsqueeze(0).expand(m, -1)
        lv = self.logvar_head(torch.cat((t_qry, y_std, bv_m), dim=-1))
        cov6 = _diag_logvar_to_cov6(lv)
        return mu.to(dtype=torch.float64), cov6


class PhysDeepONetModel(V10ModelBase):
    """S8：物理基底 + 官方 Branch-Trunk 深度算子网络（Lu et al., Nature Machine Intelligence 2021）。"""

    route_name: str = "phys_deeponet"

    def __init__(self, hidden: int = 128, p_dim: int = 128) -> None:
        super().__init__()
        self.log_lam_g2 = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float64))
        self.log_lam_e = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float64))
        self.end_don = _SetDeepONetHead(30, 6, hidden=hidden, p_dim=p_dim)
        self.jnt_don = _SetDeepONetHead(30, 6, hidden=hidden, p_dim=p_dim)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.end_don, self.jnt_don)

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        lam_g2 = torch.exp(self.log_lam_g2.clamp(math.log(1e-4), math.log(1.0)))
        lam_e = torch.exp(self.log_lam_e.clamp(math.log(1e-4), math.log(1.0)))
        base = _solve_joint_phys_base(ep, lam_g2, lam_e)
        gr, phys = ep.gr, ep.phys
        cnt_f32 = base["cnt_u"].to(dtype=torch.float32)

        r_end_tcp, cov_end_tcp = self.end_don(gr.cfg_feat_sup_u, base["r_end_u6"].to(dtype=torch.float32), cnt_f32, gr.cfg_feat_qry_u, gr.budget_visibility_vec)
        r_jnt_cfg, cov_jnt_cfg = None, None
        if phys.has_dual_encoder and base["r_jnt_u6"] is not None:
            r_jnt_cfg, cov_jnt_cfg = self.jnt_don(gr.cfg_feat_sup_u, base["r_jnt_u6"].to(dtype=torch.float32), cnt_f32, gr.cfg_feat_qry_u, gr.budget_visibility_vec)
        return _restore_hybrid_residual(
            ep, base,
            r_end_tcp_cfg=r_end_tcp, cov_end_tcp_cfg=cov_end_tcp,
            r_jnt_cfg=r_jnt_cfg, cov_jnt_cfg=cov_jnt_cfg,
        )


__all__ = [
    "ANPMultiHeadModel",
    "PhysDKTModel",
    "PhysDeepONetModel",
    "PhysTNPDModel",
]
