"""V12 外部全球顶会/顶刊跨机型神经与算子学习 SOTA 对照基线（S5–S8，原生批维 GPU 并行）。

严格对齐 V12 双真机视图（pose6d / pos3d）与全 GPU 向量化接口（`V12ModelBase`）：
1. `PhysTNPDModelV12`（S5: `phys_tnp_d`）— Nguyen & Grover, ICML 2022；
2. `ANPMultiHeadModelV12`（S6: `anp_multihead`）— Kim et al., ICLR 2019（纯数据驱动，不嵌入解析求解器）；
3. `PhysDKTModelV12`（S7: `phys_dkt`）— Patacchiola et al., NeurIPS 2020 Spotlight；
4. `PhysDeepONetModelV12`（S8: `phys_deeponet`）— Lu et al., Nature Machine Intelligence 2021。
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from src.models.qp_gpu_v12 import safe_cholesky_batched, solve_nnls_qp_batched_gpu
from src.models.quotient_batched_v12 import (
    BatchedModelOutputV12,
    BatchedPreparedEpisodeV12,
    V12ModelBase,
    ensure_spd_6x6_batched,
    restore_from_quotient_batched_v12,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)
from src.models.registry import register_v12_route


def _solve_phys_ge_base_batched_v12(
    batch: BatchedPreparedEpisodeV12,
    lam_g2: torch.Tensor,
    lam_e: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """批维严格 FP64 解析物理 POE+VJM 基底求解（Zone-2 自身迹标定 + Schur 补 + 纯 GPU NNLS-QP）。"""
    B, b_max, d_obs = batch.y_tcp.shape
    r_max = batch.r_valid_max
    d_e = 24
    dev = batch.y_tcp.device

    mask_bd = batch.sup_valid_mask[:, :, None]  # (B, b_max, 1)
    y_m = batch.y_tcp * mask_bd
    xg_m = batch.X_G_tcp * mask_bd.unsqueeze(-1)
    xe_m = batch.X_E_tcp * mask_bd.unsqueeze(-1)

    G_flat = xg_m.reshape(B, b_max * d_obs, r_max)
    E_flat = xe_m.reshape(B, b_max * d_obs, d_e)
    y_flat = y_m.reshape(B, b_max * d_obs)

    H_GG = torch.bmm(G_flat.transpose(1, 2), G_flat)
    H_GE = torch.bmm(G_flat.transpose(1, 2), E_flat)
    H_EE = torch.bmm(E_flat.transpose(1, 2), E_flat)
    g_G = torch.bmm(G_flat.transpose(1, 2), y_flat.unsqueeze(-1)).squeeze(-1)
    g_E = torch.bmm(E_flat.transpose(1, 2), y_flat.unsqueeze(-1)).squeeze(-1)

    r_idx = torch.arange(r_max, device=dev).unsqueeze(0)
    valid_g = r_idx < batch.valid_rank_vec.unsqueeze(1)
    zone2_g = (r_idx >= batch.well_rank_vec.unsqueeze(1)) & valid_g
    diag_g = torch.diagonal(H_GG, dim1=-2, dim2=-1)
    tr_g = ((diag_g * valid_g).sum(dim=1) / batch.valid_rank_vec.to(torch.float64).clamp_min(1.0)).clamp_min(1e-12)
    n_z2 = zone2_g.to(torch.float64).sum(dim=1)
    tr_g2 = ((diag_g * zone2_g).sum(dim=1) / n_z2.clamp_min(1.0)).clamp_min(1e-12)
    pen_g = torch.where(zone2_g, lam_g2 * tr_g2.unsqueeze(1), torch.zeros_like(diag_g))
    reg_diag = torch.where(valid_g, pen_g + 1e-10 * tr_g.unsqueeze(1), torch.ones_like(diag_g))
    H_GG_reg = 0.5 * (H_GG + H_GG.transpose(1, 2)) + torch.diag_embed(reg_diag)
    L_GG = safe_cholesky_batched(H_GG_reg)
    A_inv_GE = torch.cholesky_solve(H_GE, L_GG)
    A_inv_gG = torch.cholesky_solve(g_G.unsqueeze(-1), L_GG).squeeze(-1)

    tr_e = (torch.diagonal(H_EE, dim1=-2, dim2=-1).sum(dim=1) / float(d_e)).clamp_min(1e-12)
    eye_e = torch.eye(d_e, dtype=torch.float64, device=dev).unsqueeze(0)
    Q_E = 0.5 * (H_EE + H_EE.transpose(1, 2)) - torch.bmm(H_GE.transpose(1, 2), A_inv_GE) + (lam_e * tr_e).view(B, 1, 1) * eye_e
    Q_E = 0.5 * (Q_E + Q_E.transpose(1, 2))
    c_E = g_E - torch.bmm(H_GE.transpose(1, 2), A_inv_gG.unsqueeze(-1)).squeeze(-1)

    theta_E = solve_nnls_qp_batched_gpu(Q_E, c_E)
    gamma_G = (A_inv_gG - torch.bmm(A_inv_GE, theta_E.unsqueeze(-1)).squeeze(-1)) * valid_g.to(dtype=torch.float64)

    res_flat = (
        y_flat
        - torch.bmm(G_flat, gamma_G.unsqueeze(-1)).squeeze(-1)
        - torch.bmm(E_flat, theta_E.unsqueeze(-1)).squeeze(-1)
    )
    res_bd = res_flat.view(B, b_max, d_obs) * mask_bd

    n_obs_f = (batch.b_vec * d_obs).to(dtype=torch.float64)
    dof = (n_obs_f - batch.well_rank_vec.to(torch.float64) - torch.minimum(batch.b_vec // 2, torch.full_like(batch.b_vec, d_e)).to(torch.float64)).clamp_min(float(d_obs))
    sigma2 = (torch.sum(res_bd ** 2, dim=(1, 2)) / dof).clamp_min(1e-5)

    d_tot = r_max + d_e
    H_tot = torch.zeros((B, d_tot, d_tot), dtype=torch.float64, device=dev)
    H_tot[:, :r_max, :r_max] = H_GG_reg
    H_tot[:, :r_max, r_max:] = H_GE
    H_tot[:, r_max:, :r_max] = H_GE.transpose(1, 2)
    H_tot[:, r_max:, r_max:] = 0.5 * (H_EE + H_EE.transpose(1, 2)) + (lam_e * tr_e).view(B, 1, 1) * eye_e
    L_tot = safe_cholesky_batched(H_tot)
    Sigma_GE = sigma2[:, None, None] * torch.cholesky_inverse(L_tot)

    # 聚合到唯一构型 (B, U_max, 6) 与计数 (B, U_max, 1)
    u_max = batch.u_max
    cnt = torch.zeros((B, u_max, 1), dtype=torch.float64, device=dev)
    cnt.scatter_add_(1, batch.sup_unique_inv.unsqueeze(-1), batch.sup_valid_mask.unsqueeze(-1))
    cnt_safe = cnt.clamp_min(1.0)
    r_u = torch.zeros((B, u_max, d_obs), dtype=torch.float64, device=dev)
    r_u.scatter_add_(1, batch.sup_unique_inv.unsqueeze(-1).expand(B, b_max, d_obs), res_bd)
    r_u = (r_u / cnt_safe) * batch.u_valid_mask.to(dtype=torch.float64).unsqueeze(-1)
    if d_obs == 6:
        r_u6 = r_u
    else:
        r_u6 = torch.zeros((B, u_max, 6), dtype=torch.float64, device=dev)
        r_u6[:, :, :3] = r_u

    return {
        "gamma_G": gamma_G,
        "theta_E": theta_E,
        "r_u6": r_u6,
        "cnt_u": cnt_safe,
        "sigma2": sigma2,
        "Sigma_GE": Sigma_GE,
    }


def _diag_logvar_to_cov6_batched(logvar_6: torch.Tensor, min_var: float = 1e-4) -> torch.Tensor:
    v = torch.exp(logvar_6.clamp(-7.0, 4.0)).to(dtype=torch.float64) + min_var
    return torch.diag_embed(v)


def _restore_hybrid_batched_v12(
    batch: BatchedPreparedEpisodeV12,
    base: dict[str, torch.Tensor],
    *,
    r_end_tcp_cfg: torch.Tensor,   # (B, M_cfg, 6) f64
    cov_end_tcp_cfg: torch.Tensor, # (B, M_cfg, 6, 6) f64
) -> BatchedModelOutputV12:
    if batch.d_obs == 3:
        r_tcp = torch.zeros_like(r_end_tcp_cfg)
        r_tcp[:, :, :3] = r_end_tcp_cfg[:, :, :3]
    else:
        r_tcp = r_end_tcp_cfg

    r_end_left = tcp_bal_to_left_phys_torch(r_tcp, batch.p_nom_qry_u_m)
    cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(cov_end_tcp_cfg, batch.p_nom_qry_u_m)
    q_idx_cov = batch.query_indices.view(batch.B, batch.m_cond_max, 1, 1).expand(batch.B, batch.m_cond_max, 6, 6)
    cov_krig_cond = torch.gather(cov_krig_left, 1, q_idx_cov)
    Phi_GE_qry = torch.cat((batch.Phi_G_red_qry, batch.Phi_E_bal_qry), dim=-1)
    cov_epi_end = torch.einsum("bmij,bjk,bmlk->bmil", Phi_GE_qry, base["Sigma_GE"], Phi_GE_qry)
    return restore_from_quotient_batched_v12(
        batch,
        gamma_g_end=base["gamma_G"],
        theta_e_end=base["theta_E"],
        r_end_cfg_left=r_end_left,
        cov_end_cond_left=cov_krig_cond + cov_epi_end,
    )


# ==============================================================================
# S5: Phys-TNP-D (Nguyen & Grover, ICML 2022)
# ==============================================================================
class _TNPDBlockV12(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1_c = nn.LayerNorm(d_model)
        self.norm1_t = nn.LayerNorm(d_model)
        self.ffn_c = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.ffn_t = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.norm2_c = nn.LayerNorm(d_model)
        self.norm2_t = nn.LayerNorm(d_model)

    def forward(self, h_ctx: torch.Tensor, h_tgt: torch.Tensor, key_pad_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nc = self.norm1_c(h_ctx)
        nt = self.norm1_t(h_tgt)
        c_att, _ = self.self_attn(nc, nc, nc, key_padding_mask=key_pad_mask, need_weights=False)
        t_att, _ = self.self_attn(nt, nc, nc, key_padding_mask=key_pad_mask, need_weights=False)
        h_ctx = h_ctx + c_att
        h_tgt = h_tgt + t_att
        h_ctx = h_ctx + self.ffn_c(self.norm2_c(h_ctx))
        h_tgt = h_tgt + self.ffn_t(self.norm2_t(h_tgt))
        return h_ctx, h_tgt


class PhysTNPDModelV12(V12ModelBase):
    """S5：物理基底 + 官方 6 层 Transformer Neural Processes（Nguyen & Grover, ICML 2022，原生批维 GPU）。"""

    route_name: str = "phys_tnp_d"

    def __init__(self, d_model: int = 128, n_layers: int = 6, n_heads: int = 4, d_ff: int = 256) -> None:
        super().__init__()
        self.log_lam_g2 = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float32))
        self.log_lam_e = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float32))
        # 输入：[x(30), y_or_0(6), is_ctx(1), log1p_cnt(1), bv(4)] = 42
        self.shared_embed = nn.Sequential(nn.Linear(42, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList([_TNPDBlockV12(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 12))

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.shared_embed, self.blocks, self.out_head)

    def forward_batch(self, batch: BatchedPreparedEpisodeV12) -> BatchedModelOutputV12:
        nn_dtype = self.shared_embed[0].weight.dtype
        lam_g2 = torch.exp(self.log_lam_g2.to(dtype=torch.float64).clamp(math.log(1e-4), math.log(0.01)))
        lam_e = torch.exp(self.log_lam_e.to(dtype=torch.float64).clamp(math.log(1e-4), math.log(1.0)))
        base = _solve_phys_ge_base_batched_v12(batch, lam_g2, lam_e)

        B, U, M = batch.B, batch.u_max, batch.m_cfg_max
        dev = batch.y_tcp.device
        bv_u = batch.budget_visibility_vec.to(dtype=nn_dtype).unsqueeze(1).expand(B, U, 4)
        bv_m = batch.budget_visibility_vec.to(dtype=nn_dtype).unsqueeze(1).expand(B, M, 4)
        ones_u = torch.ones((B, U, 1), dtype=nn_dtype, device=dev)
        zeros_m_y = torch.zeros((B, M, 6), dtype=nn_dtype, device=dev)
        zeros_m_2 = torch.zeros((B, M, 2), dtype=nn_dtype, device=dev)

        ctx_in = torch.cat(
            (
                batch.cfg_feat_sup_u.to(dtype=nn_dtype),
                base["r_u6"].to(dtype=nn_dtype),
                ones_u,
                torch.log1p(base["cnt_u"].to(dtype=nn_dtype)),
                bv_u,
            ),
            dim=-1,
        )
        tgt_in = torch.cat((batch.cfg_feat_qry_u.to(dtype=nn_dtype), zeros_m_y, zeros_m_2, bv_m), dim=-1)

        h_c = self.shared_embed(ctx_in)
        h_t = self.shared_embed(tgt_in)
        kpm = ~batch.u_valid_mask  # True 表示填充忽略
        for blk in self.blocks:
            h_c, h_t = blk(h_c, h_t, kpm)
        out = self.out_head(self.final_norm(h_t))
        mu = out[:, :, :6].to(dtype=torch.float64)
        cov6 = _diag_logvar_to_cov6_batched(out[:, :, 6:])
        return _restore_hybrid_batched_v12(batch, base, r_end_tcp_cfg=mu, cov_end_tcp_cfg=cov6)


# ==============================================================================
# S6: ANP-MultiHead (Kim et al., ICLR 2019 — 纯数据驱动)
# ==============================================================================
class ANPMultiHeadModelV12(V12ModelBase):
    """S6：纯数据驱动多头注意力神经过程（Kim et al., ICLR 2019，不调用解析物理求解器，原生批维 GPU）。"""

    route_name: str = "anp_multihead"

    def __init__(self, d_model: int = 128, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        # 上下文特征：cfg_feat(30) + tau_drv(6) + y_tcp6(6) + obs_mask(6) + bv(4) = 52
        self.det_enc = nn.Sequential(nn.Linear(52, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.lat_enc = nn.Sequential(nn.Linear(52, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.lat_to_mu = nn.Linear(d_model, d_model)
        self.lat_to_logstd = nn.Linear(d_model, d_model)

        self.ctx_sa1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ctx_sa2 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_sa1 = nn.LayerNorm(d_model)
        self.norm_sa2 = nn.LayerNorm(d_model)

        self.k_proj = nn.Sequential(nn.Linear(36, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_proj = nn.Sequential(nn.Linear(36, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ca = nn.LayerNorm(d_model)

        self.k_proj_cfg = nn.Sequential(nn.Linear(30, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_proj_cfg = nn.Sequential(nn.Linear(30, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cross_attn_cfg = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ca_cfg = nn.LayerNorm(d_model)

        def _dec(in_d: int, out_d: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(in_d, d_model), nn.GELU(), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, out_d))

        self.dec_g = _dec(30 + d_model * 2, 6)
        self.dec_r = _dec(30 + d_model * 2, 6)
        self.dec_e = _dec(36 + d_model * 2, 6)
        self.dec_logvar = _dec(36 + d_model * 2, 6)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self,)

    def forward_batch(self, batch: BatchedPreparedEpisodeV12) -> BatchedModelOutputV12:
        nn_dtype = self.det_enc[0].weight.dtype
        B, b_max, m_cfg, m_cond = batch.B, batch.b_max, batch.m_cfg_max, batch.m_cond_max
        dev = batch.y_tcp.device

        cfg_sup = torch.gather(
            batch.cfg_feat_sup_u.to(dtype=nn_dtype), 1, batch.sup_unique_inv.unsqueeze(-1).expand(B, b_max, 30)
        )
        cfg_qry_u = batch.cfg_feat_qry_u.to(dtype=nn_dtype)
        cfg_qry_c = torch.gather(cfg_qry_u, 1, batch.query_indices.unsqueeze(-1).expand(B, m_cond, 30))

        tau_sup = batch.tau_tilde_sup_drv.to(dtype=nn_dtype)
        tau_qry = batch.tau_tilde_qry_drv.to(dtype=nn_dtype)
        x_sup_36 = torch.cat((cfg_sup, tau_sup), dim=-1)
        x_qry_36 = torch.cat((cfg_qry_c, tau_qry), dim=-1)

        if batch.d_obs == 6:
            y_tcp6 = batch.y_tcp.to(dtype=nn_dtype)
        else:
            y_tcp6 = torch.zeros((B, b_max, 6), dtype=nn_dtype, device=dev)
            y_tcp6[:, :, :3] = batch.y_tcp.to(dtype=nn_dtype)

        bv_b = batch.budget_visibility_vec.to(dtype=nn_dtype).unsqueeze(1).expand(B, b_max, 4)
        ctx_in = torch.cat((x_sup_36, y_tcp6, batch.obs_dim_mask.to(dtype=nn_dtype), bv_b), dim=-1)  # (B, b_max, 52)
        sup_mask_b = batch.sup_valid_mask > 0.5
        kpm = ~sup_mask_b
        sup_mask_f = sup_mask_b.to(dtype=nn_dtype)

        h_d = self.det_enc(ctx_in)
        sa1, _ = self.ctx_sa1(h_d, h_d, h_d, key_padding_mask=kpm, need_weights=False)
        h_d = self.norm_sa1(h_d + sa1)
        sa2, _ = self.ctx_sa2(h_d, h_d, h_d, key_padding_mask=kpm, need_weights=False)
        h_d = self.norm_sa2(h_d + sa2)

        h_l_tok = self.lat_enc(ctx_in) * sup_mask_f.unsqueeze(-1)
        h_l = h_l_tok.sum(dim=1) / sup_mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        z_mu = self.lat_to_mu(h_l)
        if self.training:
            z_std = 0.1 + 0.9 * torch.sigmoid(self.lat_to_logstd(h_l))
            z = z_mu + z_std * torch.randn_like(z_mu)
        else:
            z = z_mu

        r_cond_att, _ = self.cross_attn(self.q_proj(x_qry_36), self.k_proj(x_sup_36), h_d, key_padding_mask=kpm, need_weights=False)
        r_cond_att = self.norm_ca(r_cond_att)

        r_cfg_att, _ = self.cross_attn_cfg(self.q_proj_cfg(cfg_qry_u), self.k_proj_cfg(cfg_sup), h_d, key_padding_mask=kpm, need_weights=False)
        r_cfg_att = self.norm_ca_cfg(r_cfg_att)

        in_cfg = torch.cat((cfg_qry_u, r_cfg_att, z.unsqueeze(1).expand(B, m_cfg, -1)), dim=-1)
        in_cond = torch.cat((x_qry_36, r_cond_att, z.unsqueeze(1).expand(B, m_cond, -1)), dim=-1)

        g_delta_tcp_u = self.dec_g(in_cfg).to(dtype=torch.float64)
        r_tcp_u = self.dec_r(in_cfg).to(dtype=torch.float64)
        e_tcp_c = self.dec_e(in_cond).to(dtype=torch.float64)
        cov_tcp_c = _diag_logvar_to_cov6_batched(self.dec_logvar(in_cond))

        if batch.d_obs == 3:
            r_tcp_u = torch.cat((r_tcp_u[:, :, :3], torch.zeros((B, m_cfg, 3), dtype=torch.float64, device=dev)), dim=-1)

        s = batch.scale_work
        s2 = s * s
        g_base = torch.einsum("bmij,bj->bmi", batch.Phi_G_qry, batch.theta_G_init)
        g_delta_left_u = tcp_bal_to_left_phys_torch(g_delta_tcp_u, batch.p_nom_qry_u_m)
        q_idx6 = batch.query_indices.unsqueeze(-1).expand(B, m_cond, 6)
        g_hat = g_base + s[:, None, None] * torch.gather(g_delta_left_u, 1, q_idx6)
        e_hat = s[:, None, None] * tcp_bal_to_left_phys_torch(e_tcp_c, batch.p_nom_qry_m)
        r_mean = s[:, None, None] * tcp_bal_to_left_phys_torch(r_tcp_u, batch.p_nom_qry_u_m)
        cov_left = s2[:, None, None, None] * tcp_bal_cov_to_left_phys_cov_torch(cov_tcp_c, batch.p_nom_qry_m)
        pred_cov = ensure_spd_6x6_batched(cov_left, scale2_floor=1e-8 * s2)
        r_cond = torch.gather(r_mean, 1, q_idx6)
        y_hat = g_hat + e_hat + r_cond
        return BatchedModelOutputV12(y_hat=y_hat, g_hat=g_hat, e_hat=e_hat, r_mean=r_mean, r_hat_cond=r_cond, pred_cov=pred_cov)


# ==============================================================================
# S7: Phys-DKT (Patacchiola et al., NeurIPS 2020 Spotlight)
# ==============================================================================
class PhysDKTModelV12(V12ModelBase):
    """S7：物理基底 + 官方 Deep Kernel Transfer 精确高斯过程（Patacchiola et al., NeurIPS 2020，原生批维 GPU）。"""

    route_name: str = "phys_dkt"

    def __init__(self, hidden: int = 128, emb_dim: int = 32) -> None:
        super().__init__()
        self.log_lam_g2 = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float32))
        self.log_lam_e = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float32))
        self.feat_net = nn.Sequential(
            nn.Linear(30, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, emb_dim),
        )
        self.log_ell = nn.Parameter(torch.zeros((emb_dim,), dtype=torch.float32))
        self.log_sig2 = nn.Parameter(torch.zeros((6,), dtype=torch.float32))
        self.log_noise = nn.Parameter(torch.full((6,), math.log(0.1), dtype=torch.float32))

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.feat_net,)

    def forward_batch(self, batch: BatchedPreparedEpisodeV12) -> BatchedModelOutputV12:
        nn_dtype = self.feat_net[0].weight.dtype
        lam_g2 = torch.exp(self.log_lam_g2.to(dtype=torch.float64).clamp(math.log(1e-4), math.log(0.01)))
        lam_e = torch.exp(self.log_lam_e.to(dtype=torch.float64).clamp(math.log(1e-4), math.log(1.0)))
        base = _solve_phys_ge_base_batched_v12(batch, lam_g2, lam_e)

        B, U, M = batch.B, batch.u_max, batch.m_cfg_max
        dev = batch.y_tcp.device
        z_s = self.feat_net(batch.cfg_feat_sup_u.to(dtype=nn_dtype)).to(dtype=torch.float64)
        z_q = self.feat_net(batch.cfg_feat_qry_u.to(dtype=nn_dtype)).to(dtype=torch.float64)
        inv_l = torch.exp(-self.log_ell.to(dtype=torch.float64).clamp(-2.5, 3.0))

        zs_sc = z_s * inv_l.view(1, 1, -1)
        zq_sc = z_q * inv_l.view(1, 1, -1)
        d_ss = torch.cdist(zs_sc, zs_sc, p=2.0).clamp_min(0.0)
        d_qs = torch.cdist(zq_sc, zs_sc, p=2.0).clamp_min(0.0)
        s_ss = math.sqrt(3.0) * d_ss
        s_qs = math.sqrt(3.0) * d_qs
        K_ss = (1.0 + s_ss) * torch.exp(-s_ss)
        K_qs = (1.0 + s_qs) * torch.exp(-s_qs)

        u_m = batch.u_valid_mask.to(dtype=torch.float64)
        K_ss = K_ss * (u_m[:, :, None] * u_m[:, None, :])
        K_qs = K_qs * u_m[:, None, :]

        sig2 = torch.exp(self.log_sig2.to(dtype=torch.float64).clamp(-5.0, 4.0))       # (6,)
        noise = torch.exp(self.log_noise.to(dtype=torch.float64).clamp(-6.0, 3.0))     # (6,)
        inv_cnt = (1.0 / base["cnt_u"].squeeze(-1)).clamp_min(1e-6) * u_m              # (B, U)

        eye_u = torch.eye(U, dtype=torch.float64, device=dev).view(1, 1, U, U)
        pad_diag = (1.0 - u_m).unsqueeze(1)  # (B, 1, U)
        diag_term = noise.view(1, 6, 1) * inv_cnt.unsqueeze(1) + pad_diag + 1e-5
        C_batch = sig2.view(1, 6, 1, 1) * K_ss.unsqueeze(1) + torch.diag_embed(diag_term)  # (B, 6, U, U)
        L_batch = safe_cholesky_batched(C_batch)

        rhs = base["r_u6"].transpose(1, 2).unsqueeze(-1)  # (B, 6, U, 1)
        alpha = torch.cholesky_solve(rhs, L_batch).squeeze(-1)  # (B, 6, U)
        mu_q = (sig2.view(1, 6, 1) * torch.einsum("bcu,bmu->bcm", alpha, K_qs)).transpose(1, 2)  # (B, M, 6)

        rhs_k = sig2.view(1, 6, 1, 1) * K_qs.transpose(1, 2).unsqueeze(1)  # (B, 6, U, M)
        v_k = torch.linalg.solve_triangular(L_batch, rhs_k, upper=False)
        var_q = torch.clamp(sig2.view(1, 6, 1) - torch.sum(v_k ** 2, dim=2), min=1e-5) + noise.view(1, 6, 1)
        cov_q = torch.diag_embed(var_q.transpose(1, 2))  # (B, M, 6, 6)
        return _restore_hybrid_batched_v12(batch, base, r_end_tcp_cfg=mu_q, cov_end_tcp_cfg=cov_q)


# ==============================================================================
# S8: Phys-DeepONet (Lu et al., Nature Machine Intelligence 2021)
# ==============================================================================
class PhysDeepONetModelV12(V12ModelBase):
    """S8：物理基底 + 官方 Branch-Trunk 深度算子网络（Lu et al., Nature MI 2021，原生批维 GPU）。"""

    route_name: str = "phys_deeponet"

    def __init__(self, hidden: int = 128, p_dim: int = 128, n_sensors: int = 64) -> None:
        super().__init__()
        self.p_dim = p_dim
        self.n_sensors = n_sensors
        self.log_lam_g2 = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float32))
        self.log_lam_e = nn.Parameter(torch.tensor(math.log(5e-3), dtype=torch.float32))

        self.sensor_key = nn.Sequential(nn.Linear(30, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.sensor_probes = nn.Parameter(torch.randn(n_sensors, hidden) * (1.0 / math.sqrt(hidden)))
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.25), dtype=torch.float32))

        branch_in = n_sensors * 7 + 4
        self.branch_mlp = nn.Sequential(
            nn.Linear(branch_in, hidden * 2), nn.GELU(),
            nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Linear(hidden, 6 * p_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(30, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, p_dim),
        )
        self.bias_out = nn.Parameter(torch.zeros((6,), dtype=torch.float32))
        self.logvar_head = nn.Sequential(nn.Linear(p_dim + 6 + 4, hidden), nn.GELU(), nn.Linear(hidden, 6))

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.sensor_key, self.branch_mlp, self.trunk, self.logvar_head)

    def forward_batch(self, batch: BatchedPreparedEpisodeV12) -> BatchedModelOutputV12:
        nn_dtype = self.sensor_key[0].weight.dtype
        lam_g2 = torch.exp(self.log_lam_g2.to(dtype=torch.float64).clamp(math.log(1e-4), math.log(0.01)))
        lam_e = torch.exp(self.log_lam_e.to(dtype=torch.float64).clamp(math.log(1e-4), math.log(1.0)))
        base = _solve_phys_ge_base_batched_v12(batch, lam_g2, lam_e)

        B, M = batch.B, batch.m_cfg_max
        k_s = F.normalize(self.sensor_key(batch.cfg_feat_sup_u.to(dtype=nn_dtype)), dim=-1)  # (B, U, H)
        q_p = F.normalize(self.sensor_probes.to(dtype=nn_dtype), dim=-1)                     # (S, H)
        temp = torch.exp(self.log_temp.to(dtype=nn_dtype).clamp(math.log(0.05), math.log(2.0)))
        logits = torch.einsum("sh,buh->bsu", q_p, k_s) / temp
        logits = logits.masked_fill(~batch.u_valid_mask.unsqueeze(1), -1e9)
        w_sen = torch.softmax(logits, dim=-1)  # (B, S, U)

        y_sup = base["r_u6"].to(dtype=nn_dtype)
        u_grid = torch.bmm(w_sen, y_sup)  # (B, S, 6)
        c_grid = torch.bmm(w_sen, torch.log1p(base["cnt_u"].to(dtype=nn_dtype)))  # (B, S, 1)
        bv = batch.budget_visibility_vec.to(dtype=nn_dtype)  # (B, 4)
        branch_vec = torch.cat((u_grid.reshape(B, -1), c_grid.reshape(B, -1), bv), dim=-1)
        b_coef = self.branch_mlp(branch_vec).view(B, 6, self.p_dim)

        t_qry = self.trunk(batch.cfg_feat_qry_u.to(dtype=nn_dtype))  # (B, M, P)
        mu = torch.einsum("bmp,bcp->bmc", t_qry, b_coef) / math.sqrt(float(self.p_dim)) + self.bias_out.to(dtype=nn_dtype).view(1, 1, 6)

        u_m_f = batch.u_valid_mask.to(dtype=nn_dtype).unsqueeze(-1)
        y_std = torch.sqrt(((y_sup ** 2) * u_m_f).sum(dim=1) / u_m_f.sum(dim=1).clamp_min(1.0) + 1e-4)  # (B, 6)
        lv = self.logvar_head(torch.cat((t_qry, y_std.unsqueeze(1).expand(B, M, 6), bv.unsqueeze(1).expand(B, M, 4)), dim=-1))
        cov6 = _diag_logvar_to_cov6_batched(lv)
        return _restore_hybrid_batched_v12(batch, base, r_end_tcp_cfg=mu.to(dtype=torch.float64), cov_end_tcp_cfg=cov6)


# 注册 S5–S8 至 V12 全局路线表，支持 trainer_v12 / load_v12_checkpoint 统一调度！
register_v12_route("phys_tnp_d", PhysTNPDModelV12)
register_v12_route("anp_multihead", ANPMultiHeadModelV12)
register_v12_route("phys_dkt", PhysDKTModelV12)
register_v12_route("phys_deeponet", PhysDeepONetModelV12)

__all__ = [
    "ANPMultiHeadModelV12",
    "PhysDKTModelV12",
    "PhysDeepONetModelV12",
    "PhysTNPDModelV12",
]
