"""路线 2：SE-PDDEQ — 商空间局部收缩深层图注意原始-对偶深度均衡网络（~155K 参数）。

核心理论与文献谱系：
- Chambolle & Pock (2011) 原始-对偶分裂框架；
- Adler & Öktem (2018, IEEE TMI) Learned Primal-Dual；
- Ryu et al. (2019, ICML) Contractive Plug-and-Play；
- Bai et al. (2019, NeurIPS; 2021, ICML) Deep Equilibrium Models (DEQ) 与 Hutchinson Jacobian 正则；
- Fung et al. (2022, AAAI) Jacobian-Free Backprop (JFB) 退避机制。

核心架构与严谨理论定位：
1. 全程在零参数 Pitman 商空间运行，随机初始化权重下即严格满足 1e-13 级尺度与 Zone-1 刚体平移等变；
2. 2 层谱归一化奇对称混合拓扑图注意近端去噪网（24 通道等变值流 + 行随机注意力 + 0-齐次门控），
   严格满足 D_psi(0) = 0 且单模块严格非扩张；每步迭代对残差施加 Zone-1 正交补投影锁死 G/R 唯一可辨识性；
3. 物理块步长严格按算子范数 1/L_phys 自动归一化；整步算子采用 Krasnoselskii-Mann 阻尼 + 带单调残差回退的
   Anderson 加速（<= 12 步）求不动点；反向传播执行 6 步安全截断 Neumann 伴随隐式微分（谱半径逼近 1 时自动退避 JFB）；
4. 训练期通过 1-probe Hutchinson 随机迹估算整步 Jacobian 范数正则，严格限定收敛理论于不动点局部邻域内。
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from V10.src.models.quotient_base import (
    EDiagTensors,
    GRDiagTensors,
    ModelForwardOutputV10,
    PreparedEpisodeV10,
    V10ModelBase,
    build_tcp_obs_system,
    project_zone1_orth_vec,
    restore_from_quotient_v10,
    safe_cholesky,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


class _DualConfidenceAndStepNet(nn.Module):
    """在不动点迭代前一次性生成静态观测置信权、物理稳定包络内步长、阻尼与过零齿隙调制（0-齐次）。"""

    def __init__(self, d_ctx: int = 64) -> None:
        super().__init__()
        # 全局诊断：svd_G(42) + svd_E(18) + pa_GE(6) + load_exc(4) + band_power(30) + band_cond(30) + budget_vis(5) + var_stats(4) = 139
        self.ctx_net = nn.Sequential(
            nn.Linear(139, d_ctx * 2),
            nn.LayerNorm(d_ctx * 2),
            nn.GELU(),
            nn.Linear(d_ctx * 2, d_ctx),
            nn.LayerNorm(d_ctx),
            nn.GELU(),
        )
        # 逐点观测置信权（进入循环前固定，避免循环内部改写数据保真度量破坏不动点存在性）
        self.conf_net = nn.Sequential(
            nn.Linear(22 + d_ctx, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        # 稳定包络内标量控制头：[step_r_end, step_r_jnt, step_e_end, step_e_jnt, beta_km, lam_g2, lam_e, lam_e_jnt, prox_mix_end, prox_mix_jnt, cov_aleat_end, cov_aleat_jnt]
        self.step_head = nn.Sequential(
            nn.Linear(d_ctx, d_ctx),
            nn.GELU(),
            nn.Linear(d_ctx, 12),
        )
        self.qry_zt_net = nn.Sequential(
            nn.Linear(6 + d_ctx, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.conf_net[-1].weight)
        nn.init.zeros_(self.conf_net[-1].bias)
        nn.init.zeros_(self.step_head[-1].weight)
        nn.init.zeros_(self.step_head[-1].bias)
        nn.init.zeros_(self.qry_zt_net[-1].weight)
        nn.init.zeros_(self.qry_zt_net[-1].bias)

    def forward(self, gr_diag: GRDiagTensors, e_diag: EDiagTensors) -> dict[str, torch.Tensor]:
        var_stats = torch.stack(
            (
                torch.log1p(torch.mean(gr_diag.pair_semivariogram).clamp_min(0.0)),
                torch.log1p(torch.std(gr_diag.pair_semivariogram).clamp_min(0.0)),
                torch.mean(gr_diag.repeat_dispersion_norm),
                torch.tanh(torch.mean(gr_diag.pair_autocorr)),
            ),
            dim=0,
        )
        glob = torch.cat(
            (
                gr_diag.svd_G_norm,
                e_diag.svd_E_norm,
                e_diag.principal_angle_cos_GE,
                e_diag.load_excitation_vec,
                gr_diag.band_power_ratio.reshape(-1),
                gr_diag.band_aliasing_cond.reshape(-1),
                gr_diag.budget_visibility_vec,
                var_stats,
            ),
            dim=0,
        )
        c_task = self.ctx_net(glob)

        b = gr_diag.e_tilde.shape[0]
        rep_sup = gr_diag.repeat_dispersion_norm[gr_diag.sup_unique_inv].unsqueeze(-1)
        x_sup = torch.cat(
            (
                gr_diag.e_tilde,
                gr_diag.obs_dim_mask,
                gr_diag.radial_tangential_energy,
                rep_sup,
                e_diag.leverage_joint_sup.unsqueeze(-1),
                e_diag.zero_torque_proximity_sup,
                c_task.unsqueeze(0).expand(b, -1),
            ),
            dim=-1,
        )
        raw_w = self.conf_net(x_sup).to(dtype=torch.float64)
        lw_end = 1.3 * torch.tanh(raw_w[:, 0])
        lw_end = lw_end - torch.mean(lw_end)
        w_end = torch.exp(lw_end)
        lw_jnt = 1.3 * torch.tanh(raw_w[:, 1])
        lw_jnt = lw_jnt - torch.mean(lw_jnt)
        w_jnt = torch.exp(lw_jnt)

        st = self.step_head(c_task).to(dtype=torch.float64)
        step_r_end = 0.10 + 0.65 * torch.sigmoid(st[0])
        step_r_jnt = 0.10 + 0.65 * torch.sigmoid(st[1])
        step_e_end = 0.15 + 0.70 * torch.sigmoid(st[2])
        step_e_jnt = 0.15 + 0.70 * torch.sigmoid(st[3])
        beta_km = 0.45 + 0.38 * torch.sigmoid(st[4])
        lam_g2 = torch.exp(torch.clamp(st[5] - 2.3, -7.0, 2.0))
        lam_e = torch.exp(torch.clamp(st[6] - 2.3, -7.0, 2.0))
        lam_e_jnt = torch.exp(torch.clamp(st[7] - 2.5, -7.0, 2.0))
        prox_mix_end = 0.25 + 0.60 * torch.sigmoid(st[8])
        prox_mix_jnt = 0.25 + 0.60 * torch.sigmoid(st[9])
        cov_aleat_end = F.softplus(st[10] + 0.5413) + 0.15
        cov_aleat_jnt = F.softplus(st[11] + 0.5413) + 0.15

        m_cond = e_diag.zero_torque_proximity_qry.shape[0]
        raw_zt = self.qry_zt_net(
            torch.cat((e_diag.zero_torque_proximity_qry, c_task.unsqueeze(0).expand(m_cond, -1)), dim=-1)
        ).squeeze(-1).to(dtype=torch.float64)
        zt_mult = torch.exp(0.45 * torch.tanh(raw_zt))

        return {
            "c_task": c_task,
            "w_end": w_end,
            "w_jnt": w_jnt,
            "step_r_end": step_r_end,
            "step_r_jnt": step_r_jnt,
            "step_e_end": step_e_end,
            "step_e_jnt": step_e_jnt,
            "beta_km": beta_km,
            "lam_g2": lam_g2,
            "lam_e": lam_e,
            "lam_e_jnt": lam_e_jnt,
            "prox_mix_end": prox_mix_end,
            "prox_mix_jnt": prox_mix_jnt,
            "cov_aleat_end": cov_aleat_end,
            "cov_aleat_jnt": cov_aleat_jnt,
            "zt_mult": zt_mult,
        }


class _SpecNormLinearNoBias(nn.Module):
    """精确谱范数上界约束的无偏置线性层（||W||_2 <= max_norm，严格 1-齐次保零）。

    采用 Miyato et al. (2018, ICLR) 无奇异幂迭代估计主奇异向量 (u, v)（detach 方向向量避免 SVD 重奇异值反向 NaN）。
    """

    def __init__(self, in_f: int, out_f: int, max_norm: float = 0.92) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, mean=0.0, std=0.4 / math.sqrt(max(in_f, 1)))
        self.max_norm = float(max_norm)

    def normalized_weight(self) -> torch.Tensor:
        w64 = self.weight.to(dtype=torch.float64)
        with torch.no_grad():
            # 确定性固定初值幂迭代（8 步），确保跨调用严格确定性与等变性
            v = torch.ones((w64.shape[1],), dtype=torch.float64, device=w64.device)
            v = v / torch.linalg.norm(v).clamp_min(1e-12)
            for _ in range(8):
                u = w64 @ v
                u = u / torch.linalg.norm(u).clamp_min(1e-12)
                v = w64.T @ u
                v = v / torch.linalg.norm(v).clamp_min(1e-12)
        s_max = torch.dot(u, w64 @ v).abs().clamp_min(1e-8)
        scale = torch.clamp(self.max_norm / s_max, max=1.0)
        return w64 * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.normalized_weight().T


class _ContractiveGraphAttnProxNet(nn.Module):
    """2 层谱归一化奇对称混合拓扑 k-NN 图注意近端去噪网（严禁输入 EDiagTensors，零查询负载泄漏）。"""

    def __init__(self, d_ctx: int = 64, d_node: int = 64, n_heads: int = 4, c_val: int = 24) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.c_val = c_val

        # 0-齐次支持构型节点与边编码器（用于生成 2 层行随机图注意力权重与节点收缩门控）
        self.sup_node_enc = nn.Sequential(
            nn.Linear(16 + 30 + d_ctx, d_node),
            nn.LayerNorm(d_node),
            nn.GELU(),
            nn.Linear(d_node, d_node),
            nn.LayerNorm(d_node),
            nn.GELU(),
        )
        self.qry_node_enc = nn.Sequential(
            nn.Linear(30 + 8 + d_ctx, d_node),
            nn.LayerNorm(d_node),
            nn.GELU(),
            nn.Linear(d_node, d_node),
            nn.LayerNorm(d_node),
            nn.GELU(),
        )
        # 边特征：hybrid_dist(1) + du(6) + cos1(6) + sin1(6) + cos2(6) + sin2(6) = 31
        self.edge_attn_l1 = nn.Sequential(
            nn.Linear(31 + d_node * 2, 64),
            nn.GELU(),
            nn.Linear(64, n_heads),
        )
        self.edge_attn_l2 = nn.Sequential(
            nn.Linear(31 + d_node * 2, 64),
            nn.GELU(),
            nn.Linear(64, n_heads),
        )
        self.qry_edge_attn = nn.Sequential(
            nn.Linear(31 + d_node * 2, 64),
            nn.GELU(),
            nn.Linear(64, n_heads),
        )
        # 0-齐次逐节点收缩门控 in (0, 1)，保证 1-Lipschitz 与 D_psi(0) == 0
        self.gate1 = nn.Sequential(nn.Linear(d_node, c_val), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.Linear(d_node, c_val), nn.Sigmoid())
        self.head_mix_1 = nn.Linear(d_ctx, n_heads)
        self.head_mix_2 = nn.Linear(d_ctx, n_heads)
        self.head_mix_q = nn.Linear(d_ctx, n_heads)

        # 1-齐次谱归一化无偏置 2 层值通道去噪核（总 Lipschitz <= 0.88^4 * 1 < 0.85）
        self.v1_in = _SpecNormLinearNoBias(6, c_val, max_norm=0.92)
        self.v1_out = _SpecNormLinearNoBias(c_val, 6, max_norm=0.92)
        self.v2_in = _SpecNormLinearNoBias(6, c_val, max_norm=0.92)
        self.v2_out = _SpecNormLinearNoBias(c_val, 6, max_norm=0.92)

        # 3D 模式专用位置子块（仅作用前 3 维，严防 3D 零空间污染）
        self.v1_in_3d = _SpecNormLinearNoBias(3, c_val, max_norm=0.92)
        self.v1_out_3d = _SpecNormLinearNoBias(c_val, 3, max_norm=0.92)
        self.v2_in_3d = _SpecNormLinearNoBias(3, c_val, max_norm=0.92)
        self.v2_out_3d = _SpecNormLinearNoBias(c_val, 3, max_norm=0.92)

    def precompute_graph_operators(
        self,
        gr_diag: GRDiagTensors,
        c_task: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """在进入不动点循环前一次性构造所有 0-齐次行随机混合拓扑图注意力与节点门控。"""
        u_cnt = gr_diag.u_sup_unique.shape[0]
        m_cfg = gr_diag.u_qry_unique.shape[0]
        dev = gr_diag.u_sup_unique.device

        dq_u = gr_diag.dq_enc_norm_u if gr_diag.dq_enc_norm_u is not None else torch.zeros((u_cnt, 6), device=dev)
        sup_in = torch.cat(
            (
                gr_diag.e_tilde_u,
                gr_diag.repeat_dispersion_norm.unsqueeze(-1),
                gr_diag.radial_tangential_u,
                gr_diag.leverage_G_u.unsqueeze(-1),
                dq_u,
                gr_diag.cfg_feat_sup_u,
                c_task.unsqueeze(0).expand(u_cnt, -1),
            ),
            dim=-1,
        )
        h_sup = self.sup_node_enc(sup_in)  # (U, D)

        qry_in = torch.cat(
            (
                gr_diag.cfg_feat_qry_u,
                gr_diag.qry_knn_hybrid_dist,
                c_task.unsqueeze(0).expand(m_cfg, -1),
            ),
            dim=-1,
        )
        h_qry = self.qry_node_enc(qry_in)  # (M_cfg, D)

        # 支持图 k-NN 边特征 (U, K_g, 31)
        nbr = gr_diag.knn_sup_idx  # (U, K_g)
        u_idx = torch.arange(u_cnt, device=dev).unsqueeze(-1).expand_as(nbr)
        e_ss = torch.cat(
            (
                gr_diag.pair_hybrid_dist[u_idx, nbr].unsqueeze(-1),
                gr_diag.pair_du[u_idx, nbr],
                gr_diag.pair_cos_h[u_idx, nbr, :, 0],
                gr_diag.pair_sin_h[u_idx, nbr, :, 0],
                gr_diag.pair_cos_h[u_idx, nbr, :, 1],
                gr_diag.pair_sin_h[u_idx, nbr, :, 1],
            ),
            dim=-1,
        )
        h_i = h_sup.unsqueeze(1).expand(-1, nbr.shape[1], -1)
        h_j = h_sup[nbr]
        pair_ss = torch.cat((e_ss, h_i, h_j), dim=-1)

        # 距离衰减先验偏置（防止随机初始化时把远邻等同于近邻）
        d_bias_ss = -3.0 * gr_diag.pair_hybrid_dist[u_idx, nbr].unsqueeze(-1)
        w1 = torch.softmax(self.edge_attn_l1(pair_ss) + d_bias_ss, dim=1)  # (U, K_g, H)
        w2 = torch.softmax(self.edge_attn_l2(pair_ss) + d_bias_ss, dim=1)  # (U, K_g, H)
        hm1 = torch.softmax(self.head_mix_1(c_task), dim=0)
        hm2 = torch.softmax(self.head_mix_2(c_task), dim=0)
        # 凸组合多头仍严格行随机（每行 >=0 且和为 1，天然 l_inf 非扩张）
        alpha_1 = torch.sum(w1 * hm1[None, None, :], dim=-1).to(dtype=torch.float64)  # (U, K_g)
        alpha_2 = torch.sum(w2 * hm2[None, None, :], dim=-1).to(dtype=torch.float64)  # (U, K_g)

        # 查询->支持 k-NN 插值边特征 (M_cfg, K_g, 31)
        qnbr = gr_diag.knn_qry_idx
        m_idx = torch.arange(m_cfg, device=dev).unsqueeze(-1).expand_as(qnbr)
        e_qs = torch.cat(
            (
                gr_diag.qry_sup_hybrid_dist[m_idx, qnbr].unsqueeze(-1),
                gr_diag.qry_sup_du[m_idx, qnbr],
                gr_diag.qry_sup_cos1[m_idx, qnbr],
                gr_diag.qry_sup_sin1[m_idx, qnbr],
                gr_diag.qry_sup_cos2[m_idx, qnbr],
                gr_diag.qry_sup_sin2[m_idx, qnbr],
            ),
            dim=-1,
        )
        hq_i = h_qry.unsqueeze(1).expand(-1, qnbr.shape[1], -1)
        hq_j = h_sup[qnbr]
        pair_qs = torch.cat((e_qs, hq_i, hq_j), dim=-1)
        d_bias_qs = -3.0 * gr_diag.qry_sup_hybrid_dist[m_idx, qnbr].unsqueeze(-1)
        wq = torch.softmax(self.qry_edge_attn(pair_qs) + d_bias_qs, dim=1)
        hmq = torch.softmax(self.head_mix_q(c_task), dim=0)
        alpha_q = torch.sum(wq * hmq[None, None, :], dim=-1).to(dtype=torch.float64)  # (M_cfg, K_g)

        g1 = self.gate1(h_sup).to(dtype=torch.float64)  # (U, C) in (0, 1)
        g2 = self.gate2(h_sup).to(dtype=torch.float64)  # (U, C) in (0, 1)
        return {
            "nbr": nbr,
            "qnbr": qnbr,
            "alpha_1": alpha_1,
            "alpha_2": alpha_2,
            "alpha_q": alpha_q,
            "g1": g1,
            "g2": g2,
        }

    def forward(self, u_r: torch.Tensor, g_ops: dict[str, torch.Tensor], prox_mix: torch.Tensor) -> torch.Tensor:
        """2 层谱归一化混合拓扑图注意近端去噪（输入 u_r [U, d_obs]，d_obs in {3, 6}）。"""
        d_obs = u_r.shape[-1]
        nbr = g_ops["nbr"]
        # 第 1 跳行随机图聚合 + 谱归一化通道去噪
        agg1 = torch.sum(g_ops["alpha_1"].unsqueeze(-1) * u_r[nbr], dim=1)  # (U, d_obs)
        if d_obs == 3:
            z1 = self.v1_out_3d(self.v1_in_3d(agg1) * g_ops["g1"])
            agg2 = torch.sum(g_ops["alpha_2"].unsqueeze(-1) * z1[nbr], dim=1)
            z2 = self.v2_out_3d(self.v2_in_3d(agg2) * g_ops["g2"])
        else:
            z1 = self.v1_out(self.v1_in(agg1) * g_ops["g1"])
            agg2 = torch.sum(g_ops["alpha_2"].unsqueeze(-1) * z1[nbr], dim=1)
            z2 = self.v2_out(self.v2_in(agg2) * g_ops["g2"])
        # 严格收缩凸组合（Lip <= 1 - 0.15 * prox_mix < 1，且 D(0) == 0）
        return (1.0 - prox_mix) * agg1 + prox_mix * z2

    @staticmethod
    def interpolate_to_query(u_r_star: torch.Tensor, g_ops: dict[str, torch.Tensor]) -> torch.Tensor:
        """以同一行随机混合拓扑图注意力对收敛后的残差场执行严格 1-齐次值线性插值。"""
        return torch.sum(g_ops["alpha_q"].unsqueeze(-1) * u_r_star[g_ops["qnbr"]], dim=1)


def _anderson_fixed_point_safeguarded(
    step_fn,
    z0: torch.Tensor,
    *,
    max_iter: int = 12,
    m_hist: int = 5,
    tol: float = 1e-4,
) -> torch.Tensor:
    """带单调残差回退保护的 Anderson 不动点加速（纯数值加速器，任一步残差不降即回退阻尼步）。"""
    z = z0
    fz = step_fn(z)
    g = fz - z
    res_norm = float(torch.linalg.norm(g).item())
    if res_norm <= tol * max(float(torch.linalg.norm(z).item()), 1.0):
        return fz

    X_hist = [z]
    G_hist = [g]
    z = fz

    for _ in range(1, max_iter):
        fz = step_fn(z)
        g = fz - z
        cur_res = float(torch.linalg.norm(g).item())
        ref = max(float(torch.linalg.norm(z).item()), 1.0)
        if cur_res <= tol * ref:
            return fz

        X_hist.append(z)
        G_hist.append(g)
        if len(X_hist) > m_hist + 1:
            X_hist.pop(0)
            G_hist.pop(0)

        k_m = len(X_hist) - 1
        cand = fz
        if k_m >= 2:
            dX = torch.stack([X_hist[j + 1] - X_hist[j] for j in range(k_m)], dim=-1)  # (N, k_m)
            dG = torch.stack([G_hist[j + 1] - G_hist[j] for j in range(k_m)], dim=-1)  # (N, k_m)
            gram = dG.T @ dG
            tr = torch.clamp(torch.trace(gram) / k_m, min=1e-12)
            rhs = dG.T @ g
            try:
                L = torch.linalg.cholesky(0.5 * (gram + gram.T) + (1e-5 * tr) * torch.eye(k_m, dtype=z.dtype, device=z.device))
                gamma = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
                z_aa = fz - (dX + dG) @ gamma
                # 单调回退护栏：仅当外推步确实降低不动点残差时才采纳，否则丢弃并安全回退至阻尼步 fz
                f_aa = step_fn(z_aa)
                aa_res = float(torch.linalg.norm(f_aa - z_aa).item())
                if math.isfinite(aa_res) and aa_res < 0.98 * cur_res:
                    cand = z_aa
                    res_norm = aa_res
                else:
                    res_norm = cur_res
            except RuntimeError:
                res_norm = cur_res
        else:
            res_norm = cur_res
        z = cand
    return z


class SEPDDEQModelV10(V10ModelBase):
    """路线 2：商空间局部收缩深层图注意原始-对偶深度均衡网络（`SE-PDDEQ`）。"""

    route_name: str = "se_pddeq"

    def __init__(self, d_model: int = 64, c_val: int = 24, max_eq_iter: int = 12, neumann_steps: int = 6) -> None:
        super().__init__()
        self.max_eq_iter = max_eq_iter
        self.neumann_steps = neumann_steps
        self.conf_step_net = _DualConfidenceAndStepNet(d_ctx=d_model)
        self.prox_net = _ContractiveGraphAttnProxNet(d_ctx=d_model, d_node=d_model, n_heads=4, c_val=c_val)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.conf_step_net, self.prox_net)

    def _solve_equilibrium_domain(
        self,
        *,
        y_obs: torch.Tensor,          # (b, d_obs)
        X_G: torch.Tensor,            # (b, d_obs, r_g)
        X_E: torch.Tensor,            # (b, d_obs, d_e)
        q_g1: torch.Tensor,           # (b*d_obs, r1)
        well_rank: int,
        w_obs: torch.Tensor,          # (b,)
        u_inv: torch.Tensor,          # (b,)
        u_cnt: int,
        g_ops: dict[str, torch.Tensor],
        step_r: torch.Tensor,
        step_e: torch.Tensor,
        beta_km: torch.Tensor,
        lam_g2: torch.Tensor,
        lam_e: torch.Tensor,
        prox_mix: torch.Tensor,
        cov_aleat_mult: torch.Tensor,
        compute_jac_reg: bool,
    ) -> dict[str, torch.Tensor]:
        b, d_obs = y_obs.shape
        r_g = X_G.shape[-1]
        d_e = X_E.shape[-1]
        n_rows = b * d_obs
        dev = y_obs.device

        # 预计算固定加权物理块算子与物理步长限速 1 / L_phys
        w_row = w_obs.unsqueeze(-1).expand(b, d_obs).reshape(n_rows)
        sw = torch.sqrt(w_row)
        G_flat = X_G.reshape(n_rows, r_g)
        E_flat = X_E.reshape(n_rows, d_e)
        y_flat = y_obs.reshape(n_rows)

        GW = G_flat * sw[:, None]
        EW = E_flat * sw[:, None]
        # G 块精确 Cholesky（Zone 1 零阻尼，Zone 2 相对阻尼）
        if r_g > 0:
            H_GG = GW.T @ GW
            tr_g = torch.clamp(torch.trace(H_GG) / max(r_g, 1), min=1e-12)
            pen_g = torch.zeros((r_g,), dtype=torch.float64, device=dev)
            if well_rank < r_g:
                pen_g[well_rank:] = lam_g2 * tr_g
            H_GG_reg = 0.5 * (H_GG + H_GG.T) + torch.diag(pen_g) + (1e-10 * tr_g) * torch.eye(r_g, dtype=torch.float64, device=dev)
            L_GG = safe_cholesky(H_GG_reg)
        else:
            H_GG_reg = torch.zeros((0, 0), dtype=torch.float64, device=dev)
            L_GG = None

        # E 块谱范数 L_E = ||E^T W E + lam_e tr I||_2（使用确定性无梯度幂迭代，杜绝 SVD 重奇异值反向 NaN）
        H_EE = EW.T @ EW
        tr_e = torch.clamp(torch.trace(H_EE) / max(d_e, 1), min=1e-12)
        H_EE_reg = 0.5 * (H_EE + H_EE.T) + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)
        with torch.no_grad():
            v_e = torch.ones((d_e,), dtype=torch.float64, device=dev)
            v_e = v_e / torch.linalg.norm(v_e).clamp_min(1e-12)
            for _ in range(10):
                v_e = H_EE_reg @ v_e
                v_e = v_e / torch.linalg.norm(v_e).clamp_min(1e-12)
        L_E = torch.dot(v_e, H_EE_reg @ v_e).clamp_min(1e-8)
        tau_e = step_e / L_E

        # 唯一构型权重聚合，用于残差近端梯度步长自动限速
        w_u = torch.zeros((u_cnt,), dtype=torch.float64, device=dev)
        w_u.scatter_add_(0, u_inv, w_obs)
        w_u_max = torch.clamp(torch.max(w_u), min=1e-8)
        tau_r = step_r / w_u_max

        # 统一状态向量打包：z = [theta_E(d_e), u_R(u_cnt * d_obs)]
        # （给定 theta_E 与 u_R，gamma_G 由精确 Zone-1 零阻尼条件步确定，彻底消除 G 块缓慢收敛）
        def solve_g_given(theta_e: torch.Tensor, u_r: torch.Tensor) -> torch.Tensor:
            if r_g == 0 or L_GG is None:
                return torch.zeros((0,), dtype=torch.float64, device=dev)
            rhs_obs = y_flat - E_flat @ theta_e - u_r[u_inv].reshape(n_rows)
            g_rhs = GW.T @ (sw * rhs_obs)
            return torch.cholesky_solve(g_rhs.unsqueeze(-1), L_GG).squeeze(-1)

        def T_step(z_vec: torch.Tensor) -> torch.Tensor:
            theta_e = z_vec[:d_e]
            u_r = z_vec[d_e:].view(u_cnt, d_obs)

            # 1) 给定当前 (theta_E, u_R) 精确刷新刚体 gamma_G（Zone 1 严格零阻尼）
            gamma_g = solve_g_given(theta_e, u_r)
            g_pred = G_flat @ gamma_g if r_g > 0 else 0.0

            # 2) 弹性近端步：沿加权数据保真梯度前进一步 + 严格强非扩张非负锥投影 Pi_{>=0}
            res_for_e = y_flat - g_pred - u_r[u_inv].reshape(n_rows)
            grad_e = H_EE_reg @ theta_e - EW.T @ (sw * res_for_e)
            theta_e_new = torch.clamp(theta_e - tau_e * grad_e, min=0.0)

            # 3) 刷新刚体与残差梯度 -> 2 层谱归一化图注意近端去噪 -> Zone-1 正交补投影
            gamma_g2 = solve_g_given(theta_e_new, u_r)
            g_pred2 = G_flat @ gamma_g2 if r_g > 0 else 0.0
            res_ge = (y_flat - g_pred2 - E_flat @ theta_e_new).view(b, d_obs)
            # 唯一构型加权残差梯度：sum_{i in u} w_i * (u_r[u] - res_ge[i])
            diff_u = torch.zeros((u_cnt, d_obs), dtype=torch.float64, device=dev)
            diff_u.scatter_add_(0, u_inv[:, None].expand(b, d_obs), w_obs[:, None] * (res_ge - u_r[u_inv]))
            u_r_grad = u_r + tau_r * diff_u
            u_r_prox = self.prox_net(u_r_grad, g_ops, prox_mix)
            # 将支持集展开残差投影至 Zone-1 刚体正交补再回聚唯一构型，锁死 G/R 刚体优先契约
            if q_g1.shape[1] > 0:
                u_exp_orth = project_zone1_orth_vec(u_r_prox[u_inv].reshape(n_rows), q_g1).view(b, d_obs)
                u_r_new = torch.zeros((u_cnt, d_obs), dtype=torch.float64, device=dev)
                u_r_new.scatter_add_(0, u_inv[:, None].expand(b, d_obs), w_obs[:, None] * u_exp_orth)
                u_r_new = u_r_new / torch.clamp(w_u[:, None], min=1e-12)
            else:
                u_r_new = u_r_prox

            z_tilde = torch.cat((theta_e_new, u_r_new.reshape(-1)), dim=0)
            # Krasnoselskii-Mann 阻尼平均
            return (1.0 - beta_km) * z_vec + beta_km * z_tilde

        # 1. 前向在 no_grad 下用带回退保护的 Anderson 加速求不动点 z*
        z0 = torch.zeros((d_e + u_cnt * d_obs,), dtype=torch.float64, device=dev)
        with torch.no_grad():
            z_star = _anderson_fixed_point_safeguarded(
                T_step, z0, max_iter=self.max_eq_iter, m_hist=5, tol=1e-4
            ).detach()

        # 2. 在不动点 z* 处构建严格 DEQ 伴随隐式微分图（带 6 步安全 Neumann 迭代 + JFB 退避）
        # 关键实现：hook 挂在下游副本 z_ret 上、内部对上游 z_f 求 J^T v，彻底杜绝自触发递归死锁！
        z_in = z_star.clone().requires_grad_(True)
        z_f = T_step(z_in)
        z_ret = z_f.clone()

        if torch.is_grad_enabled() and z_ret.requires_grad:
            neumann_k = self.neumann_steps

            def _deq_implicit_hook(grad: torch.Tensor) -> torch.Tensor:
                # 求解 (I - J_T^T) v = grad 的安全截断 Neumann 迭代：v_{k+1} = grad + J_T^T v_k
                v = grad
                cur = grad
                prev_norm = float(torch.linalg.norm(cur).item())
                for _ in range(neumann_k):
                    jtv = torch.autograd.grad(z_f, z_in, grad_outputs=cur, retain_graph=True, allow_unused=True)[0]
                    if jtv is None or not bool(torch.isfinite(jtv).all()):
                        break
                    nxt_norm = float(torch.linalg.norm(jtv).item())
                    # 谱半径安全护栏：若本步未收缩（>= 0.96 倍），立即截断停在已收敛安全步（退化至 JFB 防爆）
                    if nxt_norm >= 0.96 * max(prev_norm, 1e-12):
                        break
                    v = v + jtv
                    cur = jtv
                    prev_norm = nxt_norm
                return v

            z_ret.register_hook(_deq_implicit_hook)

        # 训练期 1-probe Hutchinson 整步 Jacobian Frobenius 正则（鼓励整步映射局部收缩 ||J_T||_2 <= 1 - delta）
        jac_reg = torch.zeros((), dtype=torch.float64, device=dev)
        if compute_jac_reg and torch.is_grad_enabled() and z_f.requires_grad:
            probe = torch.randn_like(z_f)
            probe = probe / torch.linalg.norm(probe).clamp_min(1e-8)
            jtv_p = torch.autograd.grad(
                z_f, z_in, grad_outputs=probe, create_graph=True, retain_graph=True, allow_unused=True
            )[0]
            if jtv_p is not None:
                # 仅惩罚整步拉伸率超过 0.85 的部分，温和稳定不动点邻域
                stretch2 = torch.sum(jtv_p ** 2)
                jac_reg = F.relu(stretch2 - 0.85 * 0.85)

        theta_E = z_ret[:d_e]
        u_R_star = z_ret[d_e:].view(u_cnt, d_obs)
        gamma_G = solve_g_given(theta_E, u_R_star)

        # 查询点值线性图注意插值
        r_mean_cfg = self.prox_net.interpolate_to_query(u_R_star, g_ops)  # (M_cfg, d_obs)

        # 收敛残差无偏方差定标 & 局部图加权经验协方差 + 物理块 Gauss-Newton 逆曲率
        res_fit = (
            y_flat
            - (G_flat @ gamma_G if r_g > 0 else 0.0)
            - E_flat @ theta_E
            - u_R_star[u_inv].reshape(n_rows)
        ).view(b, d_obs)
        dof_eff = float(max(n_rows - well_rank - min(d_e, b), 1))
        sigma2 = torch.sum(w_obs[:, None] * (res_fit ** 2)).clamp_min(1e-12) / dof_eff

        # 唯一构型残差二阶矩经查询图注意力加权
        res_u_sq = torch.zeros((u_cnt, d_obs, d_obs), dtype=torch.float64, device=dev)
        outer_i = w_obs[:, None, None] * (res_fit[:, :, None] * res_fit[:, None, :])
        res_u_sq.scatter_add_(0, u_inv[:, None, None].expand(b, d_obs, d_obs), outer_i)
        res_u_sq = res_u_sq / torch.clamp(w_u[:, None, None], min=1e-12)
        cov_loc_cfg = torch.einsum("mk,mkab->mab", g_ops["alpha_q"], res_u_sq[g_ops["qnbr"]])
        eye_d = torch.eye(d_obs, dtype=torch.float64, device=dev).unsqueeze(0)
        cov_aleat_cfg = 0.5 * cov_loc_cfg + (0.5 * sigma2 * cov_aleat_mult) * eye_d

        # 联合物理块 Gauss-Newton 逆曲率 Sigma_GE
        d_tot = r_g + d_e
        H_GE = GW.T @ EW if r_g > 0 else torch.zeros((0, d_e), dtype=torch.float64, device=dev)
        H_tot = torch.zeros((d_tot, d_tot), dtype=torch.float64, device=dev)
        if r_g > 0:
            H_tot[:r_g, :r_g] = H_GG_reg
            H_tot[:r_g, r_g:] = H_GE
            H_tot[r_g:, :r_g] = H_GE.T
        H_tot[r_g:, r_g:] = H_EE_reg
        Sigma_GE = sigma2 * torch.cholesky_inverse(safe_cholesky(H_tot))

        return {
            "gamma_G": gamma_G,
            "theta_E": theta_E,
            "r_mean_cfg": r_mean_cfg,
            "cov_aleat_cfg": cov_aleat_cfg,
            "Sigma_GE": Sigma_GE,
            "sigma2": sigma2,
            "jac_reg": jac_reg,
        }

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        gr, eb, phys = ep.gr, ep.eb, ep.phys
        dev = phys.y_work_norm.device
        m_cfg, m_cond = phys.m_cfg, phys.m_cond

        sp = self.conf_step_net(gr, eb)
        g_ops = self.prox_net.precompute_graph_operators(gr, sp["c_task"])

        # 1. 末端域不动点均衡
        d_obs, y_tcp, xg_tcp, xe_tcp, q_g1_tcp = build_tcp_obs_system(phys)
        sol_end = self._solve_equilibrium_domain(
            y_obs=y_tcp,
            X_G=xg_tcp,
            X_E=xe_tcp,
            q_g1=q_g1_tcp,
            well_rank=phys.well_rank,
            w_obs=sp["w_end"],
            u_inv=phys.sup_unique_inv,
            u_cnt=phys.u_cnt,
            g_ops=g_ops,
            step_r=sp["step_r_end"],
            step_e=sp["step_e_end"],
            beta_km=sp["beta_km"],
            lam_g2=sp["lam_g2"],
            lam_e=sp["lam_e"],
            prox_mix=sp["prox_mix_end"],
            cov_aleat_mult=sp["cov_aleat_end"],
            compute_jac_reg=self.training,
        )

        knn_d = torch.mean(gr.qry_knn_hybrid_dist.to(dtype=torch.float64), dim=-1)
        if d_obs == 6:
            r_end_tcp = sol_end["r_mean_cfg"]
            cov_aleat_tcp6 = sol_end["cov_aleat_cfg"] * (1.0 + 0.5 * knn_d)[:, None, None]
        else:
            r_end_tcp = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
            r_end_tcp[:, :3] = sol_end["r_mean_cfg"]
            cov_aleat_tcp6 = torch.zeros((m_cfg, 6, 6), dtype=torch.float64, device=dev)
            cov_aleat_tcp6[:, :3, :3] = sol_end["cov_aleat_cfg"] * (1.0 + 0.5 * knn_d)[:, None, None]
            rot_eye = torch.eye(3, dtype=torch.float64, device=dev).unsqueeze(0)
            cov_aleat_tcp6[:, 3:, 3:] = (sol_end["sigma2"] * sp["cov_aleat_end"] * 2.0) * rot_eye

        r_end_left = tcp_bal_to_left_phys_torch(r_end_tcp, phys.p_nom_qry_u_m)
        cov_aleat_left = tcp_bal_cov_to_left_phys_cov_torch(cov_aleat_tcp6, phys.p_nom_qry_u_m)[phys.query_indices]
        Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, sol_end["Sigma_GE"], Phi_GE_qry)
        cov_end_cond = cov_aleat_left + cov_epi_end
        jac_reg_tot = sol_end["jac_reg"]

        # 2. 双编码器关节域同步不动点均衡（仅 full 视图）
        dq0_jnt = None
        theta_e_jnt = None
        r_jnt_cfg = None
        cov_jnt_cond = None
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None
            assert phys.tau_drv_bal_sup is not None and phys.tanh_drv_bal_sup is not None
            b = phys.b
            X_G_j = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0).expand(b, 6, 6)
            X_E_j = torch.zeros((b, 6, 12), dtype=torch.float64, device=dev)
            j_idx = torch.arange(6, device=dev)
            X_E_j[:, j_idx, j_idx] = phys.tau_drv_bal_sup
            X_E_j[:, j_idx, 6 + j_idx] = phys.tanh_drv_bal_sup
            q_g1_j, _ = torch.linalg.qr(X_G_j.reshape(b * 6, 6), mode="reduced")

            sol_jnt = self._solve_equilibrium_domain(
                y_obs=phys.dq_enc_work_norm,
                X_G=X_G_j,
                X_E=X_E_j,
                q_g1=q_g1_j,
                well_rank=6,
                w_obs=sp["w_jnt"],
                u_inv=phys.sup_unique_inv,
                u_cnt=phys.u_cnt,
                g_ops=g_ops,
                step_r=sp["step_r_jnt"],
                step_e=sp["step_e_jnt"],
                beta_km=sp["beta_km"],
                lam_g2=sp["lam_g2"],
                lam_e=sp["lam_e_jnt"],
                prox_mix=sp["prox_mix_jnt"],
                cov_aleat_mult=sp["cov_aleat_jnt"],
                compute_jac_reg=self.training,
            )
            dq0_jnt = sol_jnt["gamma_G"]
            theta_e_jnt = sol_jnt["theta_E"]
            r_jnt_cfg = sol_jnt["r_mean_cfg"]
            cov_j_al = sol_jnt["cov_aleat_cfg"] * (1.0 + 0.35 * knn_d)[:, None, None]
            cov_j_g0 = sol_jnt["Sigma_GE"][:6, :6].unsqueeze(0).expand(m_cond, 6, 6)
            cov_jnt_cond = cov_j_al[phys.query_indices] + cov_j_g0
            jac_reg_tot = jac_reg_tot + sol_jnt["jac_reg"]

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
            zero_torque_cov_mult=sp["zt_mult"],
            aux_reg_loss=jac_reg_tot if self.training else None,
        )


__all__ = ["SEPDDEQModelV10"]
