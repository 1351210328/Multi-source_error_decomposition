"""路线 1：EC-NREML — 深度核误差对照神经 REML 混合效应反演网络（~155K 参数）。

核心理论与文献谱系：
- Patterson & Thompson (1971) / Harville (1974)：误差对照限制极大似然（Profile REML）；
- Wilson et al. (2016, AISTATS) Deep Kernel Learning (DKL) + Patacchiola et al. (2020, NeurIPS) Deep Kernel Transfer；
- Amos & Kolter (2017, ICML) OptNet：带精确 KKT 有效集隐式微分的非负凸二次规划。

严格架构边界与职责分工：
1. 神经网络仅吃隔离无量纲诊断量（`GRDiagTensors` / `EDiagTensors`），学习任务上下文、非平稳深度核嵌入、
   6×6 信号/噪声通道相关矩阵、逐点异方差可靠性权重与相对阻尼，严禁直接回归有量纲 G/E/R 参数；
2. 物理求解器在商空间 TCP 中心坐标系下利用同时对角化 + 精确 Woodbury 恒等式，以 d_obs × O(U^3) 零近似复杂度
   求逆异方差耦合核矩阵，再经 Schur 补 + 可微 24D KKT QP 完成精确非负弹性与条件刚体反演；
3. 协方差严格定位为约束均值下的保守外包络高斯近似（Laplace outer approximation），叠加查询过零齿隙偶然调制；
4. `full` 双编码器视图下同步执行 6D 关节域深度核 REML + 12D 驱动/空程 QP 与末端域伴随差分 REML + 12D 离轴 QP。
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from src.models.quotient_base import (
    EDiagTensors,
    GRDiagTensors,
    ModelForwardOutputV11,
    PreparedEpisodeV11,
    V11ModelBase,
    build_adjoint_tcp_mrad_torch,
    build_tcp_obs_system,
    restore_from_quotient_v11,
    safe_cholesky,
    solve_nnls_qp_diff,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


class _SparseVariogramGAT(nn.Module):
    """基于公共混合拓扑距离 O(U) 稀疏变差图的 2 层多头图注意力任务编码器（0-齐次）。"""

    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = int(n_layers)
        self.d_head = d_model // n_heads

        # 节点特征：e_tilde_u(6) + repeat_disp(1) + rad_tan_u(2) + lev_g_u(1) + dq_enc_u(6) + budget_vis(5) = 21
        self.node_in = nn.Sequential(
            nn.Linear(21, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 边特征：pair_du(6) + hybrid_dist(1) + cos_h(1x..4x)(24) + semivariogram(1) + autocorr(1) = 33
        self.edge_in = nn.Sequential(
            nn.Linear(33, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # 多层稀疏图注意力（默认 2 层，支持按调参扩展）
        self.q_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(self.n_layers)])
        self.k_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(self.n_layers)])
        self.v_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(self.n_layers)])
        self.e_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(self.n_layers)])
        self.out_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(self.n_layers)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.n_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(self.n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            for _ in range(self.n_layers)
        ])
        self.pool_attn = nn.Linear(d_model, 1)

        # 全局谱、可辨识度与无量纲变差听诊器融合：graph_mean(D) + graph_attn(D) + svd_G(42) + svd_E(18)
        # + pa_GE(6) + load_exc(4) + band_power(30) + band_cond(30) + budget_vis(5) + vario_steth(6) = 2D + 141
        self.ctx_fuse = nn.Sequential(
            nn.Linear(d_model * 2 + 141, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    @staticmethod
    def _compute_variogram_stethoscope(gr_diag: GRDiagTensors) -> torch.Tensor:
        """从纯无量纲构型距离与经验半变异提取 6 维 0-齐次听诊器特征（零负载泄漏）。

        包含：最近邻块金-基台比、3-近邻稳健块金比、8-近邻中短程变异占比、短程与中短程粗糙度斜率、
        以及工作空间相对行程覆盖中位数（显式识别无重复采样高噪真机、C^1/C^2 粗糙度与窄窗子空间）。
        """
        u_cnt = gr_diag.u_sup_unique.shape[0]
        device = gr_diag.u_sup_unique.device
        dtype = gr_diag.u_sup_unique.dtype
        if u_cnt <= 1:
            return torch.zeros((6,), dtype=dtype, device=device)

        d_mat = gr_diag.pair_hybrid_dist.clone()
        diag_idx = torch.arange(u_cnt, device=device)
        d_mat[diag_idx, diag_idx] = 1e9
        sort_idx = torch.argsort(d_mat, dim=-1)
        sv_sorted = torch.gather(gr_diag.pair_semivariogram.clamp_min(0.0), 1, sort_idx)

        n_nbr = u_cnt - 1
        k1 = 1
        k3 = min(3, n_nbr)
        k8 = min(8, n_nbr)
        g_k1 = sv_sorted[:, :k1].mean()
        g_k3 = sv_sorted[:, :k3].mean()
        g_k8 = sv_sorted[:, :k8].mean()
        st_far = max(0, int(0.75 * n_nbr))
        g_sill = sv_sorted[:, st_far:n_nbr].mean().clamp_min(1e-6)

        r_nug1 = torch.log1p((g_k1 / g_sill).clamp_min(0.0))
        r_nug3 = torch.log1p((g_k3 / g_sill).clamp_min(0.0))
        r_mid8 = torch.log1p((g_k8 / g_sill).clamp_min(0.0))
        slope_1_3 = torch.clamp(torch.log((g_k3 + 1e-6) / (g_k1 + 1e-6)), -4.0, 4.0)
        slope_3_8 = torch.clamp(torch.log((g_k8 + 1e-6) / (g_k3 + 1e-6)), -4.0, 4.0)
        u_span_med = torch.median(gr_diag.u_sup_unique.amax(dim=0) - gr_diag.u_sup_unique.amin(dim=0))
        return torch.stack((r_nug1, r_nug3, r_mid8, slope_1_3, slope_3_8, u_span_med), dim=0)

    def forward(self, gr_diag: GRDiagTensors, e_diag: EDiagTensors) -> tuple[torch.Tensor, torch.Tensor]:
        u_cnt = gr_diag.u_sup_unique.shape[0]
        device = gr_diag.u_sup_unique.device
        dq_u = gr_diag.dq_enc_norm_u if gr_diag.dq_enc_norm_u is not None else torch.zeros((u_cnt, 6), device=device)
        bv = gr_diag.budget_visibility_vec.unsqueeze(0).expand(u_cnt, -1)
        x_node = torch.cat(
            (
                gr_diag.e_tilde_u,
                gr_diag.repeat_dispersion_norm.unsqueeze(-1),
                gr_diag.radial_tangential_u,
                gr_diag.leverage_G_u.unsqueeze(-1),
                dq_u,
                bv,
            ),
            dim=-1,
        )  # (U, 21)
        h = self.node_in(x_node)  # (U, D)

        nbr = gr_diag.sparse_nbr_idx  # (U, K)
        u_idx = torch.arange(u_cnt, device=device).unsqueeze(-1).expand_as(nbr)
        e_du = gr_diag.pair_du[u_idx, nbr]                          # (U, K, 6)
        e_d = gr_diag.pair_hybrid_dist[u_idx, nbr].unsqueeze(-1)    # (U, K, 1)
        e_c14 = gr_diag.pair_cos_h[u_idx, nbr, :, :4].reshape(u_cnt, nbr.shape[1], 24)
        e_var = torch.log1p(gr_diag.pair_semivariogram[u_idx, nbr].clamp_min(0.0)).unsqueeze(-1)
        e_ac = torch.tanh(gr_diag.pair_autocorr[u_idx, nbr]).unsqueeze(-1)
        e_feat = self.edge_in(torch.cat((e_du, e_d, e_c14, e_var, e_ac), dim=-1))  # (U, K, D)

        scale = 1.0 / math.sqrt(self.d_head)
        k_sp = nbr.shape[1]
        for layer in range(self.n_layers):
            h_n = self.norms1[layer](h)
            q = self.q_projs[layer](h_n).view(u_cnt, 1, self.n_heads, self.d_head)
            h_nbr = h_n[nbr]  # (U, K, D)
            e_emb = self.e_projs[layer](e_feat)
            k = (self.k_projs[layer](h_nbr) + e_emb).view(u_cnt, k_sp, self.n_heads, self.d_head)
            v = (self.v_projs[layer](h_nbr) + e_emb).view(u_cnt, k_sp, self.n_heads, self.d_head)
            logits = torch.sum(q * k, dim=-1) * scale  # (U, K, H)
            attn = torch.softmax(logits, dim=1)
            agg = torch.sum(attn.unsqueeze(-1) * v, dim=1).reshape(u_cnt, self.d_model)
            h = h + self.out_projs[layer](agg)
            h = h + self.ffns[layer](self.norms2[layer](h))

        w_pool = torch.softmax(self.pool_attn(h).squeeze(-1), dim=0)
        g_attn = torch.sum(w_pool.unsqueeze(-1) * h, dim=0)
        g_mean = torch.mean(h, dim=0)
        vario_steth = self._compute_variogram_stethoscope(gr_diag)
        glob = torch.cat(
            (
                g_mean,
                g_attn,
                gr_diag.svd_G_norm,
                e_diag.svd_E_norm,
                e_diag.principal_angle_cos_GE,
                e_diag.load_excitation_vec,
                gr_diag.band_power_ratio.reshape(-1),
                gr_diag.band_aliasing_cond.reshape(-1),
                gr_diag.budget_visibility_vec,
                vario_steth,
            ),
            dim=0,
        )
        task_ctx = self.ctx_fuse(glob)
        return task_ctx, h


class _FiLMDeepKernelNet(nn.Module):
    """上下文调制非平稳深度核映射与统计超参数头（严禁接收 EDiagTensors，天然零查询负载泄漏）。"""

    def __init__(
        self,
        d_ctx: int = 64,
        d_hid: int = 64,
        d_emb: int = 16,
        n_film_layers: int = 3,
        min_ell: float = 0.12,
    ) -> None:
        super().__init__()
        self.d_emb = d_emb
        self.min_ell = float(min_ell)
        # 多层 FiLM 条件残差块（默认 3 层）：cfg_feat(30) -> d_hid -> d_emb
        self.in_proj = nn.Linear(30, d_hid)
        self.film_layers = nn.ModuleList([nn.Linear(d_ctx, d_hid * 2) for _ in range(int(n_film_layers))])
        self.res_blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_hid),
            )
            for _ in range(int(n_film_layers))
        ])
        self.out_proj = nn.Sequential(nn.LayerNorm(d_hid), nn.Linear(d_hid, d_emb))

        # 统计超参数头：
        # - 末端域：6 维长度尺度 + 1 维 DKL 长度尺度 + 6 维多粗糙度/全谐波核权重 + 1 维 log_eta_r + 2 维阻尼(g2, e) = 16
        # - 末端域信号/噪声 6x6 Cholesky 下三角因子：各 21 维 = 42
        # - 关节域（双编码器与伴随推前算子核共用）：6 维长度尺度 + 1 维 DKL 长度尺度 + 6 维核权重 + 1 维 log_eta_jnt + 1 维 lam_e_jnt + 21 维信号 Cayley+eig + 6 维噪声对角 = 42
        # - 算子值关节核与全量域单轴谱附加头：1 维 log_eta_op_jnt + 30 维 (6×5) 单轴物理谱先验权重 = 31
        # - V11 方案 A 解耦附加头：1 维双编码器独立末端 log_eta_r_end_dual + 3 维独立 3D Cayley 正交旋转参数 = 4
        self.hyper_head = nn.Sequential(
            nn.Linear(d_ctx, d_ctx),
            nn.GELU(),
            nn.Linear(d_ctx, 16 + 42 + 42 + 31 + 4),
        )
        # 保守中性初始化（保证训练初期核带宽、信噪比与通道相关阵良态）
        nn.init.zeros_(self.hyper_head[-1].weight)
        nn.init.zeros_(self.hyper_head[-1].bias)

    @staticmethod
    def _tril_to_chol_and_spd6(raw21: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """将 21 维向量映射为迹归一化为 6.0 的下三角 Cholesky 因子 L 与 SPD 矩阵 L L^T（float64）。"""
        dev = raw21.device
        L = torch.zeros((6, 6), dtype=torch.float64, device=dev)
        tril_idx = torch.tril_indices(6, 6, device=dev)
        raw64 = raw21.to(dtype=torch.float64)
        diag_mask = tril_idx[0] == tril_idx[1]
        vals = torch.where(
            diag_mask,
            F.softplus(raw64 + 0.5413) + 0.15,
            0.35 * torch.tanh(raw64),
        )
        L[tril_idx[0], tril_idx[1]] = vals
        cov = L @ L.T
        tr = torch.trace(cov).clamp_min(1e-6)
        scale = torch.sqrt(6.0 / tr)
        L_norm = L * scale
        return L_norm, L_norm @ L_norm.T

    @staticmethod
    def _cayley_orth6(raw15: torch.Tensor) -> torch.Tensor:
        """通过精确 Cayley 变换 (I - A)(I + A)^{-1} 将 15 维反对称参数映射为严格正交矩阵 Q_6（零 eigh 退化风险）。"""
        dev = raw15.device
        A = torch.zeros((6, 6), dtype=torch.float64, device=dev)
        triu_idx = torch.triu_indices(6, 6, offset=1, device=dev)
        a_vals = 0.5 * torch.tanh(raw15.to(dtype=torch.float64))
        A[triu_idx[0], triu_idx[1]] = a_vals
        A[triu_idx[1], triu_idx[0]] = -a_vals
        eye6 = torch.eye(6, dtype=torch.float64, device=dev)
        return torch.linalg.solve(eye6 + A, eye6 - A)

    @staticmethod
    def _cayley_orth3(raw3: torch.Tensor) -> torch.Tensor:
        """通过精确 3×3 Cayley 变换 (I - A)(I + A)^{-1} 将 3 维反对称参数映射为严格光滑正交矩阵 Q_3（消除 3D QR 符号跳变）。"""
        dev = raw3.device
        A = torch.zeros((3, 3), dtype=torch.float64, device=dev)
        triu_idx = torch.triu_indices(3, 3, offset=1, device=dev)
        a_vals = 0.5 * torch.tanh(raw3.to(dtype=torch.float64))
        A[triu_idx[0], triu_idx[1]] = a_vals
        A[triu_idx[1], triu_idx[0]] = -a_vals
        eye3 = torch.eye(3, dtype=torch.float64, device=dev)
        return torch.linalg.solve(eye3 + A, eye3 - A)

    def _embed_cfg(self, cfg_feat: torch.Tensor, task_ctx: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(cfg_feat)
        for film, blk in zip(self.film_layers, self.res_blocks):
            gamma_beta = film(task_ctx)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            h = h + blk(h * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta)
        z = self.out_proj(h)
        # 单位球面归一化 + 平滑尺度，防止深度特征爆炸破坏核条件数
        return F.normalize(z, p=2, dim=-1)

    def forward(self, gr_diag: GRDiagTensors, task_ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        phi_sup = self._embed_cfg(gr_diag.cfg_feat_sup_u, task_ctx).to(dtype=torch.float64)
        phi_qry = self._embed_cfg(gr_diag.cfg_feat_qry_u, task_ctx).to(dtype=torch.float64)
        raw = self.hyper_head(task_ctx)
        h_end = raw[:16].to(dtype=torch.float64)
        ch_sig_raw = raw[16:37]
        ch_noi_raw = raw[37:58]
        h_jnt = raw[58:100].to(dtype=torch.float64)
        h_op = raw[100:131].to(dtype=torch.float64)
        h_extra = raw[131:135].to(dtype=torch.float64)

        ell_end = F.softplus(h_end[0:6] - 0.5) + self.min_ell
        ell_dkl_end = F.softplus(h_end[6] - 0.2) + 0.20
        w_ker_end = torch.softmax(h_end[7:13], dim=0)  # [Mat52, Mat32, DKL, H1, H2, H34]
        eta_r_end = torch.exp(torch.clamp(h_end[13], -5.0, 4.5))
        # 双编码器 full 视图末端域独立 SNR（与单通道彻底解耦，移除旧版 max=1.5 硬截断）
        eta_r_end_dual = torch.exp(torch.clamp(h_extra[0] - 0.5, -5.0, 4.5))
        # Zone-2 刚体弱数值稳态 Tikhonov 阻尼（配合 solve_domain 中按 Zone-2 自身奇异谱迹 tr_g2 标定；
        # 上限严格约束于 0.01，保证 Zone-2 可辨识刚体模态收缩偏差 <= 1% 且与 lam_e 同量级，杜绝先验压缩向 E/R 泄漏）
        lam_g2 = torch.exp(torch.clamp(h_end[14] - 6.0, -9.5, -4.605170185988091))
        lam_e = torch.exp(torch.clamp(h_end[15] - 2.3, -7.0, 2.0))

        L_e_end, sigma_e_ch = self._tril_to_chol_and_spd6(ch_noi_raw)
        Q_ch_end = self._cayley_orth6(ch_sig_raw[:15])
        Q_ch_end_3d = self._cayley_orth3(h_extra[1:4])
        eig_ch_end = torch.exp(torch.clamp(ch_sig_raw[15:21].to(dtype=torch.float64), -3.0, 3.0))
        eig_ch_end = eig_ch_end * (6.0 / eig_ch_end.sum().clamp_min(1e-6))

        ell_jnt = F.softplus(h_jnt[0:6] - 0.5) + self.min_ell
        ell_dkl_jnt = F.softplus(h_jnt[6] - 0.2) + 0.20
        w_ker_jnt = torch.softmax(h_jnt[7:13], dim=0)  # [Mat52, Mat32, DKL, H1, H2, H34]
        eta_r_jnt = torch.exp(torch.clamp(h_jnt[13] + 1.0, -4.0, 6.0))
        lam_e_jnt = torch.exp(torch.clamp(h_jnt[14] - 2.5, -7.0, 2.0))
        Q_ch_jnt = self._cayley_orth6(h_jnt[15:30])
        eig_ch_jnt = torch.exp(torch.clamp(h_jnt[30:36], -3.0, 3.0))
        eig_ch_jnt = eig_ch_jnt * (6.0 / eig_ch_jnt.sum().clamp_min(1e-6))
        noi_jnt_diag = F.softplus(h_jnt[36:42] + 0.5413) + 0.15
        noi_jnt_diag = noi_jnt_diag * (6.0 / noi_jnt_diag.sum().clamp_min(1e-6))
        L_e_jnt = torch.diag(torch.sqrt(noi_jnt_diag))

        eta_op_jnt = torch.exp(torch.clamp(h_op[0] + 0.2, -5.0, 5.0))
        eta_spec_band = torch.exp(torch.clamp(h_op[1:31].view(6, 5) - 0.5, -6.0, 4.0))

        return {
            "phi_sup": phi_sup,
            "phi_qry": phi_qry,
            "ell_end": ell_end,
            "ell_dkl_end": ell_dkl_end,
            "w_ker_end": w_ker_end,
            "eta_r_end": eta_r_end,
            "eta_r_end_dual": eta_r_end_dual,
            "lam_g2": lam_g2,
            "lam_e": lam_e,
            "L_e_end": L_e_end,
            "Q_ch_end": Q_ch_end,
            "Q_ch_end_3d": Q_ch_end_3d,
            "eig_ch_end": eig_ch_end,
            "sigma_e_ch": sigma_e_ch,
            "ell_jnt": ell_jnt,
            "ell_dkl_jnt": ell_dkl_jnt,
            "w_ker_jnt": w_ker_jnt,
            "eta_r_jnt": eta_r_jnt,
            "lam_e_jnt": lam_e_jnt,
            "L_e_jnt": L_e_jnt,
            "Q_ch_jnt": Q_ch_jnt,
            "eig_ch_jnt": eig_ch_jnt,
            "eta_op_jnt": eta_op_jnt,
            "eta_spec_band": eta_spec_band,
        }


class _HeteroscedasticNoiseNet(nn.Module):
    """神经异方差观测可靠性权重与查询端过零齿隙偶然方差调制头（0-齐次）。"""

    def __init__(self, d_ctx: int = 64, d_hid: int = 64) -> None:
        super().__init__()
        # 支持点特征：e_tilde(6) + obs_mask(6) + rad_tan(2) + rep_disp(1) + lev_joint(1) + zero_prox_sup(6) + ctx(64) = 86
        self.sup_weight_net = nn.Sequential(
            nn.Linear(22 + d_ctx, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Linear(d_hid, 32),
            nn.GELU(),
            nn.Linear(32, 2),  # [末端可靠性 logit, 关节编码器可靠性 logit]
        )
        # 查询端过零齿隙偶然方差倍率（严禁流入 G/E/R 均值，仅平滑调制总协方差）
        self.qry_zt_net = nn.Sequential(
            nn.Linear(6 + d_ctx, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.sup_weight_net[-1].weight)
        nn.init.zeros_(self.sup_weight_net[-1].bias)
        nn.init.zeros_(self.qry_zt_net[-1].weight)
        nn.init.zeros_(self.qry_zt_net[-1].bias)

    def forward(
        self,
        gr_diag: GRDiagTensors,
        e_diag: EDiagTensors,
        task_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = gr_diag.e_tilde.shape[0]
        m_cond = e_diag.zero_torque_proximity_qry.shape[0]
        rep_sup = gr_diag.repeat_dispersion_norm[gr_diag.sup_unique_inv].unsqueeze(-1)
        ctx_b = task_ctx.unsqueeze(0).expand(b, -1)
        x_sup = torch.cat(
            (
                gr_diag.e_tilde,
                gr_diag.obs_dim_mask,
                gr_diag.radial_tangential_energy,
                rep_sup,
                e_diag.leverage_joint_sup.unsqueeze(-1),
                e_diag.zero_torque_proximity_sup,
                ctx_b,
            ),
            dim=-1,
        )
        raw_w = self.sup_weight_net(x_sup).to(dtype=torch.float64)
        # 按观测方差因子 1/w_i 的算术平均严格等于 1.0 归一化（即调和平均 w_harm == 1.0），
        # 彻底消除 Jensen 不等式导致查询端白噪声方差系统性低估约 10% 的欠覆盖偏差
        w_end_raw = torch.exp(1.4 * torch.tanh(raw_w[:, 0]))
        w_end = w_end_raw * torch.mean(1.0 / w_end_raw)

        w_jnt_raw = torch.exp(1.4 * torch.tanh(raw_w[:, 1]))
        w_jnt = w_jnt_raw * torch.mean(1.0 / w_jnt_raw)

        ctx_m = task_ctx.unsqueeze(0).expand(m_cond, -1)
        raw_zt = self.qry_zt_net(torch.cat((e_diag.zero_torque_proximity_qry, ctx_m), dim=-1)).squeeze(-1).to(dtype=torch.float64)
        # 过零齿隙调制倍率 in (0.65, 1.85)，初始接近 1.0
        zt_mult = torch.exp(0.45 * torch.tanh(raw_zt))
        return w_end, w_jnt, zt_mult


def _build_composite_kernel_blocks(
    gr_diag: GRDiagTensors,
    phi_sup: torch.Tensor,
    phi_qry: torch.Tensor,
    ell: torch.Tensor,
    ell_dkl: torch.Tensor,
    w_ker: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造 6 分量多粗糙度非平稳深度-物理全谐波复合核 (Matérn-5/2, Matérn-3/2, DKL, H1, H2, H34)。"""
    # 1) 混合拓扑各向异性 Matérn-5/2（C^2 光滑）与 Matérn-3/2（C^1 粗糙机械过渡）
    # 精确识别整周连续旋转轴（整周轴的 Legendre P1..P3 基底严格恒零，而有限位轴 P1/P2 不可能同时为零）：
    # - 有限位关节使用区间行程差 |u_i - u_j| in [0, 1]；
    # - 整周连续旋转关节使用圆周弦距 sqrt(0.5*(1 - cos(q_i - q_j))) in [0, 1]，彻底消除 ±pi/±2pi 边界撕裂！
    is_periodic = gr_diag.spec_1d_sup_u[:, :, :3].abs().amax(dim=(0, 2)) < 1e-6  # (6,) bool
    d_ss_fin = gr_diag.pair_du.to(dtype=torch.float64)
    d_ss_per = torch.sqrt(
        torch.clamp(0.5 * (1.0 - gr_diag.pair_cos_h[:, :, :, 0].to(dtype=torch.float64)), min=0.0) + 1e-12
    )
    d_ss_hyb = torch.where(is_periodic[None, None, :], d_ss_per, d_ss_fin)
    du_ss = d_ss_hyb / ell[None, None, :]
    r_ss = torch.sqrt(torch.sum(du_ss ** 2, dim=-1) + 1e-12)
    s5_ss = math.sqrt(5.0) * r_ss
    k_mat52_ss = (1.0 + s5_ss + (5.0 / 3.0) * (r_ss ** 2)) * torch.exp(-s5_ss)
    s3_ss = math.sqrt(3.0) * r_ss
    k_mat32_ss = (1.0 + s3_ss) * torch.exp(-s3_ss)

    d_qs_fin = gr_diag.qry_sup_du.to(dtype=torch.float64)
    d_qs_per = torch.sqrt(
        torch.clamp(0.5 * (1.0 - gr_diag.qry_sup_cos1.to(dtype=torch.float64)), min=0.0) + 1e-12
    )
    d_qs_hyb = torch.where(is_periodic[None, None, :], d_qs_per, d_qs_fin)
    du_qs = d_qs_hyb / ell[None, None, :]
    r_qs = torch.sqrt(torch.sum(du_qs ** 2, dim=-1) + 1e-12)
    s5_qs = math.sqrt(5.0) * r_qs
    k_mat52_qs = (1.0 + s5_qs + (5.0 / 3.0) * (r_qs ** 2)) * torch.exp(-s5_qs)
    s3_qs = math.sqrt(3.0) * r_qs
    k_mat32_qs = (1.0 + s3_qs) * torch.exp(-s3_qs)

    # 2) 非平稳深度核 RBF（在上下文 FiLM 归一化特征空间 phi_psi 上）
    d2_dkl_ss = torch.clamp(2.0 - 2.0 * (phi_sup @ phi_sup.T), min=0.0)
    k_dkl_ss = torch.exp(-0.5 * d2_dkl_ss / (ell_dkl ** 2))
    d2_dkl_qs = torch.clamp(2.0 - 2.0 * (phi_qry @ phi_sup.T), min=0.0)
    k_dkl_qs = torch.exp(-0.5 * d2_dkl_qs / (ell_dkl ** 2))

    # 3) 1x, 2x 与 3x+4x 机械圆周周期核（严格按 cos(h(q-q')) = cos(hq)cos(hq')+sin(hq)sin(hq') 构造 PSD Gram 核）
    k_h1_ss = torch.mean(gr_diag.pair_cos_h[:, :, :, 0].to(dtype=torch.float64), dim=-1)
    k_h2_ss = torch.mean(gr_diag.pair_cos_h[:, :, :, 1].to(dtype=torch.float64), dim=-1)
    k_h1_qs = torch.mean(gr_diag.qry_sup_cos1.to(dtype=torch.float64), dim=-1)
    k_h2_qs = torch.mean(gr_diag.qry_sup_cos2.to(dtype=torch.float64), dim=-1)

    h34_sup = gr_diag.spec_1d_sup_u[:, :, 7:11].to(dtype=torch.float64).reshape(-1, 24)  # [sin3, cos3, sin4, cos4] x 6
    h34_qry = gr_diag.spec_1d_qry_u[:, :, 7:11].to(dtype=torch.float64).reshape(-1, 24)
    k_h34_ss = (h34_sup @ h34_sup.T) / 12.0  # 精确等于 0.5 * mean_j(cos(3 dq) + cos(4 dq))，对角严格为 1.0！
    k_h34_qs = (h34_qry @ h34_sup.T) / 12.0

    K_ss = (
        w_ker[0] * k_mat52_ss
        + w_ker[1] * k_mat32_ss
        + w_ker[2] * k_dkl_ss
        + w_ker[3] * k_h1_ss
        + w_ker[4] * k_h2_ss
        + w_ker[5] * k_h34_ss
    )
    K_qs = (
        w_ker[0] * k_mat52_qs
        + w_ker[1] * k_mat32_qs
        + w_ker[2] * k_dkl_qs
        + w_ker[3] * k_h1_qs
        + w_ker[4] * k_h2_qs
        + w_ker[5] * k_h34_qs
    )
    k_qq_diag = torch.ones((phi_qry.shape[0],), dtype=torch.float64, device=phi_qry.device)
    K_ss = 0.5 * (K_ss + K_ss.T)
    return K_ss, K_qs, k_qq_diag


class _SpectralKroneckerREMLBlock:
    """精确 d_obs × O(U^3) 同时对角化 + Woodbury 异方差混合效应求解器（零可学习参数）。

    V11 方案 A 核心增强：
    1. Zone-2 刚体正则按 Zone-2 自身奇异谱迹均值 `tr_g2` 标定，杜绝 Zone-1 放大百倍碾压窄窗真机刚体偏移；
    2. 精确计算并扣除 Universal Kriging 趋势交叉抵消项 `K_tot(*, S) V_tot^{-1} X_GE`，消除真机参数方差百倍虚胖；
    3. 集成零参数、严格 0-齐次的 Harville-MacKay 一步在线 REML Evidence 信噪比自校准，抑制跨领域高噪真机振幅过冲。
    """

    @staticmethod
    def _solve_domain_core(
        *,
        y_obs: torch.Tensor,          # (b, d_obs)
        X_G: torch.Tensor,            # (b, d_obs, r_g)
        X_E: torch.Tensor,            # (b, d_obs, d_e)
        well_rank: int,
        w_obs: torch.Tensor,          # (b,) 逐观测点可靠性权重 (>0)
        u_inv: torch.Tensor,          # (b,) long in [0..U-1]
        u_cnt: int,
        K_ss: torch.Tensor,           # (U, U)
        K_qs: torch.Tensor,           # (M_cfg, U)
        k_qq_diag: torch.Tensor,      # (M_cfg,)
        eta_r: torch.Tensor,          # 标量 > 0
        L_e_ch: torch.Tensor,         # (d_obs, d_obs) 噪声通道下三角 Cholesky 因子
        Q_ch: torch.Tensor,           # (d_obs, d_obs) 正交特征旋转（Cayley 参数化，零 eigh 退化）
        eig_ch: torch.Tensor,         # (d_obs,) 相对信噪比特征值 > 0
        lam_g2: torch.Tensor,         # 标量 > 0（仅作用于 Zone 2）
        lam_e: torch.Tensor,          # 标量 > 0
        Psi_J: torch.Tensor | None = None,          # (b, d_obs, D_J) 伴随推前关节深度核/谱算子基
        Phi_J_qry_left: torch.Tensor | None = None, # (M_cfg, 6, D_J) 查询构型 6D 左坐标卡（或原生域）推前基
        p_nom_qry_u_m: torch.Tensor | None = None,  # (M_cfg, 3) 唯一查询名义位置（用于精准交叉协方差扣除）
        delta_nyst_qry_left: torch.Tensor | None = None,  # (M_cfg, 6, 6) Nyström 诱导先验方差补全项
        psi_in_native_domain: bool = False,         # 若 True，表示 Phi_J_qry_left 与观测同处原生 6D 关节域，无需 TCP->左卡变换
        probe_kappa_only: bool = False,             # 若 True，仅计算 Harville-MacKay REML Evidence 校准因子 kappa
    ) -> dict[str, torch.Tensor | None]:
        b, d_obs = y_obs.shape
        r_g = X_G.shape[-1]
        d_e = X_E.shape[-1]
        m_cfg = K_qs.shape[0]
        dev = y_obs.device

        # 1. 由精确 Cayley + Cholesky 直接构造白化算子（完全避免 eigh 重复特征值 1/0 梯度 NaN！）
        eye_d = torch.eye(d_obs, dtype=torch.float64, device=dev)
        L_e_inv = torch.linalg.solve_triangular(L_e_ch, eye_d, upper=False)
        eig_ch = torch.clamp(eig_ch, min=1e-6)
        # 通道白化矩阵 C_w = Q_ch^T L_e^{-1}，精确满足 C_w sigma_e C_w^T = I，C_w sigma_r C_w^T = diag(eig_ch)
        C_w = Q_ch.T @ L_e_inv               # (d_obs, d_obs)
        C_w_inv = L_e_ch @ Q_ch              # (d_obs, d_obs)

        # 2. 唯一构型权重聚合 W_U[u] = sum_{i in S_u} w_obs[i]
        w_u = torch.zeros((u_cnt,), dtype=torch.float64, device=dev)
        w_u.scatter_add_(0, u_inv, w_obs)
        w_u_safe = torch.clamp(w_u, min=1e-12)
        sqrt_wu = torch.sqrt(w_u_safe)
        inv_sqrt_wu = 1.0 / sqrt_wu

        # 3. 对每个白化通道 c = 0..d_obs-1 构造精确 U x U Cholesky：B_c = I_U + (eta_r * eig_ch[c]) * W_U^{1/2} K_ss W_U^{1/2}
        eye_u = torch.eye(u_cnt, dtype=torch.float64, device=dev)
        K_scaled = (sqrt_wu[:, None] * K_ss) * sqrt_wu[None, :]
        eta_c = eta_r * eig_ch  # (d_obs,)
        B_batch = eye_u.unsqueeze(0) + eta_c[:, None, None] * K_scaled.unsqueeze(0)  # (d_obs, U, U)
        L_B = safe_cholesky(B_batch)  # (d_obs, U, U)

        # 辅助算子 1：精确计算 V_cart^{-1} M（输入 M 形状 (b, d_obs, P) -> 返回 (b, d_obs, P)）
        def apply_V_cart_inv(mat_bdp: torch.Tensor) -> torch.Tensor:
            p_dim = mat_bdp.shape[-1]
            Z = torch.einsum("cd,bdp->bcp", C_w, mat_bdp)
            WZ = w_obs[:, None, None] * Z
            S_u = torch.zeros((u_cnt, d_obs, p_dim), dtype=torch.float64, device=dev)
            idx_exp = u_inv[:, None, None].expand(b, d_obs, p_dim)
            S_u.scatter_add_(0, idx_exp, WZ)
            S_norm = (inv_sqrt_wu[:, None, None] * S_u).permute(1, 0, 2)  # (d_obs, U, P)
            B_inv_S = torch.cholesky_solve(S_norm, L_B)
            delta_u = (S_norm - B_inv_S).permute(1, 0, 2) * inv_sqrt_wu[:, None, None]
            Vinv_Z = WZ - w_obs[:, None, None] * delta_u[u_inv]
            return torch.einsum("dc,bcp->bdp", C_w.T, Vinv_Z)

        # 辅助算子 2：精确计算 K_cart(q_*, S) @ z（输入 (b, d_obs, P) -> 返回 (M_cfg, d_obs, P)）
        def apply_K_cart_qry_from_vcinv(vcinv_bdp: torch.Tensor) -> torch.Tensor:
            p_dim = vcinv_bdp.shape[-1]
            q_white = torch.einsum("cd,bdp->bcp", C_w_inv.T, vcinv_bdp)  # (b, d_obs, P)
            g_u = torch.zeros((u_cnt, d_obs, p_dim), dtype=torch.float64, device=dev)
            g_u.scatter_add_(0, u_inv[:, None, None].expand(b, d_obs, p_dim), q_white)
            h_q = eta_c[None, :, None] * torch.einsum("mu,ucp->mcp", K_qs, g_u)  # (M_cfg, d_obs, P)
            return torch.einsum("dc,mcp->mdp", C_w_inv, h_q)

        # 4. 一次性批量应用 V_cart^{-1}，并在启用伴随推前关节算子核时执行精确双层 Block-Woodbury 求逆
        G_flat = X_G.reshape(b * d_obs, r_g)
        E_flat = X_E.reshape(b * d_obs, d_e)
        y_flat = y_obs.reshape(b * d_obs)

        has_op_jnt = Psi_J is not None and Psi_J.shape[-1] > 0
        if has_op_jnt:
            assert Psi_J is not None and Phi_J_qry_left is not None
            d_j = Psi_J.shape[-1]
            M_all = torch.cat((Psi_J, X_G, X_E, y_obs.unsqueeze(-1)), dim=-1)
            Vc_all = apply_V_cart_inv(M_all)
            U_J_bd = Vc_all[:, :, :d_j]
            U_J = U_J_bd.reshape(b * d_obs, d_j)
            Vc_GEy = Vc_all[:, :, d_j:].reshape(b * d_obs, r_g + d_e + 1)
            Psi_flat = Psi_J.reshape(b * d_obs, d_j)

            # 精确电容矩阵 C_J = I_{D_J} + Psi_J^T V_cart^{-1} Psi_J（严格正定）
            C_J = torch.eye(d_j, dtype=torch.float64, device=dev) + Psi_flat.T @ U_J
            C_J = 0.5 * (C_J + C_J.T)
            L_J = safe_cholesky(C_J)

            proj_GEy = Psi_flat.T @ Vc_GEy
            Vtot_GEy = Vc_GEy - U_J @ torch.cholesky_solve(proj_GEy, L_J)
            VG_flat = Vtot_GEy[:, :r_g]
            VE_flat = Vtot_GEy[:, r_g : r_g + d_e]
            Vy_flat = Vtot_GEy[:, -1]
        else:
            M_all = torch.cat((X_G, X_E, y_obs.unsqueeze(-1)), dim=-1)
            Vc_all = apply_V_cart_inv(M_all)
            Vc_GEy = Vc_all.reshape(b * d_obs, r_g + d_e + 1)
            VG_flat = Vc_GEy[:, :r_g]
            VE_flat = Vc_GEy[:, r_g : r_g + d_e]
            Vy_flat = Vc_GEy[:, -1]
            U_J_bd = None
            U_J = None
            Psi_flat = None
            L_J = None

        # 构造分块信息矩阵（Zone 1 刚体严格零惩罚；Zone 2 按自身迹 tr_g2 施加 lam_g2；E 加 lam_e）
        H_GG = G_flat.T @ VG_flat
        H_GE = G_flat.T @ VE_flat
        H_EE = E_flat.T @ VE_flat
        g_G = G_flat.T @ Vy_flat
        g_E = E_flat.T @ Vy_flat

        if r_g > 0:
            tr_g = torch.clamp(torch.trace(H_GG) / max(r_g, 1), min=1e-12)
            pen_g = torch.zeros((r_g,), dtype=torch.float64, device=dev)
            if well_rank < r_g:
                # 严格按 Zone-2 自身奇异谱对角均值标定相对阻尼，杜绝 Zone-1 大奇异值碾压 Zone-2 刚体偏移
                diag_g = torch.diagonal(H_GG, dim1=-2, dim2=-1)
                tr_g2 = torch.clamp(torch.mean(diag_g[well_rank:]), min=1e-12)
                pen_g[well_rank:] = lam_g2 * tr_g2
            H_GG_reg = 0.5 * (H_GG + H_GG.T) + torch.diag(pen_g) + (1e-11 * tr_g) * torch.eye(r_g, dtype=torch.float64, device=dev)
            L_GG = safe_cholesky(H_GG_reg)
            A_inv_GE = torch.cholesky_solve(H_GE, L_GG)
            A_inv_gG = torch.cholesky_solve(g_G.unsqueeze(-1), L_GG).squeeze(-1)
        else:
            H_GG_reg = torch.zeros((0, 0), dtype=torch.float64, device=dev)
            L_GG = None
            A_inv_GE = torch.zeros((0, d_e), dtype=torch.float64, device=dev)
            A_inv_gG = torch.zeros((0,), dtype=torch.float64, device=dev)

        # 5. Schur 补降维至 d_e 维弹性严格凸 QP + 可微 KKT 求解
        tr_e = torch.clamp(torch.trace(H_EE) / max(d_e, 1), min=1e-12)
        Q_E = 0.5 * (H_EE + H_EE.T) - H_GE.T @ A_inv_GE + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)
        Q_E = 0.5 * (Q_E + Q_E.T)
        c_E = g_E - H_GE.T @ A_inv_gG

        theta_E = solve_nnls_qp_diff(Q_E, c_E)
        gamma_G = A_inv_gG - A_inv_GE @ theta_E if r_g > 0 else torch.zeros((0,), dtype=torch.float64, device=dev)

        # 6. REML 剖面在线方差定标（及探测步 Harville-MacKay REML Evidence 校准因子 kappa）
        res_fit_flat = y_flat - (G_flat @ gamma_G if r_g > 0 else 0.0) - E_flat @ theta_E
        Vc_res_flat = Vc_GEy[:, -1] - (Vc_GEy[:, :r_g] @ gamma_G if r_g > 0 else 0.0) - Vc_GEy[:, r_g : r_g + d_e] @ theta_E

        if has_op_jnt:
            assert Psi_flat is not None and U_J is not None and L_J is not None and U_J_bd is not None
            assert Phi_J_qry_left is not None
            z_J_hat = torch.cholesky_solve((Psi_flat.T @ Vc_res_flat).unsqueeze(-1), L_J).squeeze(-1)
            Vtot_res_flat = Vc_res_flat - U_J @ z_J_hat
        else:
            z_J_hat = None
            Vtot_res_flat = Vc_res_flat

        quad = torch.dot(res_fit_flat, Vtot_res_flat).clamp_min(1e-12)

        if probe_kappa_only:
            # 精确分解总二次型 quad = q_sig + q_noise，并计算随机场有效自由度 df_sig 与噪声有效自由度 df_noise
            v_bd = Vtot_res_flat.view(b, d_obs)
            lv = v_bd @ L_e_ch
            q_noise = torch.sum((1.0 / w_obs)[:, None] * (lv ** 2)).clamp_min(1e-12)
            q_sig = (quad - q_noise).clamp_min(1e-12)

            eye_u_b = eye_u.unsqueeze(0).expand(d_obs, u_cnt, u_cnt)
            L_B_inv = torch.linalg.solve_triangular(L_B, eye_u_b, upper=False)
            tr_D_Vc = float((b - u_cnt) * d_obs) + torch.sum(L_B_inv ** 2)
            if has_op_jnt:
                assert U_J_bd is not None and L_J is not None
                d_j = U_J_bd.shape[-1]
                lu_j = torch.einsum("cd,bdk->bck", L_e_ch.T, U_J_bd) * torch.rsqrt(w_obs)[:, None, None]
                M_j = torch.linalg.solve_triangular(L_J, lu_j.reshape(b * d_obs, d_j).T, upper=False)
                tr_D_Vtot = (tr_D_Vc - torch.sum(M_j ** 2)).clamp(min=1.0, max=float(b * d_obs - 1))
            else:
                tr_D_Vtot = tr_D_Vc.clamp(min=1.0, max=float(b * d_obs - 1))

            n_eff = float(max(b * d_obs - well_rank, 2))
            df_noise = torch.clamp(tr_D_Vtot * (n_eff / float(b * d_obs)), min=1.0, max=n_eff - 1.0)
            df_sig = (n_eff - df_noise).clamp_min(1.0)
            kappa_raw = (q_sig / df_sig) / (q_noise / df_noise)
            return {"kappa_reml": kappa_raw}

        nu_eff = float(max(b * d_obs - well_rank - min(d_e, b), 1))
        sigma2_reml = quad / nu_eff

        # 笛卡尔分量精确 Kriging 均值（因 V_cart^{-1}(res_fit - Psi_J z_J_hat) == V_tot^{-1} res_fit 恒等成立！）
        r_cart_cfg = apply_K_cart_qry_from_vcinv(Vtot_res_flat.view(b, d_obs, 1)).squeeze(-1)  # (M_cfg, d_obs)

        # 笛卡尔分量条件 Kriging 方差（给定关节残差后的条件方差）
        rhs_k = (K_qs * sqrt_wu[None, :]).T.unsqueeze(0).expand(d_obs, u_cnt, m_cfg)
        sol_k = torch.linalg.solve_triangular(L_B, rhs_k, upper=False)
        red_k = torch.sum(sol_k ** 2, dim=1)
        var_r_white = torch.clamp(eta_c[:, None] * (k_qq_diag[None, :] - eta_c[:, None] * red_k), min=1e-6)
        tot_white_var = (var_r_white + 1.0).T  # (M_cfg, d_obs)
        cov_krig_cfg = torch.einsum("ac,mc,bc->mab", C_w_inv, tot_white_var, C_w_inv) * sigma2_reml

        # 伴随推前关节算子核精确后验均值与条件交叉协方差（完整 6D 左坐标卡）
        r_jnt_op_left = None
        cov_jnt_op_left = None
        if has_op_jnt:
            assert z_J_hat is not None and U_J_bd is not None and L_J is not None
            assert Phi_J_qry_left is not None
            d_j = z_J_hat.shape[0]
            r_jnt_op_left = torch.einsum("cdk,k->cd", Phi_J_qry_left, z_J_hat)  # (M_cfg, 6)
            # 精确交叉项扣除：Phi_J_eff = Phi_J_qry - T(K_cart(q_*, S) V_cart^{-1} Psi_J)
            kc_psi_tcp = apply_K_cart_qry_from_vcinv(U_J_bd)  # (M_cfg, d_obs, D_J)
            kc_psi_tcp6 = torch.zeros((m_cfg, 6, d_j), dtype=torch.float64, device=dev)
            kc_psi_tcp6[:, :d_obs, :] = kc_psi_tcp
            if psi_in_native_domain:
                kc_psi_target = kc_psi_tcp6
            else:
                assert p_nom_qry_u_m is not None
                inv_d6 = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float64, device=dev)
                p_exp = p_nom_qry_u_m.unsqueeze(-1).expand(m_cfg, 3, d_j)
                kc_dp = kc_psi_tcp6[:, :3, :] + torch.cross(p_exp, kc_psi_tcp6[:, 3:, :], dim=1)
                kc_psi_target = torch.cat((kc_dp, kc_psi_tcp6[:, 3:, :]), dim=1) * inv_d6[None, :, None]
            phi_j_eff = Phi_J_qry_left - kc_psi_target  # (M_cfg, 6, D_J)
            rhs_j = phi_j_eff.reshape(m_cfg * 6, d_j).T  # (D_J, M_cfg * 6)
            w_q = torch.linalg.solve_triangular(L_J, rhs_j, upper=False).view(d_j, m_cfg, 6)
            cov_jnt_op_left = sigma2_reml * torch.einsum("kmc,kmd->mcd", w_q, w_q)
            if delta_nyst_qry_left is not None:
                cov_jnt_op_left = cov_jnt_op_left + sigma2_reml * delta_nyst_qry_left

        # 精确计算 Universal Kriging 趋势交叉抵消项：K_tot(*, S) V_tot^{-1} X_GE（(M_cfg, 6, r_g + d_e)）
        d_tot = r_g + d_e
        Vtot_GE_flat = torch.cat((VG_flat, VE_flat), dim=-1)  # (b*d_obs, d_tot)
        kc_x_obs = apply_K_cart_qry_from_vcinv(Vtot_GE_flat.view(b, d_obs, d_tot))  # (M_cfg, d_obs, d_tot)
        kc_x_6 = torch.zeros((m_cfg, 6, d_tot), dtype=torch.float64, device=dev)
        kc_x_6[:, :d_obs, :] = kc_x_obs
        if psi_in_native_domain:
            k_tot_vinv_x_left = kc_x_6
        else:
            assert p_nom_qry_u_m is not None
            inv_d6_x = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float64, device=dev)
            p_exp_x = p_nom_qry_u_m.unsqueeze(-1).expand(m_cfg, 3, d_tot)
            kx_dp = kc_x_6[:, :3, :] + torch.cross(p_exp_x, kc_x_6[:, 3:, :], dim=1)
            k_tot_vinv_x_left = torch.cat((kx_dp, kc_x_6[:, 3:, :]), dim=1) * inv_d6_x[None, :, None]
        if has_op_jnt:
            assert Psi_flat is not None and Phi_J_qry_left is not None
            psi_vtot_x = Psi_flat.T @ Vtot_GE_flat  # (D_J, d_tot)
            k_tot_vinv_x_left = k_tot_vinv_x_left + torch.einsum("mdk,kp->mdp", Phi_J_qry_left, psi_vtot_x)

        # 联合参数外包络逆信息矩阵 Sigma_GE_outer（Laplace 外包络，配合精确趋势交叉抵消项消除百倍方差虚胖）
        H_tot = torch.zeros((d_tot, d_tot), dtype=torch.float64, device=dev)
        if r_g > 0:
            H_tot[:r_g, :r_g] = H_GG_reg
            H_tot[:r_g, r_g:] = H_GE
            H_tot[r_g:, :r_g] = H_GE.T
        H_tot[r_g:, r_g:] = 0.5 * (H_EE + H_EE.T) + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)
        L_tot = safe_cholesky(H_tot)
        Sigma_GE_outer = sigma2_reml * torch.cholesky_inverse(L_tot)

        return {
            "gamma_G": gamma_G,
            "theta_E": theta_E,
            "r_mean_cfg": r_cart_cfg,
            "cov_krig_cfg": cov_krig_cfg,
            "r_jnt_op_left": r_jnt_op_left,
            "cov_jnt_op_left": cov_jnt_op_left,
            "K_tot_Vinv_X_left": k_tot_vinv_x_left,
            "Sigma_GE_outer": Sigma_GE_outer,
            "sigma2_reml": sigma2_reml,
            "eta_r": eta_r,
        }

    @staticmethod
    def solve_domain(
        *,
        y_obs: torch.Tensor,          # (b, d_obs)
        X_G: torch.Tensor,            # (b, d_obs, r_g)
        X_E: torch.Tensor,            # (b, d_obs, d_e)
        well_rank: int,
        w_obs: torch.Tensor,          # (b,) 逐观测点可靠性权重 (>0)
        u_inv: torch.Tensor,          # (b,) long in [0..U-1]
        u_cnt: int,
        K_ss: torch.Tensor,           # (U, U)
        K_qs: torch.Tensor,           # (M_cfg, U)
        k_qq_diag: torch.Tensor,      # (M_cfg,)
        eta_r: torch.Tensor,          # 标量 > 0
        L_e_ch: torch.Tensor,         # (d_obs, d_obs) 噪声通道下三角 Cholesky 因子
        Q_ch: torch.Tensor,           # (d_obs, d_obs) 正交特征旋转（Cayley 参数化，零 eigh 退化）
        eig_ch: torch.Tensor,         # (d_obs,) 相对信噪比特征值 > 0
        lam_g2: torch.Tensor,         # 标量 > 0（仅作用于 Zone 2）
        lam_e: torch.Tensor,          # 标量 > 0
        Psi_J: torch.Tensor | None = None,          # (b, d_obs, D_J) 伴随推前关节深度核/谱算子基
        Phi_J_qry_left: torch.Tensor | None = None, # (M_cfg, 6, D_J) 查询构型 6D 左坐标卡（或原生域）推前基
        p_nom_qry_u_m: torch.Tensor | None = None,  # (M_cfg, 3) 唯一查询名义位置（用于精准交叉协方差扣除）
        delta_nyst_qry_left: torch.Tensor | None = None,  # (M_cfg, 6, 6) Nyström 诱导先验方差补全项
        psi_in_native_domain: bool = False,         # 若 True，表示 Phi_J_qry_left 与观测同处原生 6D 关节域，无需 TCP->左卡变换
        use_reml_snr_calibration: bool = True,      # 是否启用 Harville-MacKay 一步在线 REML Evidence SNR 校准
    ) -> dict[str, torch.Tensor | None]:
        b, d_obs = y_obs.shape
        eta_eff = eta_r
        psi_eff = Psi_J
        phi_eff = Phi_J_qry_left
        delta_eff = delta_nyst_qry_left

        # 当支持集观测自由度充足（>= well_rank + 12）时，执行一步零梯度 Harville-MacKay REML Evidence 探测，
        # 自动根据现场实测支持集的信号/噪声二次型与有效自由度校准全局总信噪比（严格 0-齐次、零泄漏）
        if use_reml_snr_calibration and (b * d_obs >= well_rank + 12):
            with torch.no_grad():
                probe = _SpectralKroneckerREMLBlock._solve_domain_core(
                    y_obs=y_obs,
                    X_G=X_G,
                    X_E=X_E,
                    well_rank=well_rank,
                    w_obs=w_obs,
                    u_inv=u_inv,
                    u_cnt=u_cnt,
                    K_ss=K_ss,
                    K_qs=K_qs,
                    k_qq_diag=k_qq_diag,
                    eta_r=eta_r,
                    L_e_ch=L_e_ch,
                    Q_ch=Q_ch,
                    eig_ch=eig_ch,
                    lam_g2=lam_g2,
                    lam_e=lam_e,
                    Psi_J=Psi_J,
                    Phi_J_qry_left=Phi_J_qry_left,
                    p_nom_qry_u_m=p_nom_qry_u_m,
                    delta_nyst_qry_left=delta_nyst_qry_left,
                    psi_in_native_domain=psi_in_native_domain,
                    probe_kappa_only=True,
                )
                kappa = torch.clamp(probe["kappa_reml"], min=0.10, max=3.0)
                sqrt_kappa = torch.sqrt(kappa)
            eta_eff = eta_r * kappa
            if Psi_J is not None:
                psi_eff = Psi_J * sqrt_kappa
            if Phi_J_qry_left is not None:
                phi_eff = Phi_J_qry_left * sqrt_kappa
            if delta_nyst_qry_left is not None:
                delta_eff = delta_nyst_qry_left * kappa

        return _SpectralKroneckerREMLBlock._solve_domain_core(
            y_obs=y_obs,
            X_G=X_G,
            X_E=X_E,
            well_rank=well_rank,
            w_obs=w_obs,
            u_inv=u_inv,
            u_cnt=u_cnt,
            K_ss=K_ss,
            K_qs=K_qs,
            k_qq_diag=k_qq_diag,
            eta_r=eta_eff,
            L_e_ch=L_e_ch,
            Q_ch=Q_ch,
            eig_ch=eig_ch,
            lam_g2=lam_g2,
            lam_e=lam_e,
            Psi_J=psi_eff,
            Phi_J_qry_left=phi_eff,
            p_nom_qry_u_m=p_nom_qry_u_m,
            delta_nyst_qry_left=delta_eff,
            psi_in_native_domain=psi_in_native_domain,
            probe_kappa_only=False,
        )


class ECNREMLModelV11(V11ModelBase):
    """路线 1：算子值伴随推前多粗糙度深度核误差对照神经 REML 混合效应反演网络（`EC-NREML`）。

    - 最终验证胜出冠军预设见 `CHAMPION_EC_NREML_V4_KWARGS`（`EC-NREML v4-Het`：`d_model=80, d_emb=24,
      n_gat_layers=2, n_film_layers=3, min_ell=0.06, max_nyst_landmarks=160, use_heteroscedastic_noise=True`，
      `302,031` 参数；经 20 轮肘部收敛验证、6 项严格单因素消融与 3 随机种子配对检验选定，
      全量 2,120 Validation 3 种子均值 `-0.0018 ± 0.0044`、最佳冠军检查点 `-0.0068`）；
    - `__init__` 保持原有默认参数（`d_model=64, d_emb=16, max_nyst_landmarks=80, use_heteroscedastic_noise=False`）
      及 `self.noise_net` 构造，以确保对 Round 1–3 全部历史检查点 `strict=True` 100% 向后兼容。
    """

    route_name: str = "ec_nreml"

    def __init__(
        self,
        d_model: int = 64,
        d_emb: int = 16,
        n_gat_layers: int = 2,
        n_film_layers: int = 3,
        min_ell: float = 0.12,
        max_nyst_landmarks: int = 80,
        use_adjoint_operator_kernel: bool = True,
        use_full_spectral_boost: bool = True,
        use_multi_roughness_h34: bool = True,
        use_dkl_branch: bool = True,
        use_heteroscedastic_noise: bool = False,
        use_reml_snr_calibration: bool = True,
    ) -> None:
        super().__init__()
        self.max_nyst_landmarks = int(max_nyst_landmarks)
        self.use_adjoint_operator_kernel = bool(use_adjoint_operator_kernel)
        self.use_full_spectral_boost = bool(use_full_spectral_boost)
        self.use_multi_roughness_h34 = bool(use_multi_roughness_h34)
        self.use_dkl_branch = bool(use_dkl_branch)
        self.use_heteroscedastic_noise = bool(use_heteroscedastic_noise)
        self.use_reml_snr_calibration = bool(use_reml_snr_calibration)
        self.variogram_gat = _SparseVariogramGAT(d_model=d_model, n_heads=4, n_layers=n_gat_layers)
        self.deep_kernel_net = _FiLMDeepKernelNet(
            d_ctx=d_model, d_hid=d_model, d_emb=d_emb, n_film_layers=n_film_layers, min_ell=min_ell
        )
        self.noise_net = _HeteroscedasticNoiseNet(d_ctx=d_model, d_hid=d_model)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.variogram_gat, self.deep_kernel_net, self.noise_net)

    @staticmethod
    def _select_fps_indices_torch(pair_dist: torch.Tensor, max_m: int) -> torch.Tensor:
        """基于公共混合拓扑距离矩阵执行确定性最远点采样（零参数、0-齐次、可复现）。"""
        u = pair_dist.shape[0]
        if u <= max_m:
            return torch.arange(u, dtype=torch.long, device=pair_dist.device)
        with torch.no_grad():
            start = int(torch.argmin(torch.mean(pair_dist, dim=-1)).item())
            chosen = [start]
            min_d = pair_dist[start].clone()
            for _ in range(1, max_m):
                nxt = int(torch.argmax(min_d).item())
                chosen.append(nxt)
                min_d = torch.minimum(min_d, pair_dist[nxt])
            return torch.tensor(chosen, dtype=torch.long, device=pair_dist.device)

    def _build_adjoint_joint_operator_basis(
        self,
        *,
        gr: GRDiagTensors,
        phys,
        K_ss_j: torch.Tensor,         # (U, U)
        K_qs_j: torch.Tensor,         # (M_cfg, U)
        k_qq_j: torch.Tensor,         # (M_cfg,)
        Q_ch_jnt: torch.Tensor,       # (6, 6)
        eig_ch_jnt: torch.Tensor,     # (6,)
        eta_op_jnt: torch.Tensor,     # 标量 > 0
        eta_spec_band: torch.Tensor,  # (6, 5) > 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """构造伴随推前算子值深度核基 Psi_J (b, d_obs, D_J)、Phi_J_qry_left (M_cfg, 6, D_J) 与 Nyström 方差补全项。"""
        dev = K_ss_j.device
        b, m_cfg = phys.b, phys.m_cfg
        A_tcp_sup, _ = build_adjoint_tcp_mrad_torch(phys)  # (b, d_obs, 6)
        d_obs = A_tcp_sup.shape[1]
        A_qry_left = 1e-3 * phys.A_adj_qry_u               # (M_cfg, 6, 6)

        # 1) 高分辨率混合拓扑 FPS 诱导地标（默认最高 80 点）Nyström-Cholesky 深度核特征图
        if self.max_nyst_landmarks == gr.lm_indices.shape[0] or phys.u_cnt <= gr.lm_indices.shape[0]:
            lm_idx = gr.lm_indices
        else:
            lm_idx = self._select_fps_indices_torch(gr.pair_hybrid_dist, self.max_nyst_landmarks)
        m_ind = lm_idx.shape[0]
        K_mm = K_ss_j.index_select(0, lm_idx).index_select(1, lm_idx)
        K_mm = 0.5 * (K_mm + K_mm.T) + 1e-4 * torch.eye(m_ind, dtype=torch.float64, device=dev)
        L_mm = safe_cholesky(K_mm)
        K_ms = K_ss_j.index_select(0, lm_idx)              # (M_ind, U)
        K_mq = K_qs_j.index_select(1, lm_idx).T            # (M_ind, M_cfg)
        F_sup = torch.linalg.solve_triangular(L_mm, K_ms, upper=False).T  # (U, M_ind)
        F_qry = torch.linalg.solve_triangular(L_mm, K_mq, upper=False).T  # (M_cfg, M_ind)

        # 完整 6×6 跨关节深度核信号平方根因子 L_sig_j = Q_ch_jnt @ diag(sqrt(eta_op_jnt * eig_ch_jnt))
        sqrt_sig = torch.sqrt(torch.clamp(eta_op_jnt * eig_ch_jnt, min=1e-8))
        L_sig_j = Q_ch_jnt * sqrt_sig[None, :]             # (6, 6)
        B_sup = A_tcp_sup @ L_sig_j                        # (b, d_obs, 6)
        B_qry = A_qry_left @ L_sig_j                       # (M_cfg, 6, 6)

        F_sup_b = F_sup[phys.sup_unique_inv]               # (b, M_ind)
        Psi_nyst = (F_sup_b[:, None, :, None] * B_sup[:, :, None, :]).reshape(b, d_obs, m_ind * 6)
        Phi_nyst = (F_qry[:, None, :, None] * B_qry[:, :, None, :]).reshape(m_cfg, 6, m_ind * 6)

        # Nyström 先验方差补全项：max(k_qq - ||F_qry||^2, 0) * B_qry B_qry^T，彻底消除诱导稀疏区方差低估
        rem_var = torch.clamp(k_qq_j - torch.sum(F_qry ** 2, dim=-1), min=0.0)  # (M_cfg,)
        delta_nyst = rem_var[:, None, None] * (B_qry @ B_qry.transpose(-1, -2))  # (M_cfg, 6, 6)

        # 2) 66 维精确 1D 混合拓扑物理谱先验（Legendre P1..P3 + 2*pi 1x..4x 圆周谐波）
        # 当某频带被消融开关置零（eta == 0）时，用激活掩码精确归零且规避 sqrt(0) 反向梯度 NaN
        rep_counts = torch.tensor([3, 2, 2, 2, 2], dtype=torch.long, device=dev)
        eta_rep = torch.repeat_interleave(eta_spec_band, rep_counts, dim=1)  # (6, 11)
        active_spec = (eta_rep > 0.0).to(dtype=torch.float64)
        sqrt_spec = active_spec * torch.sqrt(torch.clamp(eta_rep, min=1e-12))  # (6, 11)
        spec_sup_b = gr.spec_1d_sup_u.to(dtype=torch.float64)[phys.sup_unique_inv] * sqrt_spec[None, :, :]  # (b, 6, 11)
        spec_qry_u = gr.spec_1d_qry_u.to(dtype=torch.float64) * sqrt_spec[None, :, :]                        # (M_cfg, 6, 11)

        Psi_spec = (A_tcp_sup[:, :, :, None] * spec_sup_b[:, None, :, :]).reshape(b, d_obs, 66)
        Phi_spec = (A_qry_left[:, :, :, None] * spec_qry_u[:, None, :, :]).reshape(m_cfg, 6, 66)

        Psi_J = torch.cat((Psi_nyst, Psi_spec), dim=-1)    # (b, d_obs, 6*M_ind + 66)
        Phi_J = torch.cat((Phi_nyst, Phi_spec), dim=-1)    # (M_cfg, 6, 6*M_ind + 66)
        return Psi_J, Phi_J, delta_nyst

    def forward_episode(self, ep: PreparedEpisodeV11) -> ModelForwardOutputV11:
        gr, eb, phys = ep.gr, ep.eb, ep.phys
        dev = phys.y_work_norm.device

        # 层 4：深度神经网络仅从无量纲诊断包推断非平稳核、通道相关与异方差权重
        task_ctx, _ = self.variogram_gat(gr, eb)
        hp = self.deep_kernel_net(gr, task_ctx)
        # 严格单因素核与谱分量消融掩码：
        # - 复合核：[Mat52, Mat32, DKL, H1, H2, H34]
        # - 显式谱先验 Psi_spec：[Legendre P1..P3, 1x, 2x, 3x, 4x]（A3 开关同步严格清零 3x/4x 通道，彻底堵死泄漏！）
        if (not self.use_dkl_branch) or (not self.use_multi_roughness_h34):
            ker_mask = torch.tensor(
                [
                    1.0,
                    1.0 if self.use_multi_roughness_h34 else 0.0,
                    1.0 if self.use_dkl_branch else 0.0,
                    1.0,
                    1.0,
                    1.0 if self.use_multi_roughness_h34 else 0.0,
                ],
                dtype=torch.float64,
                device=dev,
            )
            w_e = hp["w_ker_end"] * ker_mask
            hp["w_ker_end"] = w_e / w_e.sum().clamp_min(1e-6)
            w_j = hp["w_ker_jnt"] * ker_mask
            hp["w_ker_jnt"] = w_j / w_j.sum().clamp_min(1e-6)
        if not self.use_multi_roughness_h34:
            spec_mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float64, device=dev)
            hp["eta_spec_band"] = hp["eta_spec_band"] * spec_mask[None, :]
        if self.use_heteroscedastic_noise:
            w_end, w_jnt, zt_mult = self.noise_net(gr, eb, task_ctx)
        else:
            w_end = torch.ones((phys.b,), dtype=torch.float64, device=dev)
            w_jnt = torch.ones((phys.b,), dtype=torch.float64, device=dev)
            zt_mult = torch.ones((phys.m_cond,), dtype=torch.float64, device=dev)

        # ------------------------------------------------------------------
        # 1. 末端域（单通道：算子值伴随推前关节深度核 + 笛卡尔深度核联合 REML；双编码器：伴随差分末端域）
        # ------------------------------------------------------------------
        d_obs, y_tcp, xg_tcp, xe_tcp, _ = build_tcp_obs_system(phys)
        K_ss_e, K_qs_e, k_qq_e = _build_composite_kernel_blocks(
            gr, hp["phi_sup"], hp["phi_qry"], hp["ell_end"], hp["ell_dkl_end"], hp["w_ker_end"]
        )
        K_ss_j, K_qs_j, k_qq_j = _build_composite_kernel_blocks(
            gr, hp["phi_sup"], hp["phi_qry"], hp["ell_jnt"], hp["ell_dkl_jnt"], hp["w_ker_jnt"]
        )

        # 双编码器 full 视图使用独立末端 SNR 头（彻底移除旧版 max=1.5 硬截断与跨视图梯度污染）
        eta_end_eff = hp["eta_r_end_dual"] if phys.has_dual_encoder else hp["eta_r_end"]
        if d_obs == 6:
            L_e_end = hp["L_e_end"]
            Q_ch_end = hp["Q_ch_end"]
            eig_ch_end = hp["eig_ch_end"]
        else:
            # 3D 单靶球视图：对噪声 Cholesky 与信号特征值执行严格迹=3.0 重归一化，并采用无跳变 3D Cayley 正交阵
            L_e_raw3 = hp["L_e_end"][:3, :3]
            L_e_end = L_e_raw3 * torch.sqrt(3.0 / torch.sum(L_e_raw3 ** 2).clamp_min(1e-6))
            Q_ch_end = hp["Q_ch_end_3d"]
            eig_raw3 = hp["eig_ch_end"][:3]
            eig_ch_end = eig_raw3 * (3.0 / eig_raw3.sum().clamp_min(1e-6))

        Psi_J = None
        Phi_J_qry_left = None
        delta_nyst_left = None
        if (not phys.has_dual_encoder) and self.use_adjoint_operator_kernel:
            Psi_J, Phi_J_qry_left, delta_nyst_left = self._build_adjoint_joint_operator_basis(
                gr=gr,
                phys=phys,
                K_ss_j=K_ss_j,
                K_qs_j=K_qs_j,
                k_qq_j=k_qq_j,
                Q_ch_jnt=hp["Q_ch_jnt"],
                eig_ch_jnt=hp["eig_ch_jnt"],
                eta_op_jnt=hp["eta_op_jnt"],
                eta_spec_band=hp["eta_spec_band"],
            )

        sol_end = _SpectralKroneckerREMLBlock.solve_domain(
            y_obs=y_tcp,
            X_G=xg_tcp,
            X_E=xe_tcp,
            well_rank=phys.well_rank,
            w_obs=w_end,
            u_inv=phys.sup_unique_inv,
            u_cnt=phys.u_cnt,
            K_ss=K_ss_e,
            K_qs=K_qs_e,
            k_qq_diag=k_qq_e,
            eta_r=eta_end_eff,
            L_e_ch=L_e_end,
            Q_ch=Q_ch_end,
            eig_ch=eig_ch_end,
            lam_g2=hp["lam_g2"],
            lam_e=hp["lam_e"],
            Psi_J=Psi_J,
            Phi_J_qry_left=Phi_J_qry_left,
            p_nom_qry_u_m=phys.p_nom_qry_u_m,
            delta_nyst_qry_left=delta_nyst_left,
            use_reml_snr_calibration=self.use_reml_snr_calibration,
        )

        # 构造查询点 TCP 中心 6D 笛卡尔残差均值与 6×6 协方差，并合成伴随推前关节残差均值与条件协方差
        m_cfg, m_cond = phys.m_cfg, phys.m_cond
        if d_obs == 6:
            r_end_tcp = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = sol_end["cov_krig_cfg"]
        else:
            r_end_tcp = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
            r_end_tcp[:, :3] = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = torch.zeros((m_cfg, 6, 6), dtype=torch.float64, device=dev)
            cov_krig_tcp6[:, :3, :3] = sol_end["cov_krig_cfg"]
            sigma_r_full = (hp["L_e_end"] @ hp["Q_ch_end"]) @ (hp["eig_ch_end"][:, None] * (hp["L_e_end"] @ hp["Q_ch_end"]).T)
            rot_floor = sol_end["sigma2_reml"] * (hp["sigma_e_ch"][3:, 3:] + sol_end["eta_r"] * sigma_r_full[3:, 3:])
            cov_krig_tcp6[:, 3:, 3:] = rot_floor.unsqueeze(0)

        r_end_left = tcp_bal_to_left_phys_torch(r_end_tcp, phys.p_nom_qry_u_m)
        cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(cov_krig_tcp6, phys.p_nom_qry_u_m)
        if sol_end["r_jnt_op_left"] is not None:
            r_end_left = r_end_left + sol_end["r_jnt_op_left"]
        if sol_end["cov_jnt_op_left"] is not None:
            cov_krig_left = cov_krig_left + sol_end["cov_jnt_op_left"]
        cov_krig_cond = cov_krig_left[phys.query_indices]

        # 精确 Universal Kriging 有效趋势矩阵前推外包络认知协方差：(F_* - K_{*S} V^{-1} X) Sigma_GE (F_* - K_{*S} V^{-1} X)^T
        Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
        Phi_GE_eff = Phi_GE_qry - sol_end["K_tot_Vinv_X_left"][phys.query_indices]
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_eff, sol_end["Sigma_GE_outer"], Phi_GE_eff)
        cov_end_cond = cov_krig_cond + cov_epi_end

        # ------------------------------------------------------------------
        # 2. 双编码器关节域（仅 full 视图启用，无雅可比病态直解）
        # ------------------------------------------------------------------
        dq0_jnt_mrad = None
        theta_e_jnt = None
        r_jnt_cfg_mrad = None
        cov_jnt_cond_mrad2 = None
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None
            assert phys.tau_drv_bal_sup is not None and phys.tanh_drv_bal_sup is not None
            assert phys.Phi_E_jnt_bal_qry is not None
            b = phys.b
            X_G_jnt = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0).expand(b, 6, 6)
            X_E_jnt = torch.zeros((b, 6, 12), dtype=torch.float64, device=dev)
            j_idx = torch.arange(6, device=dev)
            X_E_jnt[:, j_idx, j_idx] = phys.tau_drv_bal_sup
            X_E_jnt[:, j_idx, 6 + j_idx] = phys.tanh_drv_bal_sup

            # full 视图同样注入 66D 逐轴混合拓扑物理谱先验（Legendre P1..P3 + 1x..4x 谐波），与全秩多粗糙度 GP 精确 Woodbury 联合！
            Psi_spec_j = None
            Phi_spec_j = None
            if self.use_full_spectral_boost:
                rep_counts = torch.tensor([3, 2, 2, 2, 2], dtype=torch.long, device=dev)
                eta_rep_j = torch.repeat_interleave(hp["eta_spec_band"], rep_counts, dim=1)
                active_sp_j = (eta_rep_j > 0.0).to(dtype=torch.float64)
                sqrt_sp = active_sp_j * torch.sqrt(torch.clamp(eta_rep_j, min=1e-12))
                sp_sup = gr.spec_1d_sup_u.to(dtype=torch.float64)[phys.sup_unique_inv] * sqrt_sp[None, :, :]  # (b, 6, 11)
                sp_qry = gr.spec_1d_qry_u.to(dtype=torch.float64) * sqrt_sp[None, :, :]                       # (M_cfg, 6, 11)
                Psi_spec_j = torch.zeros((b, 6, 66), dtype=torch.float64, device=dev)
                Phi_spec_j = torch.zeros((m_cfg, 6, 66), dtype=torch.float64, device=dev)
                for j in range(6):
                    Psi_spec_j[:, j, j * 11 : (j + 1) * 11] = sp_sup[:, j, :]
                    Phi_spec_j[:, j, j * 11 : (j + 1) * 11] = sp_qry[:, j, :]

            sol_jnt = _SpectralKroneckerREMLBlock.solve_domain(
                y_obs=phys.dq_enc_work_norm,
                X_G=X_G_jnt,
                X_E=X_E_jnt,
                well_rank=6,
                w_obs=w_jnt,
                u_inv=phys.sup_unique_inv,
                u_cnt=phys.u_cnt,
                K_ss=K_ss_j,
                K_qs=K_qs_j,
                k_qq_diag=k_qq_j,
                eta_r=hp["eta_r_jnt"],
                L_e_ch=hp["L_e_jnt"],
                Q_ch=hp["Q_ch_jnt"],
                eig_ch=hp["eig_ch_jnt"],
                lam_g2=hp["lam_g2"],
                lam_e=hp["lam_e_jnt"],
                Psi_J=Psi_spec_j,
                Phi_J_qry_left=Phi_spec_j,
                psi_in_native_domain=True,
                use_reml_snr_calibration=self.use_reml_snr_calibration,
            )
            dq0_jnt_mrad = sol_jnt["gamma_G"]
            theta_e_jnt = sol_jnt["theta_E"]
            r_jnt_cfg_mrad = sol_jnt["r_mean_cfg"]
            if sol_jnt["r_jnt_op_left"] is not None:
                r_jnt_cfg_mrad = r_jnt_cfg_mrad + sol_jnt["r_jnt_op_left"]
            # 精确 Universal Kriging 趋势交叉抵消项推前至左坐标卡（关节域 18×18 联合参数外包络）
            Phi_GE_jnt_qry = torch.cat((1e-3 * phys.A_adj_qry, phys.Phi_E_jnt_bal_qry), dim=-1)  # (M_cond, 6, 18)
            k_jnt_push = torch.einsum(
                "mab,mbk->mak",
                1e-3 * phys.A_adj_qry,
                sol_jnt["K_tot_Vinv_X_left"][phys.query_indices],
            )
            Phi_GE_jnt_eff = Phi_GE_jnt_qry - k_jnt_push
            cov_epi_jnt_left = torch.einsum("mab,bc,mdc->mad", Phi_GE_jnt_eff, sol_jnt["Sigma_GE_outer"], Phi_GE_jnt_eff)
            cov_end_cond = cov_end_cond + cov_epi_jnt_left
            cov_jnt_cfg_mrad2 = sol_jnt["cov_krig_cfg"]
            if sol_jnt["cov_jnt_op_left"] is not None:
                cov_jnt_cfg_mrad2 = cov_jnt_cfg_mrad2 + sol_jnt["cov_jnt_op_left"]
            cov_jnt_cond_mrad2 = cov_jnt_cfg_mrad2[phys.query_indices]

        return restore_from_quotient_v11(
            phys,
            gamma_g_end=sol_end["gamma_G"],
            theta_e_end=sol_end["theta_E"],
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            dq0_jnt_mrad=dq0_jnt_mrad,
            theta_e_jnt=theta_e_jnt,
            r_jnt_cfg_mrad=r_jnt_cfg_mrad,
            cov_jnt_cond_mrad2=cov_jnt_cond_mrad2,
            zero_torque_cov_mult=zt_mult,
        )


# V11 最终验证胜出冠军预设（经 20 轮肘部法收敛验证、严格单因素消融与 3 随机种子配对检验选定）：
# 算子值伴随推前多粗糙度深度核异方差 REML（M_ind=160, d_model=80, d_emb=24, min_ell=0.06, Het）
# 注意：ECNREMLModelV11.__init__ 保持原有默认参数以 100% 向后兼容 Round 1–3 历史检查点加载。
CHAMPION_EC_NREML_V4_KWARGS: dict[str, Any] = {
    "d_model": 80,
    "d_emb": 24,
    "n_gat_layers": 2,
    "n_film_layers": 3,
    "min_ell": 0.06,
    "max_nyst_landmarks": 160,
    "use_adjoint_operator_kernel": True,
    "use_full_spectral_boost": True,
    "use_dkl_branch": True,
    "use_multi_roughness_h34": True,
    "use_heteroscedastic_noise": True,
    "use_reml_snr_calibration": True,
}

CHAMPION_EC_NREML_V4_TRAIN_CONFIG: dict[str, Any] = {
    "epochs": 16,
    "episodes_per_epoch": 7420,
    "accum_steps": 20,
    "lr": 7.5e-4,
    "weight_decay": 2.5e-4,
    "grad_clip": 1.5,
    "warmup_ratio": 0.08,
    "min_lr_ratio": 0.02,
    "top_k_full_val": 2,
}


__all__ = [
    "CHAMPION_EC_NREML_V4_KWARGS",
    "CHAMPION_EC_NREML_V4_TRAIN_CONFIG",
    "ECNREMLModelV11",
]
