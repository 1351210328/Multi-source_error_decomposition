"""路线 5：JS-PNO — 混合拓扑关节空间伴随耦合谱-交互神经算子（~160K 参数）。

核心理论与文献谱系：
- Li et al. (2021, ICLR) Fourier Neural Operator (FNO) + Kovachki et al. (2023, JMLR) Neural Operators；
- Lu et al. (2021, Nature MI) DeepONet（Branch-Trunk 算子架构）；
- Kimeldorf & Wahba (1971) 混合谱正则化与自适应维纳滤波。

核心理论创新与工程亮点：
1. 双主干关节空间残差算子（彻底攻克纯 1D 可加基底 55% 跨关节逼近地板）：
   - 单轴物理谱主干（66 维）：有限位轴 Legendre P1..P3 + 全轴 2*pi 机械圆周 1x..4x 谐波，保证极少样本稳定性；
   - 6D 跨关节耦合 FiLM 神经算子主干（48 维，零查询负载）：3 层跨轴条件残差网络生成自适应 6D 耦合关节基，
     支持集列归一化保良态，完整表达跨关节 Matérn 非刚体场；
2. 2D 关节×频带谱注意分支网：在 6×5 频谱特征图上运行多头自注意力，输出单轴 6×5 与跨关节 48 模态维纳增益、
   主干 FiLM 调制向量、逐点可靠性权与严格正定惩罚的 18D 笛卡尔补余门控；
3. O(b D^2 + D^3) 线性预算扩展伴随反演 + 24D 可微 KKT QP，在 3D 视图下由逆信息矩阵诚实反映不可观姿态零空间认知方差。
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
    build_adjoint_tcp_mrad_torch,
    build_tcp_obs_system,
    left_bal_to_tcp_bal_torch,
    project_zone1_orth_mat,
    restore_from_quotient_v10,
    safe_cholesky,
    solve_nnls_qp_diff,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


class _SpectralContextBranchNet(nn.Module):
    """2D 关节×频带谱注意分支网（0-齐次），输出维纳滤波增益、主干上下文与异方差可靠性权。"""

    def __init__(self, d_model: int = 64, n_no_per_joint: int = 8, n_cart_modes: int = 3) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_no_total = 6 * n_no_per_joint
        self.n_cart_total = 6 * n_cart_modes

        self.joint_emb = nn.Parameter(torch.randn(6, 1, d_model) * 0.02)
        self.band_emb = nn.Parameter(torch.randn(1, 5, d_model) * 0.02)
        self.spec_in = nn.Linear(2, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spec_attn = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.band_gain_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

        # 全局融合：pooled_spec(64) + svd_G(42) + svd_E(18) + pa_GE(6) + load_exc(4) + budget_vis(5) + var_stats(4) = 143
        self.ctx_mlp = nn.Sequential(
            nn.Linear(d_model + 79, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # 48 跨关节模态增益 + 笛卡尔补余增益 + (lam_g2, lam_e, lam_e_jnt) + 高频方差基底乘子(2)
        # + 6 轴局部小波帧增益 + 2 维帧图平滑参数(bw, lap_w) = 62
        self.mode_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.n_no_total + 1 + 3 + 2 + 8),
        )
        # 逐点可靠性权与查询过零齿隙调制
        self.obs_weight_net = nn.Sequential(
            nn.Linear(22 + d_model, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        self.qry_zt_net = nn.Sequential(
            nn.Linear(6 + d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.obs_weight_net[-1].weight)
        nn.init.zeros_(self.obs_weight_net[-1].bias)
        nn.init.zeros_(self.qry_zt_net[-1].weight)
        nn.init.zeros_(self.qry_zt_net[-1].bias)

    def forward(self, gr_diag: GRDiagTensors, e_diag: EDiagTensors) -> dict[str, torch.Tensor]:
        # 2D 频谱特征图 (6, 5, 2) -> (1, 30, D)
        spec_2d = torch.stack((gr_diag.band_power_ratio, gr_diag.band_aliasing_cond), dim=-1)
        tok = self.spec_in(spec_2d) + self.joint_emb + self.band_emb
        tok_out = self.spec_attn(tok.reshape(1, 30, self.d_model)).reshape(6, 5, self.d_model)
        g_1d = torch.sigmoid(self.band_gain_head(tok_out).squeeze(-1) - 0.5)  # (6, 5) in (0, 1)

        # 汇总全局变差/重复性统计（无量纲标量）
        var_m = torch.log1p(torch.mean(gr_diag.pair_semivariogram).clamp_min(0.0))
        var_s = torch.log1p(torch.std(gr_diag.pair_semivariogram).clamp_min(0.0))
        rep_m = torch.mean(gr_diag.repeat_dispersion_norm)
        ac_m = torch.tanh(torch.mean(gr_diag.pair_autocorr))
        var_stats = torch.stack((var_m, var_s, rep_m, ac_m), dim=0)

        spec_pool = torch.mean(tok_out.reshape(30, self.d_model), dim=0)
        c_spec = self.ctx_mlp(
            torch.cat(
                (
                    spec_pool,
                    gr_diag.svd_G_norm,
                    e_diag.svd_E_norm,
                    e_diag.principal_angle_cos_GE,
                    e_diag.load_excitation_vec,
                    gr_diag.budget_visibility_vec,
                    var_stats,
                ),
                dim=0,
            )
        )

        m_out = self.mode_head(c_spec).to(dtype=torch.float64)
        g_no = torch.sigmoid(m_out[: self.n_no_total] - 0.8)  # (48,)
        g_cart = torch.sigmoid(m_out[self.n_no_total] - 1.5)  # 偏小初始值，避免补余项抢占主干
        lam_g2 = torch.exp(torch.clamp(m_out[self.n_no_total + 1] - 2.3, -7.0, 2.0))
        lam_e = torch.exp(torch.clamp(m_out[self.n_no_total + 2] - 2.3, -7.0, 2.0))
        lam_e_jnt = torch.exp(torch.clamp(m_out[self.n_no_total + 3] - 2.5, -7.0, 2.0))
        hf_mult_end = F.softplus(m_out[self.n_no_total + 4] + 0.5413) + 0.15
        hf_mult_jnt = F.softplus(m_out[self.n_no_total + 5] + 0.5413) + 0.15
        g_loc = torch.sigmoid(m_out[self.n_no_total + 6 : self.n_no_total + 12] - 0.3)  # (6,) 每轴局部帧维纳增益
        loc_bw = F.softplus(m_out[self.n_no_total + 12] - 0.3) + 0.15
        loc_lap_w = torch.exp(torch.clamp(m_out[self.n_no_total + 13], -3.0, 4.0))

        # 逐点可靠性权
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
                c_spec.unsqueeze(0).expand(b, -1),
            ),
            dim=-1,
        )
        raw_w = self.obs_weight_net(x_sup).to(dtype=torch.float64)
        lw_end = 1.4 * torch.tanh(raw_w[:, 0])
        lw_end = lw_end - torch.mean(lw_end)
        w_end = torch.exp(lw_end)
        lw_jnt = 1.4 * torch.tanh(raw_w[:, 1])
        lw_jnt = lw_jnt - torch.mean(lw_jnt)
        w_jnt = torch.exp(lw_jnt)

        m_cond = e_diag.zero_torque_proximity_qry.shape[0]
        raw_zt = self.qry_zt_net(
            torch.cat((e_diag.zero_torque_proximity_qry, c_spec.unsqueeze(0).expand(m_cond, -1)), dim=-1)
        ).squeeze(-1).to(dtype=torch.float64)
        zt_mult = torch.exp(0.45 * torch.tanh(raw_zt))

        return {
            "c_spec": c_spec,
            "g_1d": g_1d.to(dtype=torch.float64),
            "g_no": g_no,
            "g_cart": g_cart,
            "lam_g2": lam_g2,
            "lam_e": lam_e,
            "lam_e_jnt": lam_e_jnt,
            "hf_mult_end": hf_mult_end,
            "hf_mult_jnt": hf_mult_jnt,
            "g_loc": g_loc,
            "loc_bw": loc_bw,
            "loc_lap_w": loc_lap_w,
            "w_end": w_end,
            "w_jnt": w_jnt,
            "zt_mult": zt_mult,
        }


class _CrossJointNeuralTrunk(nn.Module):
    """6D 跨关节耦合 FiLM 神经算子主干 + 低秩笛卡尔补余主干（零查询负载，严禁输入 EDiagTensors）。"""

    def __init__(self, d_ctx: int = 64, d_hid: int = 80, n_no_per_joint: int = 8, n_cart_modes: int = 3) -> None:
        super().__init__()
        self.n_no_per_joint = n_no_per_joint
        self.n_cart_modes = n_cart_modes
        self.in_proj = nn.Linear(30, d_hid)
        self.films = nn.ModuleList([nn.Linear(d_ctx, d_hid * 2) for _ in range(3)])
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_hid),
            )
            for _ in range(3)
        ])
        self.joint_trunk_out = nn.Sequential(nn.LayerNorm(d_hid), nn.Linear(d_hid, 6 * n_no_per_joint))
        self.cart_trunk_out = nn.Sequential(nn.LayerNorm(d_hid), nn.Linear(d_hid, n_cart_modes))

    def _eval_trunk(self, cfg_feat: torch.Tensor, c_spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(cfg_feat)
        for film, blk in zip(self.films, self.blocks):
            gb = film(c_spec)
            gamma, beta = gb.chunk(2, dim=-1)
            h = h + blk(h * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta)
        j_modes = self.joint_trunk_out(h).view(cfg_feat.shape[0], 6, self.n_no_per_joint).to(dtype=torch.float64)
        c_modes = self.cart_trunk_out(h).to(dtype=torch.float64)  # (N, n_cart_modes)
        return j_modes, c_modes

    def forward(
        self,
        gr_diag: GRDiagTensors,
        c_spec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        j_sup, c_sup = self._eval_trunk(gr_diag.cfg_feat_sup_u, c_spec)
        j_qry, c_qry = self._eval_trunk(gr_diag.cfg_feat_qry_u, c_spec)

        # 在支持集上居中并按 RMS 列归一化（保持零偏与刚体解耦、条件数良态）
        j_mean = torch.mean(j_sup, dim=0, keepdim=True)
        j_sup = j_sup - j_mean
        j_qry = j_qry - j_mean
        j_rms = torch.sqrt(torch.mean(j_sup ** 2, dim=0, keepdim=True) + 1e-4)
        j_sup = j_sup / j_rms
        j_qry = j_qry / j_rms

        c_mean = torch.mean(c_sup, dim=0, keepdim=True)
        c_sup = c_sup - c_mean
        c_qry = c_qry - c_mean
        c_rms = torch.sqrt(torch.mean(c_sup ** 2, dim=0, keepdim=True) + 1e-4)
        c_sup = c_sup / c_rms
        c_qry = c_qry / c_rms
        return j_sup, j_qry, c_sup, c_qry


class JSPNOModelV10(V10ModelBase):
    """路线 5：混合拓扑关节空间伴随耦合谱-交互神经算子（`JS-PNO`）。"""

    route_name: str = "js_pno"

    def __init__(
        self,
        d_model: int = 64,
        d_trunk: int = 80,
        n_no_per_joint: int = 8,
        n_cart_modes: int = 3,
        use_local_frame: bool = True,
        use_cross_joint_trunk: bool = True,
        max_loc_landmarks: int = 40,
        smooth_local_frame: bool = False,
        use_heteroscedastic_weights: bool = True,
    ) -> None:
        super().__init__()
        self.n_no_per_joint = n_no_per_joint
        self.n_cart_modes = n_cart_modes
        self.use_local_frame = bool(use_local_frame)
        self.use_cross_joint_trunk = bool(use_cross_joint_trunk)
        self.max_loc_landmarks = int(max_loc_landmarks)
        self.smooth_local_frame = bool(smooth_local_frame)
        self.use_heteroscedastic_weights = bool(use_heteroscedastic_weights)
        self.branch_net = _SpectralContextBranchNet(
            d_model=d_model, n_no_per_joint=n_no_per_joint, n_cart_modes=n_cart_modes
        )
        self.trunk_net = _CrossJointNeuralTrunk(
            d_ctx=d_model, d_hid=d_trunk, n_no_per_joint=n_no_per_joint, n_cart_modes=n_cart_modes
        )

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

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.branch_net, self.trunk_net)

    @staticmethod
    def _assemble_joint_wiener_penalty(g_1d: torch.Tensor, g_no: torch.Tensor) -> torch.Tensor:
        """将 (6, 5) 频带维纳增益与 48 维跨关节模态增益转换为 114 维严格正定对角正则向量。"""
        # 每轴 11 维单轴物理谱：[band0 x 3 (P1..P3), band1 x 2, band2 x 2, band3 x 2, band4 x 2]
        lam_band = (1.0 - g_1d) / (g_1d + 1e-3)  # (6, 5)
        rep_counts = torch.tensor([3, 2, 2, 2, 2], dtype=torch.long, device=g_1d.device)
        lam_1d = torch.repeat_interleave(lam_band, rep_counts, dim=1).reshape(-1)  # (66,)
        lam_no = (1.0 - g_no) / (g_no + 1e-3)                                      # (48,)
        return torch.cat((lam_1d, lam_no), dim=0)                                  # (114,)

    @staticmethod
    def _build_joint_block_design(
        spec_1d: torch.Tensor,
        j_no: torch.Tensor,
        w_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """构造每构型关节域块对角基矩阵 Psi_joint [N, 6, 114 (+ 6*M_ind)]（单轴物理谱 + 跨关节神经模态 + 多尺度局部帧）。"""
        n = spec_1d.shape[0]
        dev = spec_1d.device
        k1 = spec_1d.shape[-1]   # 11
        k2 = j_no.shape[-1]      # 8
        psi_1d = torch.zeros((n, 6, 6 * k1), dtype=torch.float64, device=dev)
        psi_no = torch.zeros((n, 6, 6 * k2), dtype=torch.float64, device=dev)
        for j in range(6):
            psi_1d[:, j, j * k1 : (j + 1) * k1] = spec_1d[:, j, :]
            psi_no[:, j, j * k2 : (j + 1) * k2] = j_no[:, j, :]
        parts = [psi_1d, psi_no]
        if w_loc is not None and w_loc.shape[-1] > 0:
            m_ind = w_loc.shape[-1]
            psi_loc = torch.zeros((n, 6, 6 * m_ind), dtype=torch.float64, device=dev)
            for j in range(6):
                psi_loc[:, j, j * m_ind : (j + 1) * m_ind] = w_loc
            parts.append(psi_loc)
        return torch.cat(parts, dim=-1)

    @staticmethod
    def _build_local_frame_penalty(
        lm_dist: torch.Tensor,
        g_loc: torch.Tensor,
        loc_bw: torch.Tensor,
        loc_lap_w: torch.Tensor,
    ) -> torch.Tensor:
        """构造 6*M_ind 块对角局部关节帧图拉普拉斯+维纳平滑先验精度矩阵（严格正定）。"""
        m_ind = lm_dist.shape[0]
        dev = lm_dist.device
        eye_m = torch.eye(m_ind, dtype=torch.float64, device=dev)
        A_lm = torch.exp(-0.5 * ((lm_dist / loc_bw) ** 2)) * (1.0 - eye_m)
        L_graph = torch.diag(torch.sum(A_lm, dim=-1)) - A_lm
        P_base = loc_lap_w * L_graph + eye_m
        lam_j = (1.0 - g_loc) / (g_loc + 1e-3)  # (6,)
        P_loc = torch.zeros((6 * m_ind, 6 * m_ind), dtype=torch.float64, device=dev)
        for j in range(6):
            sl = slice(j * m_ind, (j + 1) * m_ind)
            P_loc[sl, sl] = lam_j[j] * P_base
        return P_loc

    @staticmethod
    def _solve_linear_plus_nnls(
        *,
        X_L: torch.Tensor,       # (N_row, d_lin)
        X_E: torch.Tensor,       # (N_row, d_e)
        y_vec: torch.Tensor,     # (N_row,)
        w_row: torch.Tensor,     # (N_row,) 逐标量行权重 (>0)
        pen_L: torch.Tensor,     # (d_lin,) 对角正则（Zone-1 刚体为 0，其余 > 0）
        well_rank: int,
        lam_e: torch.Tensor,
        P_extra: tuple[slice, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(N_row D^2 + D^3) 加权正规方程 + 有效自由度校正方差 + Schur 补可微 KKT QP 求解。"""
        n_row, d_lin = X_L.shape
        d_e = X_E.shape[1]
        dev = y_vec.device
        sw = torch.sqrt(torch.clamp(w_row, min=1e-12))
        XL_w = X_L * sw[:, None]
        XE_w = X_E * sw[:, None]
        y_w = y_vec * sw

        A_LL = XL_w.T @ XL_w
        A_LE = XL_w.T @ XE_w
        A_EE = XE_w.T @ XE_w
        b_L = XL_w.T @ y_w
        b_E = XE_w.T @ y_w

        tr_L = torch.clamp(torch.trace(A_LL) / max(d_lin, 1), min=1e-12)
        A_LL_reg = 0.5 * (A_LL + A_LL.T) + torch.diag(pen_L) + (1e-10 * tr_L) * torch.eye(d_lin, dtype=torch.float64, device=dev)
        if P_extra is not None:
            sl_p, mat_p = P_extra
            A_LL_reg = A_LL_reg.clone()
            A_LL_reg[sl_p, sl_p] = A_LL_reg[sl_p, sl_p] + mat_p
        L_LL = safe_cholesky(A_LL_reg)
        A_inv_LE = torch.cholesky_solve(A_LE, L_LL)
        A_inv_bL = torch.cholesky_solve(b_L.unsqueeze(-1), L_LL).squeeze(-1)

        tr_e = torch.clamp(torch.trace(A_EE) / max(d_e, 1), min=1e-12)
        Q_E = 0.5 * (A_EE + A_EE.T) - A_LE.T @ A_inv_LE + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)
        Q_E = 0.5 * (Q_E + Q_E.T)
        c_E = b_E - A_LE.T @ A_inv_bL

        theta_E = solve_nnls_qp_diff(Q_E, c_E)
        theta_L = A_inv_bL - A_inv_LE @ theta_E

        res = y_w - XL_w @ theta_L - XE_w @ theta_E
        # 精确帽子矩阵有效自由度校正 tr(H_L) = ||L_LL^{-1} XL_w^T||_F^2，彻底杜绝高容量主干/局部帧导致的方差低估！
        with torch.no_grad():
            h_solve = torch.linalg.solve_triangular(L_LL, XL_w.T, upper=False)
            df_L = float(torch.sum(h_solve ** 2).item())
            df_e = float(torch.sum(theta_E > 1e-6).item())
            dof_eff = max(float(n_row) - min(df_L, 0.85 * float(n_row)) - min(df_e, 0.10 * float(n_row)), max(1.0, 0.05 * float(n_row)))
        sigma2 = torch.sum(res ** 2).clamp_min(1e-12) / dof_eff

        # 完整联合逆信息矩阵（用于严谨不确定度前推，3D 不可观方向自动高方差）
        d_tot = d_lin + d_e
        H_tot = torch.zeros((d_tot, d_tot), dtype=torch.float64, device=dev)
        H_tot[:d_lin, :d_lin] = A_LL_reg
        H_tot[:d_lin, d_lin:] = A_LE
        H_tot[d_lin:, :d_lin] = A_LE.T
        H_tot[d_lin:, d_lin:] = 0.5 * (A_EE + A_EE.T) + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)
        L_tot = safe_cholesky(H_tot)
        Sigma_tot = sigma2 * torch.cholesky_inverse(L_tot)
        return theta_L, theta_E, Sigma_tot, sigma2

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        gr, eb, phys = ep.gr, ep.eb, ep.phys
        dev = phys.y_work_norm.device
        b, m_cfg, m_cond = phys.b, phys.m_cfg, phys.m_cond

        # 层 4：分支网 + 跨关节神经算子主干（零查询负载）
        bp = self.branch_net(gr, eb)
        if not self.use_heteroscedastic_weights:
            bp["w_end"] = torch.ones((b,), dtype=torch.float64, device=dev)
            bp["w_jnt"] = torch.ones((b,), dtype=torch.float64, device=dev)
            bp["zt_mult"] = torch.ones((m_cond,), dtype=torch.float64, device=dev)
        j_no_sup_u, j_no_qry_u, c_cart_sup_u, c_cart_qry_u = self.trunk_net(gr, bp["c_spec"])
        if not self.use_cross_joint_trunk:
            j_no_sup_u = torch.zeros_like(j_no_sup_u)
            j_no_qry_u = torch.zeros_like(j_no_qry_u)

        spec_1d_sup_u = gr.spec_1d_sup_u.to(dtype=torch.float64)
        spec_1d_qry_u = gr.spec_1d_qry_u.to(dtype=torch.float64)
        # 局部多尺度关节小波帧（默认兼容 40 地标插值；开启 smooth_local_frame/高地标数时动态构造平滑 Matérn-3/2 高分辨率关节帧）
        if self.use_local_frame:
            if self.smooth_local_frame or self.max_loc_landmarks > gr.lm_indices.shape[0]:
                lm_idx = self._select_fps_indices_torch(gr.pair_hybrid_dist, self.max_loc_landmarks)
                d_sup_lm = gr.pair_hybrid_dist.index_select(1, lm_idx).to(dtype=torch.float64)
                d_qry_lm = gr.qry_sup_hybrid_dist.index_select(1, lm_idx).to(dtype=torch.float64)
                lm_dist_mat = gr.pair_hybrid_dist.index_select(0, lm_idx).index_select(1, lm_idx).to(dtype=torch.float64)
                r_sup = math.sqrt(3.0) * d_sup_lm / bp["loc_bw"]
                r_qry = math.sqrt(3.0) * d_qry_lm / bp["loc_bw"]
                w_lm_sup = (1.0 + r_sup) * torch.exp(-r_sup)
                w_lm_qry = (1.0 + r_qry) * torch.exp(-r_qry)
            else:
                w_lm_sup = gr.lm_interp_sup_u.to(dtype=torch.float64)
                w_lm_qry = gr.lm_interp_qry_u.to(dtype=torch.float64)
                lm_dist_mat = gr.lm_dist_mat.to(dtype=torch.float64)
            w_lm_mean = torch.mean(w_lm_sup, dim=0, keepdim=True)
            w_loc_sup_u = w_lm_sup - w_lm_mean
            w_loc_qry_u = w_lm_qry - w_lm_mean
            loc_rms = torch.sqrt(torch.mean(w_loc_sup_u ** 2, dim=0, keepdim=True) + 1e-4)
            w_loc_sup_u = w_loc_sup_u / loc_rms
            w_loc_qry_u = w_loc_qry_u / loc_rms
            m_ind = w_loc_sup_u.shape[-1]
            d_loc = 6 * m_ind
            P_loc_base = self._build_local_frame_penalty(
                lm_dist_mat, bp["g_loc"], bp["loc_bw"], bp["loc_lap_w"]
            )
        else:
            w_loc_sup_u = None
            w_loc_qry_u = None
            d_loc = 0
            P_loc_base = None

        # 按支持集样本展开三主干基底：66D 单轴物理谱 + 48D 跨关节神经模态 + 6*M_ind 局部小波帧
        Psi_j_sup_u = self._build_joint_block_design(spec_1d_sup_u, j_no_sup_u, w_loc_sup_u)
        Psi_j_qry_u = self._build_joint_block_design(spec_1d_qry_u, j_no_qry_u, w_loc_qry_u)
        Psi_j_sup = Psi_j_sup_u[phys.sup_unique_inv]
        d_glob = 66 + 6 * self.n_no_per_joint                                    # 114
        d_spec = Psi_j_sup.shape[-1]                                             # 114 + d_loc
        lam_glob = self._assemble_joint_wiener_penalty(bp["g_1d"], bp["g_no"])   # (114,)
        if not self.use_cross_joint_trunk:
            lam_glob = torch.cat((lam_glob[:66], torch.full((6 * self.n_no_per_joint,), 1e6, dtype=torch.float64, device=dev)))

        # 构造 TCP 中心坐标系下的末端观测方程
        d_obs, y_tcp, xg_tcp, xe_tcp, q_g1_tcp = build_tcp_obs_system(phys)
        n_rows = b * d_obs
        r_g = phys.valid_rank
        d_e = phys.d_e_end
        w_row_end = bp["w_end"].unsqueeze(-1).expand(b, d_obs).reshape(n_rows)

        # 低秩笛卡尔补余基（TCP 中心 d_obs 维 × n_cart_modes，严格正定惩罚，绝不与 Zone-1 刚体重叠）
        c_sup = c_cart_sup_u[phys.sup_unique_inv]  # (b, n_cart_modes)
        d_cart = d_obs * self.n_cart_modes
        M_cart_sup = torch.zeros((b, d_obs, d_cart), dtype=torch.float64, device=dev)
        for ch in range(d_obs):
            M_cart_sup[:, ch, ch * self.n_cart_modes : (ch + 1) * self.n_cart_modes] = c_sup
        M_cart_flat = project_zone1_orth_mat(M_cart_sup.reshape(n_rows, d_cart), q_g1_tcp)
        lam_cart_val = torch.clamp((1.0 - bp["g_cart"]) / (bp["g_cart"] + 1e-3), min=0.5)

        if not phys.has_dual_encoder:
            # ------------------------------------------------------------------
            # 视图 A/B（missing_obs_q / missing_obs_q_rot）：伴随耦合联合谱-帧反演
            # ------------------------------------------------------------------
            a_obs, _ = build_adjoint_tcp_mrad_torch(phys)  # (b, d_obs, 6)
            M_R_flat = torch.einsum("bdj,bjk->bdk", a_obs, Psi_j_sup).reshape(n_rows, d_spec)
            m_scale_glob = torch.clamp(torch.sum(M_R_flat[:, :d_glob] ** 2) / max(d_glob, 1), min=1e-12)
            m_scale_c = torch.clamp(torch.sum(M_cart_flat ** 2) / max(d_cart, 1), min=1e-12)
            tr_g = torch.clamp(torch.sum(xg_tcp ** 2) / max(r_g, 1), min=1e-12) if r_g > 0 else torch.tensor(1.0, dtype=torch.float64, device=dev)

            X_L = torch.cat((xg_tcp.reshape(n_rows, r_g), M_R_flat, M_cart_flat), dim=-1)
            pen_g = torch.zeros((r_g,), dtype=torch.float64, device=dev)
            if phys.well_rank < r_g:
                pen_g[phys.well_rank :] = bp["lam_g2"] * tr_g
            pen_loc_diag = torch.zeros((d_loc,), dtype=torch.float64, device=dev)
            pen_cart = lam_cart_val.expand(d_cart) * m_scale_c * 0.5
            pen_L = torch.cat((pen_g, lam_glob * m_scale_glob * 0.15, pen_loc_diag, pen_cart), dim=0)

            P_extra = None
            if P_loc_base is not None and d_loc > 0:
                m_scale_loc = torch.clamp(torch.sum(M_R_flat[:, d_glob:] ** 2) / max(d_loc, 1), min=1e-12)
                P_extra = (slice(r_g + d_glob, r_g + d_spec), P_loc_base * (m_scale_loc * 0.20))

            theta_L, theta_E, Sigma_tot, sigma2 = self._solve_linear_plus_nnls(
                X_L=X_L,
                X_E=xe_tcp.reshape(n_rows, d_e),
                y_vec=y_tcp.reshape(n_rows),
                w_row=w_row_end,
                pen_L=pen_L,
                well_rank=phys.well_rank,
                lam_e=bp["lam_e"],
                P_extra=P_extra,
            )
            gamma_G = theta_L[:r_g]
            c_spec_hat = theta_L[r_g : r_g + d_spec]
            c_cart_hat = theta_L[r_g + d_spec :]

            dq_res_qry = torch.einsum("cjk,k->cj", Psi_j_qry_u, c_spec_hat)  # (M_cfg, 6) mrad
            r_joint_left = torch.einsum("cab,cb->ca", 1e-3 * phys.A_adj_qry_u, dq_res_qry)

            r_cart_tcp6 = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
            for ch in range(d_obs):
                coeff_ch = c_cart_hat[ch * self.n_cart_modes : (ch + 1) * self.n_cart_modes]
                r_cart_tcp6[:, ch] = c_cart_qry_u @ coeff_ch
            r_cart_left = tcp_bal_to_left_phys_torch(r_cart_tcp6, phys.p_nom_qry_u_m)
            r_end_left = r_joint_left + r_cart_left

            Phi_R_qry_u = torch.einsum("cab,cbk->cak", 1e-3 * phys.A_adj_qry_u, Psi_j_qry_u)
            Phi_R_qry = Phi_R_qry_u[phys.query_indices]
            Phi_C_tcp_u = torch.zeros((m_cfg, 6, d_cart), dtype=torch.float64, device=dev)
            for ch in range(d_obs):
                Phi_C_tcp_u[:, ch, ch * self.n_cart_modes : (ch + 1) * self.n_cart_modes] = c_cart_qry_u
            p_q = phys.p_nom_qry_u_m
            inv_d6 = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float64, device=dev)
            Phi_C_dp = Phi_C_tcp_u[:, :3, :] + torch.cross(p_q.unsqueeze(-1).expand(m_cfg, 3, d_cart), Phi_C_tcp_u[:, 3:, :], dim=1)
            Phi_C_left_u = torch.cat((Phi_C_dp, Phi_C_tcp_u[:, 3:, :]), dim=1) * inv_d6[None, :, None]
            Phi_C_qry = Phi_C_left_u[phys.query_indices]

            Phi_all_qry = torch.cat((phys.Phi_G_red_qry, Phi_R_qry, Phi_C_qry, phys.Phi_E_bal_qry), dim=-1)
            cov_epi = torch.einsum("mab,bc,mdc->mad", Phi_all_qry, Sigma_tot, Phi_all_qry)
            knn_d = torch.mean(gr.qry_knn_hybrid_dist.to(dtype=torch.float64), dim=-1)[phys.query_indices]
            aleat_scale = sigma2 * bp["hf_mult_end"] * (1.0 + 0.5 * knn_d)
            eye6 = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0)
            cov_hf_tcp = aleat_scale[:, None, None] * eye6
            cov_hf_left = tcp_bal_cov_to_left_phys_cov_torch(cov_hf_tcp, phys.p_nom_qry_m)
            cov_end_cond = cov_epi + cov_hf_left

            return restore_from_quotient_v10(
                phys,
                gamma_g_end=gamma_G,
                theta_e_end=theta_E,
                r_end_cfg_left=r_end_left,
                cov_end_cond_left=cov_end_cond,
                zero_torque_cov_mult=bp["zt_mult"],
            )

        # ------------------------------------------------------------------
        # 视图 C（full 双编码器）：关节域零泄漏三主干谱-帧分解 + 末端域伴随差分反演
        # ------------------------------------------------------------------
        assert phys.dq_enc_work_norm is not None
        assert phys.tau_drv_bal_sup is not None and phys.tanh_drv_bal_sup is not None
        assert phys.Phi_E_jnt_bal_qry is not None

        n_j = b * 6
        X_G_j = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0).expand(b, 6, 6).reshape(n_j, 6)
        M_R_j = Psi_j_sup.reshape(n_j, d_spec)
        X_E_j = torch.zeros((b, 6, 12), dtype=torch.float64, device=dev)
        j_idx = torch.arange(6, device=dev)
        X_E_j[:, j_idx, j_idx] = phys.tau_drv_bal_sup
        X_E_j[:, j_idx, 6 + j_idx] = phys.tanh_drv_bal_sup
        X_E_j_flat = X_E_j.reshape(n_j, 12)

        m_scale_rj = torch.clamp(torch.sum(M_R_j[:, :d_glob] ** 2) / max(d_glob, 1), min=1e-12)
        pen_Lj = torch.cat(
            (
                torch.zeros((6,), dtype=torch.float64, device=dev),
                lam_glob * m_scale_rj * 0.12,
                torch.zeros((d_loc,), dtype=torch.float64, device=dev),
            ),
            dim=0,
        )
        P_extra_j = None
        if P_loc_base is not None and d_loc > 0:
            m_scale_loc_j = torch.clamp(torch.sum(M_R_j[:, d_glob:] ** 2) / max(d_loc, 1), min=1e-12)
            P_extra_j = (slice(6 + d_glob, 6 + d_spec), P_loc_base * (m_scale_loc_j * 0.15))

        w_row_j = bp["w_jnt"].unsqueeze(-1).expand(b, 6).reshape(n_j)
        theta_Lj, theta_Ej, Sigma_tot_j, sigma2_j = self._solve_linear_plus_nnls(
            X_L=torch.cat((X_G_j, M_R_j), dim=-1),
            X_E=X_E_j_flat,
            y_vec=phys.dq_enc_work_norm.reshape(n_j),
            w_row=w_row_j,
            pen_L=pen_Lj,
            well_rank=6,
            lam_e=bp["lam_e_jnt"],
            P_extra=P_extra_j,
        )
        dq0_jnt = theta_Lj[:6]
        c_spec_j = theta_Lj[6:]
        r_jnt_cfg_mrad = torch.einsum("cjk,k->cj", Psi_j_qry_u, c_spec_j)  # (M_cfg, 6) mrad

        # 关节域完整联合前推协方差（左坐标卡：同时含零偏、三主干谱帧与 12D 驱动/空程弹性交叉项）
        A_qry_mrad = 1e-3 * phys.A_adj_qry
        Phi_R_j_qry = torch.einsum("cab,cbk->cak", 1e-3 * phys.A_adj_qry_u, Psi_j_qry_u)[phys.query_indices]
        Phi_j_all_left = torch.cat((A_qry_mrad, Phi_R_j_qry, phys.Phi_E_jnt_bal_qry), dim=-1)
        cov_j_epi_left = torch.einsum("mab,bc,mdc->mad", Phi_j_all_left, Sigma_tot_j, Phi_j_all_left)
        eye6_u = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0).expand(m_cfg, 6, 6)
        knn_d_cfg = torch.mean(gr.qry_knn_hybrid_dist.to(dtype=torch.float64), dim=-1)
        cov_jnt_cond_mrad2 = ((sigma2_j * bp["hf_mult_jnt"] * (1.0 + 0.35 * knn_d_cfg))[:, None, None] * eye6_u)[phys.query_indices]

        # 2) 末端域（一阶伴随差分）：X_G_red + 18D 笛卡尔补余 + 12D 离轴轴承非负 QP
        m_scale_ce = torch.clamp(torch.sum(M_cart_flat ** 2) / max(d_cart, 1), min=1e-12)
        tr_ge = torch.clamp(torch.sum(xg_tcp ** 2) / max(r_g, 1), min=1e-12) if r_g > 0 else torch.tensor(1.0, dtype=torch.float64, device=dev)
        pen_ge = torch.zeros((r_g,), dtype=torch.float64, device=dev)
        if phys.well_rank < r_g:
            pen_ge[phys.well_rank :] = bp["lam_g2"] * tr_ge
        pen_Le = torch.cat((pen_ge, lam_cart_val.expand(d_cart) * m_scale_ce * 0.6), dim=0)

        theta_Le, theta_Ee, Sigma_tot_e, sigma2_e = self._solve_linear_plus_nnls(
            X_L=torch.cat((xg_tcp.reshape(n_rows, r_g), M_cart_flat), dim=-1),
            X_E=xe_tcp.reshape(n_rows, d_e),
            y_vec=y_tcp.reshape(n_rows),
            w_row=w_row_end,
            pen_L=pen_Le,
            well_rank=phys.well_rank,
            lam_e=bp["lam_e"],
        )
        gamma_G_e = theta_Le[:r_g]
        c_cart_e = theta_Le[r_g:]

        r_cart_tcp6 = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
        for ch in range(d_obs):
            coeff_ch = c_cart_e[ch * self.n_cart_modes : (ch + 1) * self.n_cart_modes]
            r_cart_tcp6[:, ch] = c_cart_qry_u @ coeff_ch
        r_end_left = tcp_bal_to_left_phys_torch(r_cart_tcp6, phys.p_nom_qry_u_m)

        Phi_C_tcp_u = torch.zeros((m_cfg, 6, d_cart), dtype=torch.float64, device=dev)
        for ch in range(d_obs):
            Phi_C_tcp_u[:, ch, ch * self.n_cart_modes : (ch + 1) * self.n_cart_modes] = c_cart_qry_u
        p_q = phys.p_nom_qry_u_m
        inv_d6 = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float64, device=dev)
        Phi_C_dp = Phi_C_tcp_u[:, :3, :] + torch.cross(p_q.unsqueeze(-1).expand(m_cfg, 3, d_cart), Phi_C_tcp_u[:, 3:, :], dim=1)
        Phi_C_left_u = torch.cat((Phi_C_dp, Phi_C_tcp_u[:, 3:, :]), dim=1) * inv_d6[None, :, None]
        Phi_end_all = torch.cat((phys.Phi_G_red_qry, Phi_C_left_u[phys.query_indices], phys.Phi_E_bal_qry), dim=-1)
        cov_epi_e = torch.einsum("mab,bc,mdc->mad", Phi_end_all, Sigma_tot_e, Phi_end_all)
        eye6 = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0)
        cov_hf_e = tcp_bal_cov_to_left_phys_cov_torch(
            (sigma2_e * bp["hf_mult_end"]) * eye6.expand(m_cond, 6, 6), phys.p_nom_qry_m
        )
        cov_end_cond = cov_epi_e + cov_hf_e + cov_j_epi_left

        return restore_from_quotient_v10(
            phys,
            gamma_g_end=gamma_G_e,
            theta_e_end=theta_Ee,
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            dq0_jnt_mrad=dq0_jnt,
            theta_e_jnt=theta_Ej,
            r_jnt_cfg_mrad=r_jnt_cfg_mrad,
            cov_jnt_cond_mrad2=cov_jnt_cond_mrad2,
            zero_torque_cov_mult=bp["zt_mult"],
        )


__all__ = ["JSPNOModelV10"]
