"""V12 双视图自适应软门控批维 GPU 并行神经 REML 混合效应反演网络（`EC-NREML-V12`）。

核心架构与 V12 升级要点（零旧版依赖、全 GPU 批维并行、零数值妥协）：
1. 彻底移除无真机对应的 `full` 双编码器死分支，仅保留真实激光跟踪仪双视图 `pose6d` (6D) 与 `pos3d` (3D)；
2. 变差图编码器节点输入精简为 14 维，并融合 **12 维严格 0-齐次 + Zone-1 平移不变真机痛点听诊器 (`steth_12`)**；
3. **双层自适应软门控**：
   - 第一层：6D (`hyper_head_6d`) 与 3D (`hyper_head_3d`) 视图解耦独立超参头（原生 6×6 / 3×3 Cayley 正交阵）；
   - 第二层：全局信噪比宽底限软退化（`eta_r, eta_op >= exp(-8.0)`）+ 逐轴逐频带显式 Sigmoid 门控
     `eta_spec = sigmoid(gate) * exp(amp)`（同步联动调制复合核 3×/4× 分量），让网络自动学会无高阶谐波关闸与低 SNR 收手；
4. **零误差掩码填充 + 稳健混合精度 H2 (`nn_fp32_solver_fp64`)**：
   - 前端神经网络（GAT / FiLM / 异方差网）默认以严格 IEEE-754 FP32（关闭 TF32）批量执行；
   - 模块 4 全部数学内核（复合核、Nyström `160×160` Cholesky、两级 Woodbury、Schur 补、纯 GPU FP64 `24×24`
     活跃集牛顿 NNLS-QP、Harville–MacKay 证据校准）**100% 全程锁定 `torch.float64`**；
   - 评测与 5 项对称契约审计一键切换至纯 `fp64` 模式（`< 1e-11`）；
5. 原生完整支持发表主系统级消融 **`B1`–`B9`** 与内部研究细粒度消融 **`I1`–`I3`** 全受控开关。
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
    restore_from_quotient_batched_v12,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


def configure_strict_ieee_fp32() -> None:
    """强制关闭 Ampere/Ada 架构 TF32 截断，确保 H2 模式神经网络前端严格遵守 IEEE-754 FP32 尾数精度。"""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


class _SparseVariogramGATV12(nn.Module):
    """批维 `(B, U_max, ...)` 稀疏混合拓扑变差图注意力任务编码器（0-齐次 + 12D 听诊器 + B2 切口）。"""

    def __init__(
        self,
        d_model: int = 80,
        n_heads: int = 4,
        n_layers: int = 2,
        use_variogram_gat: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_head = self.d_model // self.n_heads
        self.use_variogram_gat = bool(use_variogram_gat)

        # 节点特征（彻底移除 full 双编码器 7 维死特征）：
        # e_tilde_u(6) + repeat_disp(1) + rad_tan_u(2) + lev_g_u(1) + budget_vis(4) = 14
        self.node_in = nn.Sequential(
            nn.Linear(14, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        # 边特征：pair_du(6) + hybrid_dist(1) + cos_h(1x..4x)(24) + log1p_semivariogram(1) + tanh_autocorr(1) = 33
        self.edge_in = nn.Sequential(
            nn.Linear(33, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.q_projs = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(self.n_layers)])
        self.k_projs = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(self.n_layers)])
        self.v_projs = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(self.n_layers)])
        self.e_projs = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(self.n_layers)])
        self.out_projs = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(self.n_layers)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.n_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.d_model, self.d_model * 2),
                nn.GELU(),
                nn.Linear(self.d_model * 2, self.d_model),
            )
            for _ in range(self.n_layers)
        ])
        self.pool_attn = nn.Linear(self.d_model, 1)

        # 全局谱、可辨识度与 12D 听诊器融合：
        # g_mean(D) + g_attn(D) + svd_G(42) + svd_E(18) + pa_GE(6) + load_exc(4)
        # + band_power(30) + band_cond(30) + budget_vis(4) + steth_12(12) = 2D + 146
        self.ctx_fuse = nn.Sequential(
            nn.Linear(self.d_model * 2 + 146, self.d_model * 2),
            nn.LayerNorm(self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )

    def forward(self, batch: BatchedPreparedEpisodeV12) -> tuple[torch.Tensor, torch.Tensor]:
        nn_dtype = self.node_in[0].weight.dtype
        B, U = batch.B, batch.u_max
        K_sp = batch.k_sp_max
        dev = batch.e_tilde_u.device

        u_mask = batch.u_valid_mask                           # (B, U) bool
        u_mask_f = u_mask.to(dtype=nn_dtype)                  # (B, U)
        bv = batch.budget_visibility_vec.to(dtype=nn_dtype)   # (B, 4)
        bv_u = bv.unsqueeze(1).expand(B, U, 4)

        x_node = torch.cat(
            (
                batch.e_tilde_u.to(dtype=nn_dtype),
                batch.repeat_dispersion_norm.to(dtype=nn_dtype).unsqueeze(-1),
                batch.radial_tangential_u.to(dtype=nn_dtype),
                batch.leverage_G_u.to(dtype=nn_dtype).unsqueeze(-1),
                bv_u,
            ),
            dim=-1,
        )  # (B, U, 14)
        h = self.node_in(x_node) * u_mask_f.unsqueeze(-1)     # (B, U, D)

        if self.use_variogram_gat:
            nbr = batch.sparse_nbr_idx                        # (B, U, K_sp)
            nbr_mask = batch.nbr_valid_mask                   # (B, U, K_sp) bool
            b_idx = torch.arange(B, device=dev).view(B, 1, 1)
            u_idx = torch.arange(U, device=dev).view(1, U, 1)

            e_du = batch.pair_du[b_idx, u_idx, nbr].to(dtype=nn_dtype)
            e_d = batch.pair_hybrid_dist[b_idx, u_idx, nbr].to(dtype=nn_dtype).unsqueeze(-1)
            e_c14 = batch.pair_cos_h[b_idx, u_idx, nbr].to(dtype=nn_dtype).reshape(B, U, K_sp, 24)
            e_var = torch.log1p(batch.pair_semivariogram[b_idx, u_idx, nbr].to(dtype=nn_dtype).clamp_min(0.0)).unsqueeze(-1)
            e_ac = torch.tanh(batch.pair_autocorr[b_idx, u_idx, nbr].to(dtype=nn_dtype)).unsqueeze(-1)
            e_feat = self.edge_in(torch.cat((e_du, e_d, e_c14, e_var, e_ac), dim=-1))  # (B, U, K_sp, D)

            row_has_nbr = nbr_mask.any(dim=-1, keepdim=True)
            safe_nbr_mask = torch.where(row_has_nbr, nbr_mask, torch.ones_like(nbr_mask))
            nbr_mask_f = nbr_mask.to(dtype=nn_dtype).unsqueeze(-1)  # (B, U, K_sp, 1)

            scale = 1.0 / math.sqrt(float(self.d_head))
            for layer in range(self.n_layers):
                h_n = self.norms1[layer](h)
                q = self.q_projs[layer](h_n).view(B, U, 1, self.n_heads, self.d_head)
                h_nbr = h_n[b_idx, nbr]  # (B, U, K_sp, D)
                e_emb = self.e_projs[layer](e_feat)
                k = (self.k_projs[layer](h_nbr) + e_emb).view(B, U, K_sp, self.n_heads, self.d_head)
                v = (self.v_projs[layer](h_nbr) + e_emb).view(B, U, K_sp, self.n_heads, self.d_head)
                logits = torch.sum(q * k, dim=-1) * scale  # (B, U, K_sp, H)
                logits = logits.masked_fill(~safe_nbr_mask.unsqueeze(-1), -1e9)
                attn = torch.softmax(logits, dim=2) * nbr_mask_f
                agg = torch.sum(attn.unsqueeze(-1) * v, dim=2).reshape(B, U, self.d_model)
                h = (h + self.out_projs[layer](agg)) * u_mask_f.unsqueeze(-1)
                h = (h + self.ffns[layer](self.norms2[layer](h))) * u_mask_f.unsqueeze(-1)
            steth_eff = batch.steth_12.to(dtype=nn_dtype)
        else:
            # B2 系统级消融：关闭 33D 变差图边消息传递与 12D 听诊器，退化为同深度逐点残差 FFN + 池化
            for layer in range(self.n_layers):
                h = (h + self.ffns[layer](self.norms2[layer](h))) * u_mask_f.unsqueeze(-1)
            steth_eff = torch.zeros((B, 12), dtype=nn_dtype, device=dev)

        # 严格零贡献掩码均值与注意力池化
        pool_logits = self.pool_attn(h).squeeze(-1)  # (B, U)
        pool_logits = pool_logits.masked_fill(~u_mask, -1e9)
        w_pool = torch.softmax(pool_logits, dim=1) * u_mask_f
        g_attn = torch.sum(w_pool.unsqueeze(-1) * h, dim=1)  # (B, D)
        g_mean = torch.sum(h * u_mask_f.unsqueeze(-1), dim=1) / u_mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)

        glob = torch.cat(
            (
                g_mean,
                g_attn,
                batch.svd_G_norm.to(dtype=nn_dtype),
                batch.svd_E_norm.to(dtype=nn_dtype),
                batch.principal_angle_cos_GE.to(dtype=nn_dtype),
                batch.load_excitation_vec.to(dtype=nn_dtype),
                batch.band_power_ratio.to(dtype=nn_dtype).reshape(B, 30),
                batch.band_aliasing_cond.to(dtype=nn_dtype).reshape(B, 30),
                bv,
                steth_eff,
            ),
            dim=-1,
        )  # (B, 2D + 146)
        task_ctx = self.ctx_fuse(glob)
        return task_ctx, h


class _FiLMDeepKernelNetV12(nn.Module):
    """批维非平稳深度核映射 + 双视图解耦软门控超参头（支持 B3 消融切口，零查询负载泄漏）。"""

    # 6D 独立头维度：h_end(16) + L_e6(21) + Q6(15) + eig6(6) + h_jnt(35) + amp_spec(30) + gate_spec(30) = 153
    DIM_HEAD_6D: int = 16 + 21 + 15 + 6 + 35 + 30 + 30
    # 3D 独立头维度：h_end(16) + L_e3(6) + Q3(3) + eig3(3) + rot_floor3(3) + h_jnt(35) + amp_spec(30) + gate_spec(30) = 126
    DIM_HEAD_3D: int = 16 + 6 + 3 + 3 + 3 + 35 + 30 + 30
    # B3 共享头维度（无 Sigmoid 频带门控）：h_end(16) + L_e6(21) + Q6(15) + eig6(6) + Q3(3) + h_jnt(35) + amp_spec(30) = 126
    DIM_HEAD_SHARED: int = 16 + 21 + 15 + 6 + 3 + 35 + 30

    def __init__(
        self,
        d_ctx: int = 80,
        d_hid: int = 80,
        d_emb: int = 24,
        n_film_layers: int = 3,
        min_ell: float = 0.06,
        use_view_softgate: bool = True,
    ) -> None:
        super().__init__()
        self.d_emb = int(d_emb)
        self.min_ell = float(min_ell)
        self.use_view_softgate = bool(use_view_softgate)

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

        if self.use_view_softgate:
            self.hyper_head_6d = nn.Sequential(
                nn.Linear(d_ctx, d_ctx),
                nn.GELU(),
                nn.Linear(d_ctx, self.DIM_HEAD_6D),
            )
            self.hyper_head_3d = nn.Sequential(
                nn.Linear(d_ctx, d_ctx),
                nn.GELU(),
                nn.Linear(d_ctx, self.DIM_HEAD_3D),
            )
            nn.init.zeros_(self.hyper_head_6d[-1].weight)
            nn.init.zeros_(self.hyper_head_6d[-1].bias)
            nn.init.zeros_(self.hyper_head_3d[-1].weight)
            nn.init.zeros_(self.hyper_head_3d[-1].bias)
        else:
            self.hyper_head_shared = nn.Sequential(
                nn.Linear(d_ctx, d_ctx),
                nn.GELU(),
                nn.Linear(d_ctx, self.DIM_HEAD_SHARED),
            )
            nn.init.zeros_(self.hyper_head_shared[-1].weight)
            nn.init.zeros_(self.hyper_head_shared[-1].bias)

    @staticmethod
    def _tril_to_chol_batched(raw: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
        """将 `(B, dim*(dim+1)//2)` 映射为迹归一化为 `float(dim)` 的下三角 Cholesky 因子与 SPD 阵（FP64）。"""
        B = raw.shape[0]
        dev = raw.device
        L = torch.zeros((B, dim, dim), dtype=torch.float64, device=dev)
        tril_idx = torch.tril_indices(dim, dim, device=dev)
        r64 = raw.to(dtype=torch.float64)
        diag_mask = (tril_idx[0] == tril_idx[1]).unsqueeze(0)
        vals = torch.where(diag_mask, F.softplus(r64 + 0.5413) + 0.15, 0.35 * torch.tanh(r64))
        L[:, tril_idx[0], tril_idx[1]] = vals
        cov = L @ L.transpose(-1, -2)
        tr = torch.diagonal(cov, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-6)
        scale = torch.sqrt(float(dim) / tr).view(B, 1, 1)
        L_norm = L * scale
        return L_norm, L_norm @ L_norm.transpose(-1, -2)

    @staticmethod
    def _cayley_orth_batched(raw: torch.Tensor, dim: int) -> torch.Tensor:
        """批维精确 Cayley 变换 `(I - A)(I + A)^{-1}`，输出 `(B, dim, dim)` 光滑正交阵（FP64）。"""
        B = raw.shape[0]
        dev = raw.device
        A = torch.zeros((B, dim, dim), dtype=torch.float64, device=dev)
        triu_idx = torch.triu_indices(dim, dim, offset=1, device=dev)
        a_vals = 0.5 * torch.tanh(raw.to(dtype=torch.float64))
        A[:, triu_idx[0], triu_idx[1]] = a_vals
        A[:, triu_idx[1], triu_idx[0]] = -a_vals
        eye = torch.eye(dim, dtype=torch.float64, device=dev).unsqueeze(0).expand(B, dim, dim)
        return torch.linalg.solve(eye + A, eye - A)

    def _embed_cfg(self, cfg_feat: torch.Tensor, task_ctx: torch.Tensor) -> torch.Tensor:
        nn_dtype = self.in_proj.weight.dtype
        h = self.in_proj(cfg_feat.to(dtype=nn_dtype))  # (B, N, D_hid)
        for film, blk in zip(self.film_layers, self.res_blocks):
            gb = film(task_ctx)                        # (B, 2*D_hid)
            gamma, beta = gb.chunk(2, dim=-1)
            h = h + blk(h * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1))
        z = self.out_proj(h)
        return F.normalize(z, p=2, dim=-1)

    def forward(self, batch: BatchedPreparedEpisodeV12, task_ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        B = batch.B
        d_obs = batch.d_obs
        phi_sup = self._embed_cfg(batch.cfg_feat_sup_u, task_ctx).to(dtype=torch.float64)
        phi_qry = self._embed_cfg(batch.cfg_feat_qry_u, task_ctx).to(dtype=torch.float64)

        if self.use_view_softgate:
            if d_obs == 6:
                raw = self.hyper_head_6d(task_ctx).to(dtype=torch.float64)
                h_end = raw[:, :16]
                L_e_end, sigma_e_ch = self._tril_to_chol_batched(raw[:, 16:37], 6)
                Q_ch_end = self._cayley_orth_batched(raw[:, 37:52], 6)
                eig_ch_end = torch.exp(torch.clamp(raw[:, 52:58], -3.0, 3.0))
                eig_ch_end = eig_ch_end * (6.0 / eig_ch_end.sum(dim=-1, keepdim=True).clamp_min(1e-6))
                rot_floor_diag = None
                h_jnt = raw[:, 58:93]
                amp_spec = raw[:, 93:123].view(B, 6, 5)
                gate_spec_raw = raw[:, 123:153].view(B, 6, 5)
            else:
                raw = self.hyper_head_3d(task_ctx).to(dtype=torch.float64)
                h_end = raw[:, :16]
                L_e_end, sigma_e_ch = self._tril_to_chol_batched(raw[:, 16:22], 3)
                Q_ch_end = self._cayley_orth_batched(raw[:, 22:25], 3)
                eig_ch_end = torch.exp(torch.clamp(raw[:, 25:28], -3.0, 3.0))
                eig_ch_end = eig_ch_end * (3.0 / eig_ch_end.sum(dim=-1, keepdim=True).clamp_min(1e-6))
                rot_floor_diag = F.softplus(raw[:, 28:31] + 0.5413) + 0.15  # (B, 3) 3D 视图不可观姿态保底方差
                h_jnt = raw[:, 31:66]
                amp_spec = raw[:, 66:96].view(B, 6, 5)
                gate_spec_raw = raw[:, 96:126].view(B, 6, 5)

            eta_lo = -8.0
            gate_spec = torch.sigmoid(gate_spec_raw)  # (B, 6, 5) in (0, 1)
            eta_spec_band = gate_spec * torch.exp(torch.clamp(amp_spec - 0.5, -6.0, 4.0))
            h34_gate_scalar = gate_spec[:, :, 3:5].mean(dim=(1, 2))  # (B,) 联动调制复合核 H34 权重
        else:
            # B3 消融：单共享超参头 + 去除显式 Sigmoid 频带门控 + 恢复 V11 下界 exp(-5.0)
            raw = self.hyper_head_shared(task_ctx).to(dtype=torch.float64)
            h_end = raw[:, :16]
            L_e6, sig_e6 = self._tril_to_chol_batched(raw[:, 16:37], 6)
            Q6 = self._cayley_orth_batched(raw[:, 37:52], 6)
            eig6 = torch.exp(torch.clamp(raw[:, 52:58], -3.0, 3.0))
            eig6 = eig6 * (6.0 / eig6.sum(dim=-1, keepdim=True).clamp_min(1e-6))
            Q3 = self._cayley_orth_batched(raw[:, 58:61], 3)
            h_jnt = raw[:, 61:96]
            amp_spec = raw[:, 96:126].view(B, 6, 5)
            if d_obs == 6:
                L_e_end, sigma_e_ch, Q_ch_end, eig_ch_end = L_e6, sig_e6, Q6, eig6
                rot_floor_diag = None
            else:
                L_raw3 = L_e6[:, :3, :3]
                L_e_end = L_raw3 * torch.sqrt(3.0 / torch.sum(L_raw3 ** 2, dim=(-2, -1), keepdim=True).clamp_min(1e-6))
                sigma_e_ch = L_e_end @ L_e_end.transpose(-1, -2)
                Q_ch_end = Q3
                eig_r3 = eig6[:, :3]
                eig_ch_end = eig_r3 * (3.0 / eig_r3.sum(dim=-1, keepdim=True).clamp_min(1e-6))
                rot_floor_diag = torch.diagonal(sig_e6[:, 3:, 3:], dim1=-2, dim2=-1)

            eta_lo = -5.0
            gate_spec = torch.ones((B, 6, 5), dtype=torch.float64, device=raw.device)
            eta_spec_band = torch.exp(torch.clamp(amp_spec - 0.5, -6.0, 4.0))
            h34_gate_scalar = torch.ones((B,), dtype=torch.float64, device=raw.device)

        ell_end = F.softplus(h_end[:, 0:6] - 0.5) + self.min_ell
        ell_dkl_end = F.softplus(h_end[:, 6] - 0.2) + 0.20
        w_ker_end = torch.softmax(h_end[:, 7:13], dim=-1)  # [Mat52, Mat32, DKL, H1, H2, H34]
        eta_r_end = torch.exp(torch.clamp(h_end[:, 13], eta_lo, 4.5))
        # Zone-2 刚体阻尼上限锁定 0.01（与 V11 方案 A 定标完全一致，杜绝向 E/R 泄漏）
        lam_g2 = torch.exp(torch.clamp(h_end[:, 14] - 6.0, -9.5, -4.605170185988091))
        lam_e = torch.exp(torch.clamp(h_end[:, 15] - 2.3, -7.0, 2.0))

        ell_jnt = F.softplus(h_jnt[:, 0:6] - 0.5) + self.min_ell
        ell_dkl_jnt = F.softplus(h_jnt[:, 6] - 0.2) + 0.20
        w_ker_jnt = torch.softmax(h_jnt[:, 7:13], dim=-1)
        eta_op_jnt = torch.exp(torch.clamp(h_jnt[:, 13] + 0.2, eta_lo, 5.0))
        Q_ch_jnt = self._cayley_orth_batched(h_jnt[:, 14:29], 6)
        eig_ch_jnt = torch.exp(torch.clamp(h_jnt[:, 29:35], -3.0, 3.0))
        eig_ch_jnt = eig_ch_jnt * (6.0 / eig_ch_jnt.sum(dim=-1, keepdim=True).clamp_min(1e-6))

        if self.use_view_softgate:
            # 将频带软门控的 3×/4× 开合度同步作用于复合核第 6 项（H34），保证双通道一致关闸
            w_mod = torch.ones_like(w_ker_end)
            w_mod[:, 5] = h34_gate_scalar
            w_ker_end = (w_ker_end * w_mod)
            w_ker_end = w_ker_end / w_ker_end.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            w_ker_jnt = (w_ker_jnt * w_mod)
            w_ker_jnt = w_ker_jnt / w_ker_jnt.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        return {
            "phi_sup": phi_sup,
            "phi_qry": phi_qry,
            "ell_end": ell_end,
            "ell_dkl_end": ell_dkl_end,
            "w_ker_end": w_ker_end,
            "eta_r_end": eta_r_end,
            "lam_g2": lam_g2,
            "lam_e": lam_e,
            "L_e_end": L_e_end,
            "Q_ch_end": Q_ch_end,
            "eig_ch_end": eig_ch_end,
            "sigma_e_ch": sigma_e_ch,
            "rot_floor_diag": rot_floor_diag,
            "ell_jnt": ell_jnt,
            "ell_dkl_jnt": ell_dkl_jnt,
            "w_ker_jnt": w_ker_jnt,
            "eta_op_jnt": eta_op_jnt,
            "Q_ch_jnt": Q_ch_jnt,
            "eig_ch_jnt": eig_ch_jnt,
            "eta_spec_band": eta_spec_band,
            "gate_spec": gate_spec,
            "h34_gate_scalar": h34_gate_scalar,
        }


class _HeteroscedasticNoiseNetV12(nn.Module):
    """批维神经异方差观测可靠性权重与查询过零齿隙调制头（1D 末端输出 + 严格掩码调和均值=1）。"""

    def __init__(self, d_ctx: int = 80, d_hid: int = 80) -> None:
        super().__init__()
        self.sup_weight_net = nn.Sequential(
            nn.Linear(22 + d_ctx, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Linear(d_hid, 32),
            nn.GELU(),
            nn.Linear(32, 1),  # 精简为纯末端可靠性 logit
        )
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
        batch: BatchedPreparedEpisodeV12,
        task_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nn_dtype = self.sup_weight_net[0].weight.dtype
        B, b_max, m_cond = batch.B, batch.b_max, batch.m_cond_max
        rep_sup = torch.gather(
            batch.repeat_dispersion_norm.to(dtype=nn_dtype), 1, batch.sup_unique_inv
        ).unsqueeze(-1)  # (B, b_max, 1)
        ctx_b = task_ctx.unsqueeze(1).expand(B, b_max, -1)
        x_sup = torch.cat(
            (
                batch.e_tilde.to(dtype=nn_dtype),
                batch.obs_dim_mask.to(dtype=nn_dtype),
                batch.radial_tangential_energy.to(dtype=nn_dtype),
                rep_sup,
                batch.leverage_joint_sup.to(dtype=nn_dtype).unsqueeze(-1),
                batch.zero_torque_proximity_sup.to(dtype=nn_dtype),
                ctx_b,
            ),
            dim=-1,
        )  # (B, b_max, 22 + D)
        raw_w = self.sup_weight_net(x_sup).squeeze(-1).to(dtype=torch.float64)  # (B, b_max)
        w_raw = torch.exp(1.4 * torch.tanh(raw_w))
        sup_mask = batch.sup_valid_mask  # (B, b_max) float64 (1.0/0.0)
        # 严格仅在有效支持槽位上执行调和均值归一化，填充槽位强制置精确 0.0！
        inv_mean = ((1.0 / w_raw) * sup_mask).sum(dim=1, keepdim=True) / sup_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_end = (w_raw * inv_mean) * sup_mask

        ctx_m = task_ctx.unsqueeze(1).expand(B, m_cond, -1)
        raw_zt = self.qry_zt_net(
            torch.cat((batch.zero_torque_proximity_qry.to(dtype=nn_dtype), ctx_m), dim=-1)
        ).squeeze(-1).to(dtype=torch.float64)
        zt_mult = torch.exp(0.45 * torch.tanh(raw_zt))
        return w_end, zt_mult


def _build_composite_kernel_blocks_batched(
    batch: BatchedPreparedEpisodeV12,
    phi_sup: torch.Tensor,     # (B, U, d_emb) k_dtype
    phi_qry: torch.Tensor,     # (B, M_cfg, d_emb) k_dtype
    ell: torch.Tensor,         # (B, 6) k_dtype
    ell_dkl: torch.Tensor,     # (B,) k_dtype
    w_ker: torch.Tensor,       # (B, 6) k_dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """批维 `(B, ...)` 六分量多粗糙度非平稳深度-物理全谐波复合核（训练态严格 IEEE FP32，审计态自动 FP64）。"""
    B, U = batch.B, batch.u_max
    M = batch.m_cfg_max
    dev = phi_sup.device
    kd = phi_sup.dtype

    u_mask_f = batch.u_valid_mask.to(dtype=kd)
    p13_abs = (batch.spec_1d_sup_u[:, :, :, :3].to(dtype=kd).abs() * u_mask_f[:, :, None, None])
    is_periodic = p13_abs.amax(dim=(1, 3)) < 1e-6  # (B, 6) bool

    d_ss_fin = batch.pair_du.to(dtype=kd)
    d_ss_per = torch.sqrt(torch.clamp(0.5 * (1.0 - batch.pair_cos_h[:, :, :, :, 0].to(dtype=kd)), min=0.0) + 1e-12)
    d_ss_hyb = torch.where(is_periodic[:, None, None, :], d_ss_per, d_ss_fin)
    du_ss = d_ss_hyb / ell[:, None, None, :]
    r_ss = torch.sqrt(torch.sum(du_ss ** 2, dim=-1) + 1e-12)
    s5_ss = math.sqrt(5.0) * r_ss
    k_mat52_ss = (1.0 + s5_ss + (5.0 / 3.0) * (r_ss ** 2)) * torch.exp(-s5_ss)
    s3_ss = math.sqrt(3.0) * r_ss
    k_mat32_ss = (1.0 + s3_ss) * torch.exp(-s3_ss)

    d_qs_fin = batch.qry_sup_du.to(dtype=kd)
    d_qs_per = torch.sqrt(torch.clamp(0.5 * (1.0 - batch.qry_sup_cos1.to(dtype=kd)), min=0.0) + 1e-12)
    d_qs_hyb = torch.where(is_periodic[:, None, None, :], d_qs_per, d_qs_fin)
    du_qs = d_qs_hyb / ell[:, None, None, :]
    r_qs = torch.sqrt(torch.sum(du_qs ** 2, dim=-1) + 1e-12)
    s5_qs = math.sqrt(5.0) * r_qs
    k_mat52_qs = (1.0 + s5_qs + (5.0 / 3.0) * (r_qs ** 2)) * torch.exp(-s5_qs)
    s3_qs = math.sqrt(3.0) * r_qs
    k_mat32_qs = (1.0 + s3_qs) * torch.exp(-s3_qs)

    inv_2l2 = 0.5 / (ell_dkl ** 2).view(B, 1, 1)
    d2_dkl_ss = torch.clamp(2.0 - 2.0 * torch.bmm(phi_sup, phi_sup.transpose(1, 2)), min=0.0)
    k_dkl_ss = torch.exp(-d2_dkl_ss * inv_2l2)
    d2_dkl_qs = torch.clamp(2.0 - 2.0 * torch.bmm(phi_qry, phi_sup.transpose(1, 2)), min=0.0)
    k_dkl_qs = torch.exp(-d2_dkl_qs * inv_2l2)

    k_h1_ss = torch.mean(batch.pair_cos_h[:, :, :, :, 0].to(dtype=kd), dim=-1)
    k_h2_ss = torch.mean(batch.pair_cos_h[:, :, :, :, 1].to(dtype=kd), dim=-1)
    k_h1_qs = torch.mean(batch.qry_sup_cos1.to(dtype=kd), dim=-1)
    k_h2_qs = torch.mean(batch.qry_sup_cos2.to(dtype=kd), dim=-1)

    h34_sup = batch.spec_1d_sup_u[:, :, :, 7:11].to(dtype=kd).reshape(B, U, 24)
    h34_qry = batch.spec_1d_qry_u[:, :, :, 7:11].to(dtype=kd).reshape(B, M, 24)
    k_h34_ss = torch.bmm(h34_sup, h34_sup.transpose(1, 2)) / 12.0
    k_h34_qs = torch.bmm(h34_qry, h34_sup.transpose(1, 2)) / 12.0

    w = w_ker[:, :, None, None]  # (B, 6, 1, 1)
    K_ss = (
        w[:, 0] * k_mat52_ss
        + w[:, 1] * k_mat32_ss
        + w[:, 2] * k_dkl_ss
        + w[:, 3] * k_h1_ss
        + w[:, 4] * k_h2_ss
        + w[:, 5] * k_h34_ss
    )
    K_qs = (
        w[:, 0] * k_mat52_qs
        + w[:, 1] * k_mat32_qs
        + w[:, 2] * k_dkl_qs
        + w[:, 3] * k_h1_qs
        + w[:, 4] * k_h2_qs
        + w[:, 5] * k_h34_qs
    )
    K_ss = 0.5 * (K_ss + K_ss.transpose(1, 2))
    k_qq_diag = torch.ones((B, M), dtype=kd, device=dev)
    return K_ss, K_qs, k_qq_diag


class _SpectralKroneckerREMLBlockV12:
    """批维 `(B, ...)` 全程 FP64 同时对角化 + 双层 Woodbury 异方差混合效应求解器（零 CPU 同步）。"""

    @staticmethod
    def _solve_domain_core_batched(
        *,
        y_obs: torch.Tensor,          # (B, b_max, d_obs) f64
        X_G: torch.Tensor,            # (B, b_max, d_obs, r_max) f64
        X_E: torch.Tensor,            # (B, b_max, d_obs, 24) f64
        sup_valid_mask: torch.Tensor, # (B, b_max) f64 (1/0)
        b_vec: torch.Tensor,          # (B,) long
        well_rank_vec: torch.Tensor,  # (B,) long
        valid_rank_vec: torch.Tensor, # (B,) long
        w_obs: torch.Tensor,          # (B, b_max) f64 (填充槽位精确为 0.0!)
        u_inv: torch.Tensor,          # (B, b_max) long
        u_max: int,
        K_ss: torch.Tensor,           # (B, U, U) f64
        K_qs: torch.Tensor,           # (B, M_cfg, U) f64
        k_qq_diag: torch.Tensor,      # (B, M_cfg) f64
        eta_r: torch.Tensor,          # (B,) f64
        L_e_ch: torch.Tensor,         # (B, d_obs, d_obs) f64
        Q_ch: torch.Tensor,           # (B, d_obs, d_obs) f64
        eig_ch: torch.Tensor,         # (B, d_obs) f64
        lam_g2: torch.Tensor,         # (B,) f64
        lam_e: torch.Tensor,          # (B,) f64
        p_nom_qry_u_m: torch.Tensor,  # (B, M_cfg, 3) f64
        Psi_J: torch.Tensor | None = None,               # (B, b_max, d_obs, D_J)
        Phi_J_qry_left: torch.Tensor | None = None,      # (B, M_cfg, 6, D_J)
        delta_nyst_qry_left: torch.Tensor | None = None, # (B, M_cfg, 6, 6)
        use_onestep_reml: bool = True,
        use_nnls_qp: bool = True,
        probe_kappa_only: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        B, b_max, d_obs = y_obs.shape
        r_max = X_G.shape[-1]
        d_e = X_E.shape[-1]
        m_cfg = K_qs.shape[1]
        dev = y_obs.device
        # 良态 I + ... 核矩阵与大维度 Woodbury (B_batch, C_J, L_J) 跟随 K_ss 精度（训练 IEEE-FP32 提速 13×，审计自动 FP64）；
        # 所有潜在病态回归/QP/协方差矩阵（H_GG, L_GG, Q_E, 24×24 NNLS-QP, H_tot, Sigma_GE_outer）始终锁死 FP64！
        kd = K_ss.dtype

        # 1. 白化算子 C_w = Q_ch^T L_e^{-1}, C_w_inv = L_e Q_ch
        eye_d = torch.eye(d_obs, dtype=torch.float64, device=dev).unsqueeze(0).expand(B, d_obs, d_obs)
        L_e_inv = torch.linalg.solve_triangular(L_e_ch, eye_d, upper=False)
        eig_ch_s = eig_ch.clamp_min(1e-6)
        C_w64 = torch.bmm(Q_ch.transpose(1, 2), L_e_inv)     # (B, d, d) f64
        C_w_inv64 = torch.bmm(L_e_ch, Q_ch)                  # (B, d, d) f64
        C_w = C_w64.to(dtype=kd)
        C_w_inv = C_w_inv64.to(dtype=kd)

        # 2. 唯一构型权重聚合 w_u（填充支撑槽位 w_obs==0，填充唯一槽位 w_u==0，零误差隔离！）
        w_obs_k = w_obs.to(dtype=kd)
        w_u = torch.zeros((B, u_max), dtype=kd, device=dev)
        w_u.scatter_add_(1, u_inv, w_obs_k)
        sqrt_wu = torch.sqrt(w_u.clamp_min(0.0))
        inv_sqrt_wu = torch.where(w_u > 1e-12, torch.rsqrt(w_u.clamp_min(1e-12)), torch.zeros_like(w_u))

        # 3. 批量 U x U Cholesky：B_batch = I + eta_c * W^{1/2} K_ss W^{1/2}（最小特征值 >= 1.0，严格良态！）
        eye_u = torch.eye(u_max, dtype=kd, device=dev).view(1, 1, u_max, u_max)
        K_scaled = (sqrt_wu[:, :, None] * K_ss) * sqrt_wu[:, None, :]
        eta_c = (eta_r.unsqueeze(-1) * eig_ch_s).to(dtype=kd)
        B_batch = eye_u + eta_c[:, :, None, None] * K_scaled[:, None, :, :]
        L_B = safe_cholesky_batched(B_batch, base_jitter=0.0)

        # 辅助算子 1：精确批量计算 V_cart^{-1} M（良态 Woodbury 精度形式）
        def apply_V_cart_inv(mat_bbdp: torch.Tensor) -> torch.Tensor:
            p_dim = mat_bbdp.shape[-1]
            Z = torch.einsum("bcd,bndp->bncp", C_w, mat_bbdp)
            WZ = w_obs_k[:, :, None, None] * Z
            S_u = torch.zeros((B, u_max, d_obs, p_dim), dtype=kd, device=dev)
            idx_exp = u_inv[:, :, None, None].expand(B, b_max, d_obs, p_dim)
            S_u.scatter_add_(1, idx_exp, WZ)
            S_norm = (inv_sqrt_wu[:, :, None, None] * S_u).permute(0, 2, 1, 3)  # (B, d_obs, U, P)
            B_inv_S = torch.cholesky_solve(S_norm, L_B)
            delta_u = (S_norm - B_inv_S).permute(0, 2, 1, 3) * inv_sqrt_wu[:, :, None, None]
            delta_b = torch.gather(delta_u, 1, idx_exp)
            Vinv_Z = WZ - w_obs_k[:, :, None, None] * delta_b
            return torch.einsum("bdc,bncp->bndp", C_w.transpose(1, 2), Vinv_Z)

        # 辅助算子 1B（仅用于 B7 两步冻结步 1）：纯异方差 D_het^{-1} M（FP64）
        def apply_D_het_inv_f64(mat_bbdp: torch.Tensor) -> torch.Tensor:
            Z = torch.einsum("bcd,bndp->bncp", C_w64, mat_bbdp)
            WZ = w_obs[:, :, None, None] * Z
            return torch.einsum("bdc,bncp->bndp", C_w64.transpose(1, 2), WZ)

        # 辅助算子 2：精确批量计算 K_cart(q_*, S) @ z（输入 kd -> 输出 kd）
        def apply_K_cart_qry_from_vcinv(vcinv_bbdp: torch.Tensor) -> torch.Tensor:
            p_dim = vcinv_bbdp.shape[-1]
            q_white = torch.einsum("bcd,bndp->bncp", C_w_inv.transpose(1, 2), vcinv_bbdp)
            g_u = torch.zeros((B, u_max, d_obs, p_dim), dtype=kd, device=dev)
            idx_exp = u_inv[:, :, None, None].expand(B, b_max, d_obs, p_dim)
            g_u.scatter_add_(1, idx_exp, q_white)
            h_q = eta_c[:, None, :, None] * torch.einsum("bmu,bucp->bmcp", K_qs, g_u)
            return torch.einsum("bdc,bmcp->bmdp", C_w_inv, h_q)

        # 4. 一次性批量应用 V_cart^{-1} 并执行双层良态 Block-Woodbury（C_J = I + Psi^T U 最小特征值 >= 1.0！）
        G_flat = X_G.reshape(B, b_max * d_obs, r_max)
        E_flat = X_E.reshape(B, b_max * d_obs, d_e)
        y_flat = y_obs.reshape(B, b_max * d_obs)

        has_op_jnt = Psi_J is not None and Psi_J.shape[-1] > 0
        if has_op_jnt:
            assert Psi_J is not None and Phi_J_qry_left is not None
            d_j = Psi_J.shape[-1]
            M_all = torch.cat((Psi_J, X_G.to(dtype=kd), X_E.to(dtype=kd), y_obs.to(dtype=kd).unsqueeze(-1)), dim=-1)
            Vc_all = apply_V_cart_inv(M_all)
            U_J_bd = Vc_all[:, :, :, :d_j]
            U_J = U_J_bd.reshape(B, b_max * d_obs, d_j)
            Vc_GEy_k = Vc_all[:, :, :, d_j:].reshape(B, b_max * d_obs, r_max + d_e + 1)
            Psi_flat = Psi_J.reshape(B, b_max * d_obs, d_j)

            eye_j = torch.eye(d_j, dtype=kd, device=dev).unsqueeze(0)
            C_J = eye_j + torch.bmm(Psi_flat.transpose(1, 2), U_J)
            C_J = 0.5 * (C_J + C_J.transpose(1, 2))
            L_J = safe_cholesky_batched(C_J, base_jitter=0.0)

            proj_GEy = torch.bmm(Psi_flat.transpose(1, 2), Vc_GEy_k)
            Vtot_GEy_k = Vc_GEy_k - torch.bmm(U_J, torch.cholesky_solve(proj_GEy, L_J))
            Vtot_GEy = Vtot_GEy_k.to(dtype=torch.float64)
            Vc_GEy = Vc_GEy_k.to(dtype=torch.float64)
            VG_reml = Vtot_GEy[:, :, :r_max]
            VE_reml = Vtot_GEy[:, :, r_max : r_max + d_e]
            Vy_reml = Vtot_GEy[:, :, -1]
        else:
            M_all = torch.cat((X_G.to(dtype=kd), X_E.to(dtype=kd), y_obs.to(dtype=kd).unsqueeze(-1)), dim=-1)
            Vc_all = apply_V_cart_inv(M_all)
            Vc_GEy_k = Vc_all.reshape(B, b_max * d_obs, r_max + d_e + 1)
            Vc_GEy = Vc_GEy_k.to(dtype=torch.float64)
            VG_reml = Vc_GEy[:, :, :r_max]
            VE_reml = Vc_GEy[:, :, r_max : r_max + d_e]
            Vy_reml = Vc_GEy[:, :, -1]
            U_J_bd = None
            U_J = None
            Psi_flat = None
            L_J = None

        # === 以下参数回归、Zone-2 阻尼、Schur 补与 24×24 NNLS-QP 100% 强制 FP64！ ===
        if use_onestep_reml:
            VG_est, VE_est, Vy_est = VG_reml, VE_reml, Vy_reml
        else:
            D_GEy = apply_D_het_inv_f64(torch.cat((X_G, X_E, y_obs.unsqueeze(-1)), dim=-1)).reshape(B, b_max * d_obs, r_max + d_e + 1)
            VG_est = D_GEy[:, :, :r_max]
            VE_est = D_GEy[:, :, r_max : r_max + d_e]
            Vy_est = D_GEy[:, :, -1]

        H_GG = torch.bmm(G_flat.transpose(1, 2), VG_est)
        H_GE = torch.bmm(G_flat.transpose(1, 2), VE_est)
        H_EE = torch.bmm(E_flat.transpose(1, 2), VE_est)
        g_G = torch.bmm(G_flat.transpose(1, 2), Vy_est.unsqueeze(-1)).squeeze(-1)
        g_E = torch.bmm(E_flat.transpose(1, 2), Vy_est.unsqueeze(-1)).squeeze(-1)

        r_idx = torch.arange(r_max, device=dev).unsqueeze(0)
        valid_g_mask = r_idx < valid_rank_vec.unsqueeze(1)
        zone2_g_mask = (r_idx >= well_rank_vec.unsqueeze(1)) & valid_g_mask
        diag_g = torch.diagonal(H_GG, dim1=-2, dim2=-1)
        tr_g = ((diag_g * valid_g_mask).sum(dim=1) / valid_rank_vec.to(torch.float64).clamp_min(1.0)).clamp_min(1e-12)
        n_z2 = zone2_g_mask.to(torch.float64).sum(dim=1)
        tr_g2 = ((diag_g * zone2_g_mask).sum(dim=1) / n_z2.clamp_min(1.0)).clamp_min(1e-12)
        pen_g = torch.where(zone2_g_mask, lam_g2.unsqueeze(1) * tr_g2.unsqueeze(1), torch.zeros_like(diag_g))
        reg_diag_g = torch.where(valid_g_mask, pen_g + 1e-11 * tr_g.unsqueeze(1), torch.ones_like(diag_g))
        H_GG_reg = 0.5 * (H_GG + H_GG.transpose(1, 2)) + torch.diag_embed(reg_diag_g)
        L_GG = safe_cholesky_batched(H_GG_reg, base_jitter=0.0)
        A_inv_GE = torch.cholesky_solve(H_GE, L_GG)
        A_inv_gG = torch.cholesky_solve(g_G.unsqueeze(-1), L_GG).squeeze(-1)

        diag_e = torch.diagonal(H_EE, dim1=-2, dim2=-1)
        tr_e = (diag_e.sum(dim=1) / float(max(d_e, 1))).clamp_min(1e-12)
        eye_e = torch.eye(d_e, dtype=torch.float64, device=dev).unsqueeze(0)
        Q_E = 0.5 * (H_EE + H_EE.transpose(1, 2)) - torch.bmm(H_GE.transpose(1, 2), A_inv_GE) + (lam_e * tr_e).view(B, 1, 1) * eye_e
        Q_E = 0.5 * (Q_E + Q_E.transpose(1, 2))
        c_E = g_E - torch.bmm(H_GE.transpose(1, 2), A_inv_gG.unsqueeze(-1)).squeeze(-1)

        if use_nnls_qp:
            theta_E = solve_nnls_qp_batched_gpu(Q_E, c_E)
        else:
            L_QE = safe_cholesky_batched(Q_E, base_jitter=1e-10)
            theta_E = torch.cholesky_solve(c_E.unsqueeze(-1), L_QE).squeeze(-1)

        gamma_G = (A_inv_gG - torch.bmm(A_inv_GE, theta_E.unsqueeze(-1)).squeeze(-1)) * valid_g_mask.to(dtype=torch.float64)

        res_fit_flat = (
            y_flat
            - torch.bmm(G_flat, gamma_G.unsqueeze(-1)).squeeze(-1)
            - torch.bmm(E_flat, theta_E.unsqueeze(-1)).squeeze(-1)
        )
        Vc_res_flat = (
            Vc_GEy[:, :, -1]
            - torch.bmm(Vc_GEy[:, :, :r_max], gamma_G.unsqueeze(-1)).squeeze(-1)
            - torch.bmm(Vc_GEy[:, :, r_max : r_max + d_e], theta_E.unsqueeze(-1)).squeeze(-1)
        )

        if has_op_jnt:
            assert Psi_flat is not None and U_J is not None and L_J is not None and U_J_bd is not None
            assert Phi_J_qry_left is not None
            z_J_hat_k = torch.cholesky_solve(
                torch.bmm(Psi_flat.transpose(1, 2), Vc_res_flat.to(dtype=kd).unsqueeze(-1)), L_J
            ).squeeze(-1)
            z_J_hat = z_J_hat_k.to(dtype=torch.float64)
            Vtot_res_flat = Vc_res_flat - torch.bmm(U_J, z_J_hat_k.unsqueeze(-1)).squeeze(-1).to(dtype=torch.float64)
        else:
            z_J_hat = None
            Vtot_res_flat = Vc_res_flat

        quad = torch.sum(res_fit_flat * Vtot_res_flat, dim=1).clamp_min(1e-12)

        if probe_kappa_only:
            v_bd = Vtot_res_flat.view(B, b_max, d_obs)
            lv = torch.bmm(v_bd, L_e_ch)
            inv_w_safe = torch.where(sup_valid_mask > 0.5, 1.0 / w_obs.clamp_min(1e-18), torch.zeros_like(w_obs))
            q_noise = torch.sum(inv_w_safe[:, :, None] * (lv ** 2), dim=(1, 2)).clamp_min(1e-12)
            q_sig = (quad - q_noise).clamp_min(1e-12)

            eye_u_b = torch.eye(u_max, dtype=kd, device=dev).view(1, 1, u_max, u_max).expand(B, d_obs, u_max, u_max)
            L_B_inv = torch.linalg.solve_triangular(L_B, eye_u_b, upper=False)
            n_obs_f = (b_vec * d_obs).to(dtype=torch.float64)
            tr_D_Vc = (b_vec.to(dtype=torch.float64) - float(u_max)) * float(d_obs) + torch.sum(L_B_inv.to(dtype=torch.float64) ** 2, dim=(1, 2, 3))
            if has_op_jnt:
                assert U_J_bd is not None and L_J is not None
                d_j = U_J_bd.shape[-1]
                rsqrt_w_safe = torch.where(sup_valid_mask > 0.5, torch.rsqrt(w_obs.clamp_min(1e-18)), torch.zeros_like(w_obs)).to(dtype=kd)
                lu_j = torch.einsum("bcd,bndk->bnck", L_e_ch.to(dtype=kd).transpose(1, 2), U_J_bd) * rsqrt_w_safe[:, :, None, None]
                M_j = torch.linalg.solve_triangular(L_J, lu_j.reshape(B, b_max * d_obs, d_j).transpose(1, 2), upper=False)
                tr_D_Vtot = (tr_D_Vc - torch.sum(M_j.to(dtype=torch.float64) ** 2, dim=(1, 2))).clamp(min=1.0)
                tr_D_Vtot = torch.minimum(tr_D_Vtot, (n_obs_f - 1.0).clamp_min(1.0))
            else:
                tr_D_Vtot = torch.minimum(tr_D_Vc.clamp(min=1.0), (n_obs_f - 1.0).clamp_min(1.0))

            n_eff = (n_obs_f - well_rank_vec.to(dtype=torch.float64)).clamp_min(2.0)
            df_noise = (tr_D_Vtot * (n_eff / n_obs_f)).clamp(min=1.0)
            df_noise = torch.minimum(df_noise, (n_eff - 1.0).clamp_min(1.0))
            df_sig = (n_eff - df_noise).clamp_min(1.0)
            kappa_raw = (q_sig / df_sig) / (q_noise / df_noise)
            return {"kappa_reml": kappa_raw}

        n_obs_f = (b_vec * d_obs).to(dtype=torch.float64)
        nu_eff = (n_obs_f - well_rank_vec.to(dtype=torch.float64) - torch.minimum(b_vec, torch.full_like(b_vec, d_e)).to(dtype=torch.float64)).clamp_min(1.0)
        sigma2_reml = quad / nu_eff

        r_cart_cfg = apply_K_cart_qry_from_vcinv(Vtot_res_flat.to(dtype=kd).view(B, b_max, d_obs, 1)).squeeze(-1).to(dtype=torch.float64)

        rhs_k = (K_qs * sqrt_wu[:, None, :]).transpose(1, 2).unsqueeze(1).expand(B, d_obs, u_max, m_cfg)
        sol_k = torch.linalg.solve_triangular(L_B, rhs_k, upper=False)
        red_k = torch.sum(sol_k ** 2, dim=2)
        var_r_white = torch.clamp(eta_c[:, :, None] * (k_qq_diag[:, None, :] - eta_c[:, :, None] * red_k), min=1e-6)
        tot_white_var = (var_r_white + 1.0).transpose(1, 2).to(dtype=torch.float64)
        cov_krig_cfg = torch.einsum("bac,bmc,bdc->bmad", C_w_inv64, tot_white_var, C_w_inv64) * sigma2_reml[:, None, None, None]

        r_jnt_op_left = None
        cov_jnt_op_left = None
        inv_d6_k = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=kd, device=dev)
        if has_op_jnt:
            assert z_J_hat is not None and U_J_bd is not None and L_J is not None and Phi_J_qry_left is not None
            d_j = z_J_hat.shape[-1]
            r_jnt_op_left = torch.einsum("bmdk,bk->bmd", Phi_J_qry_left, z_J_hat.to(dtype=kd)).to(dtype=torch.float64)
            kc_psi_tcp = apply_K_cart_qry_from_vcinv(U_J_bd)
            kc_psi_tcp6 = torch.zeros((B, m_cfg, 6, d_j), dtype=kd, device=dev)
            kc_psi_tcp6[:, :, :d_obs, :] = kc_psi_tcp
            p_exp = p_nom_qry_u_m.to(dtype=kd).unsqueeze(-1).expand(B, m_cfg, 3, d_j)
            kc_dp = kc_psi_tcp6[:, :, :3, :] + torch.cross(p_exp, kc_psi_tcp6[:, :, 3:, :], dim=2)
            kc_psi_target = torch.cat((kc_dp, kc_psi_tcp6[:, :, 3:, :]), dim=2) * inv_d6_k.view(1, 1, 6, 1)
            phi_j_eff = Phi_J_qry_left - kc_psi_target
            rhs_j = phi_j_eff.reshape(B, m_cfg * 6, d_j).transpose(1, 2)
            w_q = torch.linalg.solve_triangular(L_J, rhs_j, upper=False).view(B, d_j, m_cfg, 6)
            cov_jnt_op_left = sigma2_reml[:, None, None, None] * torch.einsum("bkmc,bkmd->bmcd", w_q, w_q).to(dtype=torch.float64)
            if delta_nyst_qry_left is not None:
                cov_jnt_op_left = cov_jnt_op_left + sigma2_reml[:, None, None, None] * delta_nyst_qry_left.to(dtype=torch.float64)

        d_tot = r_max + d_e
        if use_onestep_reml:
            Vtot_GE_flat_k = torch.cat((VG_reml, VE_reml), dim=-1).to(dtype=kd)
            kc_x_obs = apply_K_cart_qry_from_vcinv(Vtot_GE_flat_k.view(B, b_max, d_obs, d_tot))
            kc_x_6 = torch.zeros((B, m_cfg, 6, d_tot), dtype=kd, device=dev)
            kc_x_6[:, :, :d_obs, :] = kc_x_obs
            p_exp_x = p_nom_qry_u_m.to(dtype=kd).unsqueeze(-1).expand(B, m_cfg, 3, d_tot)
            kx_dp = kc_x_6[:, :, :3, :] + torch.cross(p_exp_x, kc_x_6[:, :, 3:, :], dim=2)
            k_tot_vinv_x_left = (torch.cat((kx_dp, kc_x_6[:, :, 3:, :]), dim=2) * inv_d6_k.view(1, 1, 6, 1)).to(dtype=torch.float64)
            if has_op_jnt:
                assert Psi_flat is not None and Phi_J_qry_left is not None
                psi_vtot_x = torch.bmm(Psi_flat.transpose(1, 2), Vtot_GE_flat_k)
                k_tot_vinv_x_left = k_tot_vinv_x_left + torch.einsum("bmdk,bkp->bmdp", Phi_J_qry_left, psi_vtot_x).to(dtype=torch.float64)
        else:
            k_tot_vinv_x_left = torch.zeros((B, m_cfg, 6, d_tot), dtype=torch.float64, device=dev)

        H_tot = torch.zeros((B, d_tot, d_tot), dtype=torch.float64, device=dev)
        H_tot[:, :r_max, :r_max] = H_GG_reg
        H_tot[:, :r_max, r_max:] = H_GE
        H_tot[:, r_max:, :r_max] = H_GE.transpose(1, 2)
        H_tot[:, r_max:, r_max:] = 0.5 * (H_EE + H_EE.transpose(1, 2)) + (lam_e * tr_e).view(B, 1, 1) * eye_e
        L_tot = safe_cholesky_batched(H_tot, base_jitter=0.0)
        Sigma_GE_outer = sigma2_reml[:, None, None] * torch.cholesky_inverse(L_tot)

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
    def solve_domain_batched(
        *,
        y_obs: torch.Tensor,
        X_G: torch.Tensor,
        X_E: torch.Tensor,
        sup_valid_mask: torch.Tensor,
        b_vec: torch.Tensor,
        well_rank_vec: torch.Tensor,
        valid_rank_vec: torch.Tensor,
        w_obs: torch.Tensor,
        u_inv: torch.Tensor,
        u_max: int,
        K_ss: torch.Tensor,
        K_qs: torch.Tensor,
        k_qq_diag: torch.Tensor,
        eta_r: torch.Tensor,
        L_e_ch: torch.Tensor,
        Q_ch: torch.Tensor,
        eig_ch: torch.Tensor,
        lam_g2: torch.Tensor,
        lam_e: torch.Tensor,
        p_nom_qry_u_m: torch.Tensor,
        Psi_J: torch.Tensor | None = None,
        Phi_J_qry_left: torch.Tensor | None = None,
        delta_nyst_qry_left: torch.Tensor | None = None,
        use_onestep_reml: bool = True,
        use_nnls_qp: bool = True,
        use_reml_snr_calibration: bool = True,
        kappa_min: float = 0.05,
        kappa_max: float = 3.0,
    ) -> dict[str, torch.Tensor | None]:
        B, _, d_obs = y_obs.shape
        eta_eff = eta_r
        psi_eff = Psi_J
        phi_eff = Phi_J_qry_left
        delta_eff = delta_nyst_qry_left
        kappa_used = torch.ones((B,), dtype=torch.float64, device=y_obs.device)

        if use_reml_snr_calibration:
            eligible = (b_vec * d_obs) >= (well_rank_vec + 12)
            if bool(eligible.any()):
                with torch.no_grad():
                    probe = _SpectralKroneckerREMLBlockV12._solve_domain_core_batched(
                        y_obs=y_obs,
                        X_G=X_G,
                        X_E=X_E,
                        sup_valid_mask=sup_valid_mask,
                        b_vec=b_vec,
                        well_rank_vec=well_rank_vec,
                        valid_rank_vec=valid_rank_vec,
                        w_obs=w_obs,
                        u_inv=u_inv,
                        u_max=u_max,
                        K_ss=K_ss,
                        K_qs=K_qs,
                        k_qq_diag=k_qq_diag,
                        eta_r=eta_r,
                        L_e_ch=L_e_ch,
                        Q_ch=Q_ch,
                        eig_ch=eig_ch,
                        lam_g2=lam_g2,
                        lam_e=lam_e,
                        p_nom_qry_u_m=p_nom_qry_u_m,
                        Psi_J=Psi_J,
                        Phi_J_qry_left=Phi_J_qry_left,
                        delta_nyst_qry_left=delta_nyst_qry_left,
                        use_onestep_reml=use_onestep_reml,
                        use_nnls_qp=use_nnls_qp,
                        probe_kappa_only=True,
                    )
                    kappa_raw = probe["kappa_reml"]
                    assert kappa_raw is not None
                    kappa_clamped = torch.clamp(kappa_raw, min=kappa_min, max=kappa_max)
                    kappa_used = torch.where(eligible, kappa_clamped, torch.ones_like(kappa_clamped))
                    sqrt_kappa = torch.sqrt(kappa_used)
                eta_eff = eta_r * kappa_used
                if Psi_J is not None:
                    psi_eff = Psi_J * sqrt_kappa.to(dtype=Psi_J.dtype).view(B, 1, 1, 1)
                if Phi_J_qry_left is not None:
                    phi_eff = Phi_J_qry_left * sqrt_kappa.to(dtype=Phi_J_qry_left.dtype).view(B, 1, 1, 1)
                if delta_nyst_qry_left is not None:
                    delta_eff = delta_nyst_qry_left * kappa_used.to(dtype=delta_nyst_qry_left.dtype).view(B, 1, 1, 1)

        out = _SpectralKroneckerREMLBlockV12._solve_domain_core_batched(
            y_obs=y_obs,
            X_G=X_G,
            X_E=X_E,
            sup_valid_mask=sup_valid_mask,
            b_vec=b_vec,
            well_rank_vec=well_rank_vec,
            valid_rank_vec=valid_rank_vec,
            w_obs=w_obs,
            u_inv=u_inv,
            u_max=u_max,
            K_ss=K_ss,
            K_qs=K_qs,
            k_qq_diag=k_qq_diag,
            eta_r=eta_eff,
            L_e_ch=L_e_ch,
            Q_ch=Q_ch,
            eig_ch=eig_ch,
            lam_g2=lam_g2,
            lam_e=lam_e,
            p_nom_qry_u_m=p_nom_qry_u_m,
            Psi_J=psi_eff,
            Phi_J_qry_left=phi_eff,
            delta_nyst_qry_left=delta_eff,
            use_onestep_reml=use_onestep_reml,
            use_nnls_qp=use_nnls_qp,
            probe_kappa_only=False,
        )
        out["kappa_used"] = kappa_used
        return out


class ECNREMLModelV12(V12ModelBase):
    """V12 主力冠军架构：双视图自适应软门控批维 GPU 并行神经 REML 网络（~320K 参数）。

    支持全部发表主系统级消融 `B1`–`B9` 与内部研究细粒度消融 `I1`–`I3` 受控开关：
    - `B1` (`use_quotient_equivariance=False`)：联动关闭 Pitman 商空间等变白化与逆还原；
    - `B2` (`use_variogram_gat=False`)：关闭稀疏变差图 GAT 与 12D 听诊器，退化为逐点残差 FFN；
    - `B3` (`use_view_softgate=False`)：关闭 6D/3D 视图解耦超参头与自适应软门控（V12 核心创新验证）；
    - `B4` (`use_dkl_branch=False, use_multi_roughness_h34=False`)：关闭非平稳 DKL 与多粗糙度/3×4× 复合核；
    - `B5` (`use_adjoint_operator_kernel=False`)：关闭算子值伴随推前核；
    - `B6` (`use_heteroscedastic_noise=False`)：关闭异方差噪声与过零齿隙调制头；
    - `B7` (`use_onestep_reml=False`)：关闭一步联合 REML，退化为同核+同 QP 两步参数冻结；
    - `B8` (`use_nnls_qp=False`)：关闭 24D 非负凸二次规划，退化为无约束岭回归；
    - `B9` (`use_reml_snr_calibration=False`)：关闭 Harville–MacKay 在线 REML 证据校准；
    - `I1` (`use_multi_roughness_h34=False`)、`I2` (`use_dkl_branch=False`)、`I3` (`max_nyst_landmarks=40`)。
    """

    route_name: str = "ec_nreml_v12"

    def __init__(
        self,
        d_model: int = 80,
        d_emb: int = 24,
        n_gat_layers: int = 2,
        n_film_layers: int = 3,
        min_ell: float = 0.06,
        max_nyst_landmarks: int = 160,
        use_quotient_equivariance: bool = True,
        use_variogram_gat: bool = True,
        use_view_softgate: bool = True,
        use_dkl_branch: bool = True,
        use_multi_roughness_h34: bool = True,
        use_adjoint_operator_kernel: bool = True,
        use_heteroscedastic_noise: bool = True,
        use_onestep_reml: bool = True,
        use_nnls_qp: bool = True,
        use_reml_snr_calibration: bool = True,
        kappa_min: float = 0.05,
        kappa_max: float = 3.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_emb = int(d_emb)
        self.max_nyst_landmarks = int(max_nyst_landmarks)
        self.use_quotient_equivariance = bool(use_quotient_equivariance)
        self.use_variogram_gat = bool(use_variogram_gat)
        self.use_view_softgate = bool(use_view_softgate)
        self.use_dkl_branch = bool(use_dkl_branch)
        self.use_multi_roughness_h34 = bool(use_multi_roughness_h34)
        self.use_adjoint_operator_kernel = bool(use_adjoint_operator_kernel)
        self.use_heteroscedastic_noise = bool(use_heteroscedastic_noise)
        self.use_onestep_reml = bool(use_onestep_reml)
        self.use_nnls_qp = bool(use_nnls_qp)
        self.use_reml_snr_calibration = bool(use_reml_snr_calibration)
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)

        self.variogram_gat = _SparseVariogramGATV12(
            d_model=self.d_model,
            n_heads=4,
            n_layers=n_gat_layers,
            use_variogram_gat=self.use_variogram_gat,
        )
        self.deep_kernel_net = _FiLMDeepKernelNetV12(
            d_ctx=self.d_model,
            d_hid=self.d_model,
            d_emb=self.d_emb,
            n_film_layers=n_film_layers,
            min_ell=min_ell,
            use_view_softgate=self.use_view_softgate,
        )
        self.noise_net = _HeteroscedasticNoiseNetV12(d_ctx=self.d_model, d_hid=self.d_model)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.variogram_gat, self.deep_kernel_net, self.noise_net)

    def _build_adjoint_joint_operator_basis_batched(
        self,
        *,
        batch: BatchedPreparedEpisodeV12,
        K_ss_j: torch.Tensor,         # (B, U, U) f64
        K_qs_j: torch.Tensor,         # (B, M_cfg, U) f64
        k_qq_j: torch.Tensor,         # (B, M_cfg) f64
        Q_ch_jnt: torch.Tensor,       # (B, 6, 6) f64
        eig_ch_jnt: torch.Tensor,     # (B, 6) f64
        eta_op_jnt: torch.Tensor,     # (B,) f64
        eta_spec_band: torch.Tensor,  # (B, 6, 5) f64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """批维严格 FP64 伴随推前算子值深度核基 Psi_J / Phi_J_qry_left 与 Nyström 方差补全项。"""
        B, b_max, d_obs, _ = batch.A_tcp_sup.shape
        m_cfg = batch.m_cfg_max
        dev = K_ss_j.device
        kd = K_ss_j.dtype

        m_cap = min(self.max_nyst_landmarks, batch.m_ind_max)
        lm_idx = batch.lm_indices_160[:, :m_cap]
        lm_mask = batch.lm_valid_mask[:, :m_cap].to(dtype=kd)
        u_mask = batch.u_valid_mask.to(dtype=kd)

        b_idx_m = torch.arange(B, device=dev).view(B, 1, 1)
        K_mm = K_ss_j[b_idx_m, lm_idx.unsqueeze(2), lm_idx.unsqueeze(1)]
        K_mm = 0.5 * (K_mm + K_mm.transpose(1, 2))
        K_mm_masked = K_mm * (lm_mask[:, :, None] * lm_mask[:, None, :]) + torch.diag_embed((1.0 - lm_mask) + 1e-4 * lm_mask)
        L_mm = safe_cholesky_batched(K_mm_masked, base_jitter=0.0)

        K_ms = K_ss_j[torch.arange(B, device=dev).view(B, 1), lm_idx, :]
        K_ms = K_ms * (lm_mask[:, :, None] * u_mask[:, None, :])
        K_mq = torch.gather(K_qs_j, 2, lm_idx.unsqueeze(1).expand(B, m_cfg, m_cap)).transpose(1, 2)
        K_mq = K_mq * lm_mask[:, :, None]

        F_sup = torch.linalg.solve_triangular(L_mm, K_ms, upper=False).transpose(1, 2)
        F_qry = torch.linalg.solve_triangular(L_mm, K_mq, upper=False).transpose(1, 2)
        F_sup = F_sup * (u_mask[:, :, None] * lm_mask[:, None, :])
        F_qry = F_qry * lm_mask[:, None, :]

        sqrt_sig = torch.sqrt(torch.clamp(eta_op_jnt.unsqueeze(-1) * eig_ch_jnt, min=1e-8)).to(dtype=kd)
        L_sig_j = Q_ch_jnt.to(dtype=kd) * sqrt_sig[:, None, :]
        a_tcp_k = batch.A_tcp_sup.to(dtype=kd)
        a_qry_k = batch.A_qry_left_u.to(dtype=kd)
        B_sup = torch.einsum("bndj,bjk->bndk", a_tcp_k, L_sig_j)
        B_qry = torch.einsum("bmdj,bjk->bmdk", a_qry_k, L_sig_j)

        sup_mask_k = batch.sup_valid_mask.to(dtype=kd)
        F_sup_b = torch.gather(F_sup, 1, batch.sup_unique_inv.unsqueeze(-1).expand(B, b_max, m_cap))
        F_sup_b = F_sup_b * sup_mask_k[:, :, None]
        Psi_nyst = (F_sup_b[:, :, None, :, None] * B_sup[:, :, :, None, :]).reshape(B, b_max, d_obs, m_cap * 6)
        Phi_nyst = (F_qry[:, :, None, :, None] * B_qry[:, :, :, None, :]).reshape(B, m_cfg, 6, m_cap * 6)

        rem_var = torch.clamp(k_qq_j - torch.sum(F_qry ** 2, dim=-1), min=0.0)
        delta_nyst = rem_var[:, :, None, None] * torch.matmul(B_qry, B_qry.transpose(-1, -2))

        rep_counts = torch.tensor([3, 2, 2, 2, 2], dtype=torch.long, device=dev)
        eta_rep = torch.repeat_interleave(eta_spec_band, rep_counts, dim=2)
        active_spec = (eta_rep > 0.0).to(dtype=kd)
        sqrt_spec = active_spec * torch.sqrt(torch.clamp(eta_rep, min=1e-12)).to(dtype=kd)

        spec_sup_u = batch.spec_1d_sup_u.to(dtype=kd) * sqrt_spec[:, None, :, :]
        spec_sup_b = torch.gather(
            spec_sup_u.reshape(B, batch.u_max, 66),
            1,
            batch.sup_unique_inv.unsqueeze(-1).expand(B, b_max, 66),
        ).reshape(B, b_max, 6, 11) * sup_mask_k[:, :, None, None]
        spec_qry_u = batch.spec_1d_qry_u.to(dtype=kd) * sqrt_spec[:, None, :, :]

        Psi_spec = (a_tcp_k[:, :, :, :, None] * spec_sup_b[:, :, None, :, :]).reshape(B, b_max, d_obs, 66)
        Phi_spec = (a_qry_k[:, :, :, :, None] * spec_qry_u[:, :, None, :, :]).reshape(B, m_cfg, 6, 66)

        Psi_J = torch.cat((Psi_nyst, Psi_spec), dim=-1)
        Phi_J = torch.cat((Phi_nyst, Phi_spec), dim=-1)
        return Psi_J, Phi_J, delta_nyst

    def forward_batch(self, batch: BatchedPreparedEpisodeV12) -> BatchedModelOutputV12:
        B = batch.B
        d_obs = batch.d_obs
        m_cfg = batch.m_cfg_max
        dev = batch.y_tcp.device

        # 1. 前端神经网络（默认严格 IEEE FP32，审计模式自动随权重升至 FP64）
        task_ctx, _ = self.variogram_gat(batch)
        hp = self.deep_kernel_net(batch, task_ctx)

        # 严格单因素/系统级核与频带消融掩码（B4 / I1 / I2）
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
            ).unsqueeze(0)
            w_e = hp["w_ker_end"] * ker_mask
            hp["w_ker_end"] = w_e / w_e.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            w_j = hp["w_ker_jnt"] * ker_mask
            hp["w_ker_jnt"] = w_j / w_j.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        if not self.use_multi_roughness_h34:
            spec_mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float64, device=dev).view(1, 1, 5)
            hp["eta_spec_band"] = hp["eta_spec_band"] * spec_mask

        if self.use_heteroscedastic_noise:
            w_end, zt_mult = self.noise_net(batch, task_ctx)
        else:
            w_end = batch.sup_valid_mask.clone()  # 有效点 1.0，填充点精确 0.0
            zt_mult = torch.ones((B, batch.m_cond_max), dtype=torch.float64, device=dev)

        # 2. 模块 4 求解器：良态大核 (K_ss, L_mm, B_batch, C_J, L_J) 跟随权重精度（训练 IEEE-FP32 / 审计 FP64），
        #    全部回归/Schur/24×24 QP/认知协方差/层 5 恢复始终锁死 FP64！
        kd = self.variogram_gat.node_in[0].weight.dtype
        K_ss_e, K_qs_e, k_qq_e = _build_composite_kernel_blocks_batched(
            batch,
            hp["phi_sup"].to(dtype=kd),
            hp["phi_qry"].to(dtype=kd),
            hp["ell_end"].to(dtype=kd),
            hp["ell_dkl_end"].to(dtype=kd),
            hp["w_ker_end"].to(dtype=kd),
        )
        Psi_J = None
        Phi_J_qry_left = None
        delta_nyst_left = None
        if self.use_adjoint_operator_kernel:
            K_ss_j, K_qs_j, k_qq_j = _build_composite_kernel_blocks_batched(
                batch,
                hp["phi_sup"].to(dtype=kd),
                hp["phi_qry"].to(dtype=kd),
                hp["ell_jnt"].to(dtype=kd),
                hp["ell_dkl_jnt"].to(dtype=kd),
                hp["w_ker_jnt"].to(dtype=kd),
            )
            Psi_J, Phi_J_qry_left, delta_nyst_left = self._build_adjoint_joint_operator_basis_batched(
                batch=batch,
                K_ss_j=K_ss_j,
                K_qs_j=K_qs_j,
                k_qq_j=k_qq_j,
                Q_ch_jnt=hp["Q_ch_jnt"],
                eig_ch_jnt=hp["eig_ch_jnt"],
                eta_op_jnt=hp["eta_op_jnt"],
                eta_spec_band=hp["eta_spec_band"],
            )

        sol_end = _SpectralKroneckerREMLBlockV12.solve_domain_batched(
            y_obs=batch.y_tcp,
            X_G=batch.X_G_tcp,
            X_E=batch.X_E_tcp,
            sup_valid_mask=batch.sup_valid_mask,
            b_vec=batch.b_vec,
            well_rank_vec=batch.well_rank_vec,
            valid_rank_vec=batch.valid_rank_vec,
            w_obs=w_end,
            u_inv=batch.sup_unique_inv,
            u_max=batch.u_max,
            K_ss=K_ss_e,
            K_qs=K_qs_e,
            k_qq_diag=k_qq_e,
            eta_r=hp["eta_r_end"],
            L_e_ch=hp["L_e_end"],
            Q_ch=hp["Q_ch_end"],
            eig_ch=hp["eig_ch_end"],
            lam_g2=hp["lam_g2"],
            lam_e=hp["lam_e"],
            p_nom_qry_u_m=batch.p_nom_qry_u_m,
            Psi_J=Psi_J,
            Phi_J_qry_left=Phi_J_qry_left,
            delta_nyst_qry_left=delta_nyst_left,
            use_onestep_reml=self.use_onestep_reml,
            use_nnls_qp=self.use_nnls_qp,
            use_reml_snr_calibration=self.use_reml_snr_calibration,
            kappa_min=self.kappa_min,
            kappa_max=self.kappa_max,
        )

        # 3. 合成查询 6D 残差均值与 6×6 预测协方差
        if d_obs == 6:
            r_end_tcp = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = sol_end["cov_krig_cfg"]
        else:
            assert sol_end["r_mean_cfg"] is not None and sol_end["cov_krig_cfg"] is not None
            r_end_tcp = torch.zeros((B, m_cfg, 6), dtype=torch.float64, device=dev)
            r_end_tcp[:, :, :3] = sol_end["r_mean_cfg"]
            cov_krig_tcp6 = torch.zeros((B, m_cfg, 6, 6), dtype=torch.float64, device=dev)
            cov_krig_tcp6[:, :, :3, :3] = sol_end["cov_krig_cfg"]
            rot_diag = hp["rot_floor_diag"]
            assert rot_diag is not None
            rot_var = (sol_end["sigma2_reml"].unsqueeze(-1) * (1.0 + sol_end["eta_r"].unsqueeze(-1)) * rot_diag)  # (B, 3)
            cov_krig_tcp6[:, :, 3, 3] = rot_var[:, 0:1]
            cov_krig_tcp6[:, :, 4, 4] = rot_var[:, 1:2]
            cov_krig_tcp6[:, :, 5, 5] = rot_var[:, 2:3]

        r_end_left = tcp_bal_to_left_phys_torch(r_end_tcp, batch.p_nom_qry_u_m)
        cov_krig_left = tcp_bal_cov_to_left_phys_cov_torch(cov_krig_tcp6, batch.p_nom_qry_u_m)
        if sol_end["r_jnt_op_left"] is not None:
            r_end_left = r_end_left + sol_end["r_jnt_op_left"]
        if sol_end["cov_jnt_op_left"] is not None:
            cov_krig_left = cov_krig_left + sol_end["cov_jnt_op_left"]

        q_idx_cov = batch.query_indices.view(B, batch.m_cond_max, 1, 1).expand(B, batch.m_cond_max, 6, 6)
        cov_krig_cond = torch.gather(cov_krig_left, 1, q_idx_cov)

        # 精确 Universal Kriging 有效趋势矩阵前推外包络认知协方差
        Phi_GE_qry = torch.cat((batch.Phi_G_red_qry, batch.Phi_E_bal_qry), dim=-1)  # (B, m_cond, 6, d_tot)
        d_tot = Phi_GE_qry.shape[-1]
        k_vinv_x = sol_end["K_tot_Vinv_X_left"]
        assert k_vinv_x is not None
        q_idx_x = batch.query_indices.view(B, batch.m_cond_max, 1, 1).expand(B, batch.m_cond_max, 6, d_tot)
        Phi_GE_eff = Phi_GE_qry - torch.gather(k_vinv_x, 1, q_idx_x)
        cov_epi_end = torch.einsum("bmij,bjk,bmlk->bmil", Phi_GE_eff, sol_end["Sigma_GE_outer"], Phi_GE_eff)
        cov_end_cond = cov_krig_cond + cov_epi_end

        gate_stats = {
            "mean_h34_gate": hp["h34_gate_scalar"].detach(),
            "mean_spec_gate": hp["gate_spec"].mean(dim=(1, 2)).detach(),
            "eta_r_end": hp["eta_r_end"].detach(),
            "eta_op_jnt": hp["eta_op_jnt"].detach(),
            "kappa_reml": sol_end["kappa_used"].detach(),
        }

        return restore_from_quotient_batched_v12(
            batch,
            gamma_g_end=sol_end["gamma_G"],
            theta_e_end=sol_end["theta_E"],
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            zero_torque_cov_mult=zt_mult,
            gate_stats=gate_stats,
        )


CHAMPION_EC_NREML_V12_KWARGS: dict[str, Any] = {
    "d_model": 80,
    "d_emb": 24,
    "n_gat_layers": 2,
    "n_film_layers": 3,
    "min_ell": 0.06,
    "max_nyst_landmarks": 160,
    "use_quotient_equivariance": True,
    "use_variogram_gat": True,
    "use_view_softgate": True,
    "use_dkl_branch": True,
    "use_multi_roughness_h34": True,
    "use_adjoint_operator_kernel": True,
    "use_heteroscedastic_noise": True,
    "use_onestep_reml": True,
    "use_nnls_qp": True,
    "use_reml_snr_calibration": True,
    "kappa_min": 0.05,
    "kappa_max": 3.0,
}

CHAMPION_EC_NREML_V12_TRAIN_CONFIG: dict[str, Any] = {
    "epochs": 16,
    "episodes_per_epoch": 7420,
    "micro_batch_per_view": 10,  # 每步严格 10×pose6d + 10×pos3d = 20 均衡优化步
    "lr": 7.5e-4,
    "weight_decay": 2.5e-4,
    "grad_clip": 1.5,
    "warmup_ratio": 0.08,
    "min_lr_ratio": 0.02,
    "top_k_full_val": 2,
}


__all__ = [
    "CHAMPION_EC_NREML_V12_KWARGS",
    "CHAMPION_EC_NREML_V12_TRAIN_CONFIG",
    "ECNREMLModelV12",
    "configure_strict_ieee_fp32",
]
