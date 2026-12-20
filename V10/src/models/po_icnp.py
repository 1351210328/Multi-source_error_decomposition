"""路线 3：PO-ICNP — 物理算子引导的多通道等变上下文元分析 Transformer（~180K 参数）。

核心理论与文献谱系：
- Yang et al. (2023, PNAS) In-Context Operator Networks (ICON) + Nguyen & Grover (2022, ICML) Transformer Neural Processes (TNP)；
- Deng et al. (2021, ICCV) Vector Neurons（多通道 1-齐次等变向量值流）；
- von Oswald et al. (2023, ICML) Mesa-Optimization（上下文预条件 Gauss-Newton 拟二阶步）；
- Bruinsma et al. (2021) Gaussian Neural Processes (GNP) 结构化正定协方差解码。

核心架构与严格数学性质：
1. 4 层同构双流等变块（d_ctrl=64, 4 heads, C=16 等变向量值通道）：
   - 0-齐次控制流：完整 Pre-LN 多头自注意/交叉注意 + 混合拓扑相对几何偏置 + SwiGLU FFN；
   - 1-齐次多通道向量值流：全程零 LayerNorm、零偏置、零非齐次激活，仅由 0-齐次注意力权重、0-齐次门控与
     无偏置通道混合矩阵推进，跨 4 层严格保持机器精度尺度与刚体平移等变及零残差保零；
2. 每层 Block Gauss-Seidel 交替残差剥离（彻底杜绝流 A 与流 B 重复解释同一残差）：
   - 步骤 A（流 A）：显式构造并 Cholesky 求逆 66D/54D 物理块 Gauss-Newton 曲率矩阵（Zone-1 刚体严格零阻尼），
     执行拟二阶更新 + 24D/12D 非负投影 + 精确条件刚体修正；
   - 步骤 B（流 B）：立刻扣除流 A 新解并做 Zone-1 正交补投影，转 TCP 中心送入 16 通道等变值流；
     `full` 双编码器视图下先从关节偏差中扣除流 A 刚更新出的零偏与驱动弹性再送入编码器流，彻底零弹性泄漏！
3. GNP 风格协方差解码器：融合流 A 终层逆曲率、终层注意力有效样本数倒数 1/N_eff、局部残差经验二阶矩、
   混合拓扑最近邻距离与过零齿隙调制，经低秩+对角正定结构输出 6×6 协方差。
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
    project_zone1_orth_vec,
    restore_from_quotient_v10,
    safe_cholesky,
    solve_nnls_qp_diff,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)


class _RelGeoBiasMLP(nn.Module):
    """基于混合拓扑距离与机械圆周谐波相位差的多尺度可学习温度 0-齐次相对几何注意偏置编码器。"""

    def __init__(self, n_heads: int = 4, use_high_harmonics_aniso: bool = False) -> None:
        super().__init__()
        self.use_high_harmonics_aniso = bool(use_high_harmonics_aniso)
        # 基础输入：hybrid_dist(1) + du(6) + cos1(6) + sin1(6) + cos2(6) + sin2(6) = 31
        # 高阶扩展：+ cos3(6) + sin3(6) + cos4(6) + sin4(6) = 55
        in_dim = 55 if self.use_high_harmonics_aniso else 31
        hid_dim = 48 if self.use_high_harmonics_aniso else 32
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, n_heads),
        )
        # 多尺度初始温度，兼顾密集 b=512 局部锐利插值与稀疏 b=8 全局平滑
        init_log = torch.linspace(1.5, 3.6, steps=n_heads)
        self.log_dist_temp = nn.Parameter(init_log)
        if self.use_high_harmonics_aniso:
            # 逐轴各向异性距离衰减温度（H, 6），精准适配 6 轴关节刚度与残差空间频宽差异
            self.log_axis_temp = nn.Parameter(torch.linspace(0.5, 2.5, steps=n_heads).unsqueeze(-1).expand(n_heads, 6).clone())

    def forward(
        self,
        rel_feat: torch.Tensor,
        hybrid_dist: torch.Tensor,
        pair_du: torch.Tensor | None = None,
    ) -> torch.Tensor:
        temp = torch.exp(torch.clamp(self.log_dist_temp, -1.0, 4.5))  # (H,)
        bias = self.net(rel_feat) - temp[None, None, :] * hybrid_dist.unsqueeze(-1)
        if self.use_high_harmonics_aniso and pair_du is not None:
            t_ax = torch.exp(torch.clamp(self.log_axis_temp, -1.5, 4.0))  # (H, 6)
            aniso = torch.einsum("ijc,hc->ijh", torch.abs(pair_du), t_ax) / 6.0
            bias = bias - aniso
        return bias.permute(2, 0, 1)


class _DualStreamEquivariantLayer(nn.Module):
    """单层 0/1-齐次双流等变块（0-齐次控制流 Pre-LN Transformer + 16 通道 1-齐次等变向量值流）。"""

    def __init__(self, d_ctrl: int = 64, n_heads: int = 4, c_val: int = 16) -> None:
        super().__init__()
        self.d_ctrl = d_ctrl
        self.n_heads = n_heads
        self.d_head = d_ctrl // n_heads
        self.c_val = c_val

        # 步骤 A 控制头：从支持构型控制流与全局上下文生成逐点置信权与相对阻尼
        self.sup_w_head = nn.Linear(d_ctrl + 6, 2)  # [末端可靠性, 关节可靠性]
        self.damp_head = nn.Linear(d_ctrl, 3)       # [lam_g2, lam_e_end, lam_e_jnt]
        nn.init.zeros_(self.sup_w_head.weight)
        nn.init.zeros_(self.sup_w_head.bias)
        nn.init.zeros_(self.damp_head.weight)
        nn.init.zeros_(self.damp_head.bias)

        # 残差形态回注 0-齐次控制流（仅吃归一化残差幅值与方向，严格 0-齐次）
        self.res_inject = nn.Linear(6, d_ctrl)

        # 0-齐次支持自注意与查询交叉注意
        self.norm_s1 = nn.LayerNorm(d_ctrl)
        self.q_s = nn.Linear(d_ctrl, d_ctrl)
        self.k_s = nn.Linear(d_ctrl, d_ctrl)
        self.v_s = nn.Linear(d_ctrl, d_ctrl)
        self.o_s = nn.Linear(d_ctrl, d_ctrl)
        self.norm_s2 = nn.LayerNorm(d_ctrl)
        self.ffn_s = nn.Sequential(nn.Linear(d_ctrl, d_ctrl * 2), nn.SiLU(), nn.Linear(d_ctrl * 2, d_ctrl))

        self.norm_q1 = nn.LayerNorm(d_ctrl)
        self.q_q = nn.Linear(d_ctrl, d_ctrl)
        self.k_q = nn.Linear(d_ctrl, d_ctrl)
        self.v_q = nn.Linear(d_ctrl, d_ctrl)
        self.o_q = nn.Linear(d_ctrl, d_ctrl)
        self.norm_q2 = nn.LayerNorm(d_ctrl)
        self.ffn_q = nn.Sequential(nn.Linear(d_ctrl, d_ctrl * 2), nn.SiLU(), nn.Linear(d_ctrl * 2, d_ctrl))

        # 0-齐次等变值流门控与多头凸混合权重
        self.gate_s = nn.Sequential(nn.Linear(d_ctrl, c_val), nn.Sigmoid())
        self.gate_q = nn.Sequential(nn.Linear(d_ctrl, c_val), nn.Sigmoid())
        self.head_to_chan_s = nn.Linear(d_ctrl, c_val * n_heads)
        self.head_to_chan_q = nn.Linear(d_ctrl, c_val * n_heads)

        # 1-齐次严格无偏置向量值流通道混合矩阵（严禁偏置与 LayerNorm！）
        self.val_in_lift = nn.Linear(1, c_val, bias=False)
        self.val_mix_s = nn.Linear(c_val, c_val, bias=False)
        self.val_mix_q = nn.Linear(c_val, c_val, bias=False)
        self.val_to_6d = nn.Linear(c_val, 1, bias=False)
        nn.init.normal_(self.val_in_lift.weight, std=0.25)
        nn.init.orthogonal_(self.val_mix_s.weight, gain=0.6)
        nn.init.orthogonal_(self.val_mix_q.weight, gain=0.6)
        nn.init.normal_(self.val_to_6d.weight, std=0.1)

    def predict_mesa_controls(
        self,
        h_sup_u: torch.Tensor,         # (U, D)
        u_inv: torch.Tensor,           # (b,)
        zero_prox_sup: torch.Tensor,   # (b, 6)
        c_phys: torch.Tensor,          # (D,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """由 0-齐次控制流生成流 A 物理块 Gauss-Newton 步所需的置信权与相对阻尼。"""
        h_b = h_sup_u[u_inv]
        raw_w = self.sup_w_head(torch.cat((h_b, zero_prox_sup), dim=-1)).to(dtype=torch.float64)
        lw_e = 1.2 * torch.tanh(raw_w[:, 0])
        lw_e = lw_e - torch.mean(lw_e)
        w_end = torch.exp(lw_e)
        lw_j = 1.2 * torch.tanh(raw_w[:, 1])
        lw_j = lw_j - torch.mean(lw_j)
        w_jnt = torch.exp(lw_j)

        dp = self.damp_head(c_phys + torch.mean(h_sup_u, dim=0)).to(dtype=torch.float64)
        lam_g2 = torch.exp(torch.clamp(dp[0] - 2.3, -7.0, 2.0))
        lam_e_end = torch.exp(torch.clamp(dp[1] - 2.3, -7.0, 2.0))
        lam_e_jnt = torch.exp(torch.clamp(dp[2] - 2.5, -7.0, 2.0))
        return w_end, w_jnt, lam_g2, lam_e_end, lam_e_jnt

    def forward(
        self,
        h_sup: torch.Tensor,          # (U, D) float32
        h_qry: torch.Tensor,          # (M_cfg, D) float32
        v_sup: torch.Tensor,          # (U, C, 6) float64（1-齐次等变向量流）
        v_qry: torch.Tensor,          # (M_cfg, C, 6) float64
        peeled_res_u: torch.Tensor,   # (U, 6) float64（已扣 G/E 并 Zone-1 正交的纯残差）
        bias_ss: torch.Tensor,        # (H, U, U) float32
        bias_qs: torch.Tensor,        # (H, M_cfg, U) float32
        active_3d_only: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_cnt = h_sup.shape[0]
        m_cfg = h_qry.shape[0]
        scale = 1.0 / math.sqrt(self.d_head)

        # 1) 将当前层纯残差的 0-齐次归一化形态注入支持控制流（保留尺度与刚体不变性）
        res_rms = torch.sqrt(torch.mean(peeled_res_u ** 2) + 1e-18)
        res_dir = (peeled_res_u / res_rms).to(dtype=h_sup.dtype)
        h_sup = h_sup + 0.25 * self.res_inject(res_dir)

        # 2) 支持构型 0-齐次多头自注意力
        hs_n = self.norm_s1(h_sup)
        qs = self.q_s(hs_n).view(u_cnt, self.n_heads, self.d_head).permute(1, 0, 2)
        ks = self.k_s(hs_n).view(u_cnt, self.n_heads, self.d_head).permute(1, 0, 2)
        vs = self.v_s(hs_n).view(u_cnt, self.n_heads, self.d_head).permute(1, 0, 2)
        attn_ss = torch.softmax(torch.bmm(qs, ks.transpose(-1, -2)) * scale + bias_ss, dim=-1)  # (H, U, U)
        hs_agg = torch.bmm(attn_ss, vs).permute(1, 0, 2).reshape(u_cnt, self.d_ctrl)
        h_sup = h_sup + self.o_s(hs_agg)
        h_sup = h_sup + self.ffn_s(self.norm_s2(h_sup))

        # 3) 查询构型 0-齐次多头交叉注意力（零查询负载输入！）
        hq_n = self.norm_q1(h_qry)
        hs_kv = self.norm_s1(h_sup)
        qq = self.q_q(hq_n).view(m_cfg, self.n_heads, self.d_head).permute(1, 0, 2)
        kq = self.k_q(hs_kv).view(u_cnt, self.n_heads, self.d_head).permute(1, 0, 2)
        vq = self.v_q(hs_kv).view(u_cnt, self.n_heads, self.d_head).permute(1, 0, 2)
        attn_qs = torch.softmax(torch.bmm(qq, kq.transpose(-1, -2)) * scale + bias_qs, dim=-1)  # (H, M_cfg, U)
        hq_agg = torch.bmm(attn_qs, vq).permute(1, 0, 2).reshape(m_cfg, self.d_ctrl)
        h_qry = h_qry + self.o_q(hq_agg)
        h_qry = h_qry + self.ffn_q(self.norm_q2(h_qry))

        # 4) 1-齐次 16 通道等变向量值流推进（无偏置、无 LayerNorm、严格 1-齐次保零）
        w_lift = self.val_in_lift.weight.to(dtype=torch.float64).squeeze(-1)  # (C,)
        v_inject = peeled_res_u.unsqueeze(1) * w_lift[None, :, None]          # (U, C, 6)
        v_sup_in = v_sup + v_inject

        # 支持流等变聚合：先按头聚合 (H, U, C, 6)，再经 0-齐次每通道头权重凸混合 -> 无偏置通道混合
        a_ss64 = attn_ss.to(dtype=torch.float64)
        vs_heads = torch.einsum("hij,jcd->hicd", a_ss64, v_sup_in)  # (H, U, C, 6)
        hc_s = torch.softmax(
            self.head_to_chan_s(h_sup).view(u_cnt, self.c_val, self.n_heads), dim=-1
        ).to(dtype=torch.float64)  # (U, C, H)
        vs_comb = torch.einsum("hicd,ich->icd", vs_heads, hc_s)     # (U, C, 6)
        gs = self.gate_s(h_sup).to(dtype=torch.float64).unsqueeze(-1)
        w_ms = self.val_mix_s.weight.to(dtype=torch.float64)
        v_sup_new = v_sup_in + gs * torch.einsum("oc,icd->iod", w_ms, vs_comb)

        # 查询流等变交叉聚合
        a_qs64 = attn_qs.to(dtype=torch.float64)
        vq_heads = torch.einsum("hmj,jcd->hmcd", a_qs64, v_sup_new)  # (H, M_cfg, C, 6)
        hc_q = torch.softmax(
            self.head_to_chan_q(h_qry).view(m_cfg, self.c_val, self.n_heads), dim=-1
        ).to(dtype=torch.float64)  # (M_cfg, C, H)
        vq_comb = torch.einsum("hmcd,mch->mcd", vq_heads, hc_q)      # (M_cfg, C, 6)
        gq = self.gate_q(h_qry).to(dtype=torch.float64).unsqueeze(-1)
        w_mq = self.val_mix_q.weight.to(dtype=torch.float64)
        v_qry_new = v_qry + gq * torch.einsum("oc,mcd->mod", w_mq, vq_comb)

        # 无偏置读出 6D TCP 中心残差（3D 视图严格清零后 3 维旋转通道）
        w_out = self.val_to_6d.weight.to(dtype=torch.float64).squeeze(0)  # (C,)
        r_sup_u = torch.einsum("c,ucd->ud", w_out, v_sup_new)
        r_qry_u = torch.einsum("c,mcd->md", w_out, v_qry_new)
        if active_3d_only:
            mask3 = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=r_sup_u.device)
            r_sup_u = r_sup_u * mask3
            r_qry_u = r_qry_u * mask3

        attn_qs_mean = torch.mean(a_qs64, dim=0)  # (M_cfg, U)，供终层 GNP 协方差解码器复用
        return h_sup, h_qry, v_sup_new, v_qry_new, r_sup_u, r_qry_u, attn_qs_mean


class _GNPCovarianceHead(nn.Module):
    """GNP 风格 0-齐次结构化正定协方差调制头（低秩+对角 Cholesky + 过零齿隙调制）。"""

    def __init__(self, d_ctrl: int = 64) -> None:
        super().__init__()
        # 查询特征：H_qry(64) + knn_dist(8) + inv_neff(1) = 73 -> 6 维对角倍率 + 6x2 低秩因子 = 18
        self.cov_mod = nn.Sequential(
            nn.Linear(d_ctrl + 9, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 18),
        )
        self.qry_zt_net = nn.Sequential(
            nn.Linear(6 + d_ctrl, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.cov_mod[-1].weight)
        nn.init.zeros_(self.cov_mod[-1].bias)
        nn.init.zeros_(self.qry_zt_net[-1].weight)
        nn.init.zeros_(self.qry_zt_net[-1].bias)

    def forward(
        self,
        h_qry: torch.Tensor,
        qry_knn_dist: torch.Tensor,
        inv_neff: torch.Tensor,
        zero_prox_qry: torch.Tensor,
        c_phys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_cfg = h_qry.shape[0]
        m_cond = zero_prox_qry.shape[0]
        x = torch.cat((h_qry, qry_knn_dist, inv_neff.to(dtype=h_qry.dtype).unsqueeze(-1)), dim=-1)
        out = self.cov_mod(x).to(dtype=torch.float64)
        diag_scale = F.softplus(out[:, :6] + 0.5413) + 0.15    # (M_cfg, 6)
        low_rank = 0.25 * torch.tanh(out[:, 6:]).view(m_cfg, 6, 2)
        raw_zt = self.qry_zt_net(
            torch.cat((zero_prox_qry, c_phys.unsqueeze(0).expand(m_cond, -1)), dim=-1)
        ).squeeze(-1).to(dtype=torch.float64)
        zt_mult = torch.exp(0.45 * torch.tanh(raw_zt))
        return diag_scale, low_rank, zt_mult


class POICNPModelV10(V10ModelBase):
    """路线 3：物理算子引导的多通道等变上下文元分析 Transformer（`PO-ICNP`）。"""

    route_name: str = "po_icnp"

    def __init__(
        self,
        n_layers: int = 4,
        d_ctrl: int = 64,
        n_heads: int = 4,
        c_val: int = 16,
        decouple_domain_layers: bool = False,
        use_high_harmonics_aniso: bool = False,
        use_heteroscedastic_weights: bool = True,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.c_val = c_val
        self.decouple_domain_layers = bool(decouple_domain_layers)
        self.use_high_harmonics_aniso = bool(use_high_harmonics_aniso)
        self.use_heteroscedastic_weights = bool(use_heteroscedastic_weights)
        # 支持/查询控制流入口编码器（严格零查询负载）
        self.sup_enc = nn.Sequential(
            nn.Linear(16 + 30 + 5, d_ctrl),
            nn.LayerNorm(d_ctrl),
            nn.GELU(),
        )
        self.qry_enc = nn.Sequential(
            nn.Linear(30 + 8 + 5, d_ctrl),
            nn.LayerNorm(d_ctrl),
            nn.GELU(),
        )
        self.phys_ctx_enc = nn.Sequential(
            nn.Linear(135, d_ctrl),
            nn.LayerNorm(d_ctrl),
            nn.GELU(),
        )
        self.rel_bias = _RelGeoBiasMLP(n_heads=n_heads, use_high_harmonics_aniso=use_high_harmonics_aniso)
        self.layers = nn.ModuleList([
            _DualStreamEquivariantLayer(d_ctrl=d_ctrl, n_heads=n_heads, c_val=c_val)
            for _ in range(n_layers)
        ])
        self.jnt_layers = (
            nn.ModuleList([
                _DualStreamEquivariantLayer(d_ctrl=d_ctrl, n_heads=n_heads, c_val=c_val)
                for _ in range(n_layers)
            ])
            if self.decouple_domain_layers
            else None
        )
        self.cov_head = _GNPCovarianceHead(d_ctrl=d_ctrl)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        mods: list[nn.Module] = [self.sup_enc, self.qry_enc, self.phys_ctx_enc, self.rel_bias, *self.layers, self.cov_head]
        if self.jnt_layers is not None:
            mods.extend(self.jnt_layers)
        return tuple(mods)

    @staticmethod
    def _gauss_newton_mesa_step(
        *,
        y_target: torch.Tensor,       # (b, d_obs) 扣除当前函数流后的参数目标
        X_G: torch.Tensor,            # (b, d_obs, r_g)
        X_E: torch.Tensor,            # (b, d_obs, d_e)
        well_rank: int,
        w_obs: torch.Tensor,          # (b,)
        lam_g2: torch.Tensor,
        lam_e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """流 A：上下文预条件物理块 Gauss-Newton 拟二阶步 + 非负锥投影 + 精确条件刚体修正。"""
        b, d_obs = y_target.shape
        r_g = X_G.shape[-1]
        d_e = X_E.shape[-1]
        n_rows = b * d_obs
        dev = y_target.device

        sw = torch.sqrt(w_obs.unsqueeze(-1).expand(b, d_obs).reshape(n_rows))
        GW = X_G.reshape(n_rows, r_g) * sw[:, None]
        EW = X_E.reshape(n_rows, d_e) * sw[:, None]
        yW = y_target.reshape(n_rows) * sw

        H_GG = GW.T @ GW if r_g > 0 else torch.zeros((0, 0), dtype=torch.float64, device=dev)
        H_GE = GW.T @ EW if r_g > 0 else torch.zeros((0, d_e), dtype=torch.float64, device=dev)
        H_EE = EW.T @ EW
        g_G = GW.T @ yW if r_g > 0 else torch.zeros((0,), dtype=torch.float64, device=dev)
        g_E = EW.T @ yW

        tr_e = torch.clamp(torch.trace(H_EE) / max(d_e, 1), min=1e-12)
        H_EE_reg = 0.5 * (H_EE + H_EE.T) + (lam_e * tr_e) * torch.eye(d_e, dtype=torch.float64, device=dev)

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
            H_GG_reg = H_GG
            A_inv_GE = torch.zeros((0, d_e), dtype=torch.float64, device=dev)
            A_inv_gG = torch.zeros((0,), dtype=torch.float64, device=dev)

        # 显式 66D 块曲率 Schur 补 + 精确可微 KKT 非负弹性二次规划 + 精确条件刚体回代
        S_E = 0.5 * (H_EE_reg - H_GE.T @ A_inv_GE + (H_EE_reg - H_GE.T @ A_inv_GE).T)
        c_E = g_E - H_GE.T @ A_inv_gG
        theta_E = solve_nnls_qp_diff(S_E, c_E)
        gamma_G = A_inv_gG - A_inv_GE @ theta_E if r_g > 0 else torch.zeros((0,), dtype=torch.float64, device=dev)

        # 返回块曲率矩阵 H_GN 供终层协方差前推
        d_tot = r_g + d_e
        H_GN = torch.zeros((d_tot, d_tot), dtype=torch.float64, device=dev)
        if r_g > 0:
            H_GN[:r_g, :r_g] = H_GG_reg
            H_GN[:r_g, r_g:] = H_GE
            H_GN[r_g:, :r_g] = H_GE.T
        H_GN[r_g:, r_g:] = H_EE_reg
        return gamma_G, theta_E, H_GN

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        gr, eb, phys = ep.gr, ep.eb, ep.phys
        dev = phys.y_work_norm.device
        b, u_cnt, m_cfg, m_cond = phys.b, phys.u_cnt, phys.m_cfg, phys.m_cond

        # 构造 0-齐次控制流初始 Token 与相对几何注意偏置
        dq_u = gr.dq_enc_norm_u if gr.dq_enc_norm_u is not None else torch.zeros((u_cnt, 6), device=dev)
        h_sup = self.sup_enc(
            torch.cat(
                (
                    gr.e_tilde_u,
                    gr.repeat_dispersion_norm.unsqueeze(-1),
                    gr.radial_tangential_u,
                    gr.leverage_G_u.unsqueeze(-1),
                    dq_u,
                    gr.cfg_feat_sup_u,
                    gr.budget_visibility_vec.unsqueeze(0).expand(u_cnt, -1),
                ),
                dim=-1,
            )
        )
        h_qry = self.qry_enc(
            torch.cat(
                (
                    gr.cfg_feat_qry_u,
                    gr.qry_knn_hybrid_dist,
                    gr.budget_visibility_vec.unsqueeze(0).expand(m_cfg, -1),
                ),
                dim=-1,
            )
        )
        c_phys = self.phys_ctx_enc(
            torch.cat(
                (
                    gr.svd_G_norm,
                    eb.svd_E_norm,
                    eb.principal_angle_cos_GE,
                    eb.load_excitation_vec,
                    gr.band_power_ratio.reshape(-1),
                    gr.band_aliasing_cond.reshape(-1),
                    gr.budget_visibility_vec,
                ),
                dim=0,
            )
        )

        rel_ss_parts = [
            gr.pair_hybrid_dist.unsqueeze(-1),
            gr.pair_du,
            gr.pair_cos_h[:, :, :, 0],
            gr.pair_sin_h[:, :, :, 0],
            gr.pair_cos_h[:, :, :, 1],
            gr.pair_sin_h[:, :, :, 1],
        ]
        rel_qs_parts = [
            gr.qry_sup_hybrid_dist.unsqueeze(-1),
            gr.qry_sup_du,
            gr.qry_sup_cos1,
            gr.qry_sup_sin1,
            gr.qry_sup_cos2,
            gr.qry_sup_sin2,
        ]
        if self.use_high_harmonics_aniso:
            # 精确三角恒等式构造 3x/4x 机械圆周谐波相位差（零查询负载、严格 0-齐次）
            s3_s, c3_s = gr.spec_1d_sup_u[:, :, 7], gr.spec_1d_sup_u[:, :, 8]
            s4_s, c4_s = gr.spec_1d_sup_u[:, :, 9], gr.spec_1d_sup_u[:, :, 10]
            s3_q, c3_q = gr.spec_1d_qry_u[:, :, 7], gr.spec_1d_qry_u[:, :, 8]
            s4_q, c4_q = gr.spec_1d_qry_u[:, :, 9], gr.spec_1d_qry_u[:, :, 10]
            rel_ss_parts.extend([
                c3_s[:, None, :] * c3_s[None, :, :] + s3_s[:, None, :] * s3_s[None, :, :],
                s3_s[:, None, :] * c3_s[None, :, :] - c3_s[:, None, :] * s3_s[None, :, :],
                c4_s[:, None, :] * c4_s[None, :, :] + s4_s[:, None, :] * s4_s[None, :, :],
                s4_s[:, None, :] * c4_s[None, :, :] - c4_s[:, None, :] * s4_s[None, :, :],
            ])
            rel_qs_parts.extend([
                c3_q[:, None, :] * c3_s[None, :, :] + s3_q[:, None, :] * s3_s[None, :, :],
                s3_q[:, None, :] * c3_s[None, :, :] - c3_q[:, None, :] * s3_s[None, :, :],
                c4_q[:, None, :] * c4_s[None, :, :] + s4_q[:, None, :] * s4_s[None, :, :],
                s4_q[:, None, :] * c4_s[None, :, :] - c4_q[:, None, :] * s4_s[None, :, :],
            ])
        rel_ss = torch.cat(rel_ss_parts, dim=-1)
        rel_qs = torch.cat(rel_qs_parts, dim=-1)
        bias_ss = self.rel_bias(rel_ss, gr.pair_hybrid_dist, gr.pair_du)
        bias_qs = self.rel_bias(rel_qs, gr.qry_sup_hybrid_dist, gr.qry_sup_du)

        # 物理算子系统（TCP 中心均衡坐标）与单通道伴随提升算子（将笛卡尔残差严格 1-齐次映射至关节流形）
        d_obs, y_tcp, xg_tcp, xe_tcp, q_g1_tcp = build_tcp_obs_system(phys)
        u_inv = phys.sup_unique_inv
        cnt_u = torch.zeros((u_cnt,), dtype=torch.float64, device=dev)
        cnt_u.scatter_add_(0, u_inv, torch.ones((b,), dtype=torch.float64, device=dev))
        cnt_u = torch.clamp(cnt_u, min=1.0)

        a_tcp_sup, _ = build_adjoint_tcp_mrad_torch(phys)  # (b, d_obs, 6)
        a_tcp_sup_u = a_tcp_sup[phys.sup_unique_first_idx]  # (U, d_obs, 6)
        # 预计算每唯一支持构型的阻尼伴随伪逆 A_pinv_u [U, 6, d_obs]（纯运动学零参数，严格 1-齐次保零）
        a_gram_u = a_tcp_sup_u @ a_tcp_sup_u.transpose(-1, -2)  # (U, d_obs, d_obs)
        tr_au = torch.clamp(torch.diagonal(a_gram_u, dim1=-2, dim2=-1).mean(dim=-1), min=1e-6)
        eye_d_u = torch.eye(d_obs, dtype=torch.float64, device=dev).unsqueeze(0)
        L_au = safe_cholesky(0.5 * (a_gram_u + a_gram_u.transpose(-1, -2)) + (0.05 * tr_au)[:, None, None] * eye_d_u)
        a_pinv_u = torch.cholesky_solve(a_tcp_sup_u, L_au).transpose(-1, -2)  # (U, 6, d_obs)

        # 双编码器关节域物理设计阵（若 full 视图）
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None
            assert phys.tau_drv_bal_sup is not None and phys.tanh_drv_bal_sup is not None
            X_G_j = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0).expand(b, 6, 6)
            X_E_j = torch.zeros((b, 6, 12), dtype=torch.float64, device=dev)
            j_idx = torch.arange(6, device=dev)
            X_E_j[:, j_idx, j_idx] = phys.tau_drv_bal_sup
            X_E_j[:, j_idx, 6 + j_idx] = phys.tanh_drv_bal_sup

        # 初始化 1-齐次 16 通道等变值流与当前残差预测
        v_sup_end = torch.zeros((u_cnt, self.c_val, 6), dtype=torch.float64, device=dev)
        v_qry_end = torch.zeros((m_cfg, self.c_val, 6), dtype=torch.float64, device=dev)
        r_sup_end = torch.zeros((u_cnt, 6), dtype=torch.float64, device=dev)
        r_qry_end = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)

        v_sup_jnt = torch.zeros((u_cnt, self.c_val, 6), dtype=torch.float64, device=dev)
        v_qry_jnt = torch.zeros((m_cfg, self.c_val, 6), dtype=torch.float64, device=dev)
        r_sup_jnt = torch.zeros((u_cnt, 6), dtype=torch.float64, device=dev)
        r_qry_jnt = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)

        h_sup_j = h_sup
        h_qry_j = h_qry

        gamma_G = torch.zeros((phys.valid_rank,), dtype=torch.float64, device=dev)
        theta_E = torch.zeros((phys.d_e_end,), dtype=torch.float64, device=dev)
        H_GN_end = torch.eye(phys.valid_rank + phys.d_e_end, dtype=torch.float64, device=dev)
        w_end_last = torch.ones((b,), dtype=torch.float64, device=dev)
        attn_qs_last = torch.full((m_cfg, u_cnt), 1.0 / max(u_cnt, 1), dtype=torch.float64, device=dev)

        dq0_jnt = None
        theta_E_jnt = None
        H_GN_jnt = None
        w_jnt_last = torch.ones((b,), dtype=torch.float64, device=dev)
        attn_qs_j_last = attn_qs_last

        # 多层 Block Gauss-Seidel 交替残差剥离（支持末端域与关节域解耦独立权重）
        for l_idx, layer in enumerate(self.layers):
            jnt_layer = self.jnt_layers[l_idx] if self.jnt_layers is not None else layer
            w_end, w_jnt, lam_g2, lam_e_end, lam_e_jnt = layer.predict_mesa_controls(
                h_sup, u_inv, eb.zero_torque_proximity_sup, c_phys
            )
            if not self.use_heteroscedastic_weights:
                w_end = torch.ones((b,), dtype=torch.float64, device=dev)
                w_jnt = torch.ones((b,), dtype=torch.float64, device=dev)
            w_end_last = w_end
            w_jnt_last = w_jnt

            # --- 步骤 A（末端流 A）：扣除当前函数流（单通道含伴随推前关节残差）后的物理块 Gauss-Newton 步 ---
            if not phys.has_dual_encoder:
                r_j_sup_tcp = torch.einsum("bdj,bj->bd", a_tcp_sup, r_sup_jnt[u_inv])
                y_for_ge = y_tcp - r_sup_end[u_inv, :d_obs] - r_j_sup_tcp
            else:
                y_for_ge = y_tcp - r_sup_end[u_inv, :d_obs]
            gamma_G, theta_E, H_GN_end = self._gauss_newton_mesa_step(
                y_target=y_for_ge,
                X_G=xg_tcp,
                X_E=xe_tcp,
                well_rank=phys.well_rank,
                w_obs=w_end,
                lam_g2=lam_g2,
                lam_e=lam_e_end,
            )

            # --- 步骤 B（末端流 B）：立刻重算扣除 G/E 后的纯残差 + Zone-1 正交补投影 ---
            res_ge_flat = (
                y_tcp.reshape(-1)
                - (xg_tcp.reshape(-1, phys.valid_rank) @ gamma_G if phys.valid_rank > 0 else 0.0)
                - xe_tcp.reshape(-1, phys.d_e_end) @ theta_E
            )
            res_ge_orth = project_zone1_orth_vec(res_ge_flat, q_g1_tcp).view(b, d_obs)
            res_u_6 = torch.zeros((u_cnt, 6), dtype=torch.float64, device=dev)
            w_u = torch.zeros((u_cnt,), dtype=torch.float64, device=dev)
            w_u.scatter_add_(0, u_inv, w_end)
            res_u_6[:, :d_obs].scatter_add_(0, u_inv[:, None].expand(b, d_obs), w_end[:, None] * res_ge_orth)
            res_u_6 = res_u_6 / torch.clamp(w_u[:, None], min=1e-12)

            if not phys.has_dual_encoder:
                # 单通道：先沿伴随伪逆提升至 6D 关节流形做等变注意，再把剩余笛卡尔成分送入末端等变流
                dq_lift_u = torch.einsum("ujd,ud->uj", a_pinv_u, res_u_6[:, :d_obs])
                h_sup_j, h_qry_j, v_sup_jnt, v_qry_jnt, r_sup_jnt, r_qry_jnt, attn_qs_j_last = jnt_layer(
                    h_sup_j, h_qry_j, v_sup_jnt, v_qry_jnt, dq_lift_u, bias_ss, bias_qs, active_3d_only=False
                )
                r_j_pred_u = torch.einsum("udj,uj->ud", a_tcp_sup_u, r_sup_jnt)
                res_cart_u_6 = torch.zeros((u_cnt, 6), dtype=torch.float64, device=dev)
                res_cart_u_6[:, :d_obs] = res_u_6[:, :d_obs] - r_j_pred_u
                h_sup, h_qry, v_sup_end, v_qry_end, r_sup_end, r_qry_end, attn_qs_last = layer(
                    h_sup, h_qry, v_sup_end, v_qry_end, res_cart_u_6, bias_ss, bias_qs, active_3d_only=(d_obs == 3)
                )
            else:
                h_sup, h_qry, v_sup_end, v_qry_end, r_sup_end, r_qry_end, attn_qs_last = layer(
                    h_sup, h_qry, v_sup_end, v_qry_end, res_u_6, bias_ss, bias_qs, active_3d_only=(d_obs == 3)
                )
                # 双编码器 full 视图：严格先剥离流 A 更新的零偏 + 驱动弹性，再送入流 B 关节编码器等变值流！
                assert phys.dq_enc_work_norm is not None
                y_j_for_ge = phys.dq_enc_work_norm - r_sup_jnt[u_inv]
                dq0_jnt, theta_E_jnt, H_GN_jnt = self._gauss_newton_mesa_step(
                    y_target=y_j_for_ge,
                    X_G=X_G_j,
                    X_E=X_E_j,
                    well_rank=6,
                    w_obs=w_jnt,
                    lam_g2=lam_g2,
                    lam_e=lam_e_jnt,
                )
                e_j_pred = torch.einsum("bjk,k->bj", X_E_j, theta_E_jnt)
                res_j_peeled = phys.dq_enc_work_norm - dq0_jnt[None, :] - e_j_pred
                res_j_peeled = res_j_peeled - torch.mean(res_j_peeled, dim=0, keepdim=True)
                res_j_u = torch.zeros((u_cnt, 6), dtype=torch.float64, device=dev)
                w_uj = torch.zeros((u_cnt,), dtype=torch.float64, device=dev)
                w_uj.scatter_add_(0, u_inv, w_jnt)
                res_j_u.scatter_add_(0, u_inv[:, None].expand(b, 6), w_jnt[:, None] * res_j_peeled)
                res_j_u = res_j_u / torch.clamp(w_uj[:, None], min=1e-12)

                h_sup_j, h_qry_j, v_sup_jnt, v_qry_jnt, r_sup_jnt, r_qry_jnt, attn_qs_j_last = jnt_layer(
                    h_sup_j, h_qry_j, v_sup_jnt, v_qry_jnt, res_j_u, bias_ss, bias_qs, active_3d_only=False
                )

        # 终层 GNP 结构化 6×6 协方差解码器
        r_j_sup_fin = torch.einsum("bdj,bj->bd", a_tcp_sup, r_sup_jnt[u_inv]) if (not phys.has_dual_encoder) else 0.0
        res_final = (
            y_tcp
            - (torch.einsum("bdk,k->bd", xg_tcp, gamma_G) if phys.valid_rank > 0 else 0.0)
            - torch.einsum("bdk,k->bd", xe_tcp, theta_E)
            - r_sup_end[u_inv, :d_obs]
            - r_j_sup_fin
        )
        dof_eff = float(max(b * d_obs - phys.well_rank - min(phys.d_e_end, b) - min(u_cnt * d_obs // 4, b * d_obs // 2), 1))
        sigma2_end = torch.sum(w_end_last[:, None] * (res_final ** 2)).clamp_min(1e-12) / dof_eff

        # 局部残差加权经验二阶矩（经终层注意力加权）
        res_u_cov = torch.zeros((u_cnt, 6, 6), dtype=torch.float64, device=dev)
        w_u_end = torch.zeros((u_cnt,), dtype=torch.float64, device=dev)
        w_u_end.scatter_add_(0, u_inv, w_end_last)
        res_pad6 = torch.zeros((b, 6), dtype=torch.float64, device=dev)
        res_pad6[:, :d_obs] = res_final
        outer_e = w_end_last[:, None, None] * (res_pad6[:, :, None] * res_pad6[:, None, :])
        res_u_cov.scatter_add_(0, u_inv[:, None, None].expand(b, 6, 6), outer_e)
        res_u_cov = res_u_cov / torch.clamp(w_u_end[:, None, None], min=1e-12)
        cov_emp_cfg = torch.einsum("mu,uab->mab", attn_qs_last, res_u_cov)

        inv_neff = torch.sum(attn_qs_last ** 2, dim=-1)  # (M_cfg,)
        diag_mod, lr_mod, zt_mult = self.cov_head(
            h_qry, gr.qry_knn_hybrid_dist, inv_neff, eb.zero_torque_proximity_qry, c_phys
        )
        # 结构化 GNP 协方差：经验局部二阶矩 + sigma2 * (1 + inv_neff) * (diag + L L^T)
        gnp_struct = torch.diag_embed(diag_mod) + lr_mod @ lr_mod.transpose(-1, -2)
        cov_tcp_cfg = 0.5 * cov_emp_cfg + (sigma2_end * (1.0 + inv_neff))[:, None, None] * gnp_struct

        r_end_left = tcp_bal_to_left_phys_torch(r_qry_end, phys.p_nom_qry_u_m)
        if not phys.has_dual_encoder:
            r_end_left = r_end_left + torch.einsum("cab,cb->ca", 1e-3 * phys.A_adj_qry_u, r_qry_jnt)
        cov_gnp_left = tcp_bal_cov_to_left_phys_cov_torch(cov_tcp_cfg, phys.p_nom_qry_u_m)[phys.query_indices]
        Sigma_GE_end = sigma2_end * torch.cholesky_inverse(safe_cholesky(H_GN_end))
        Phi_GE_qry = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry), dim=-1)
        cov_epi_end = torch.einsum("mab,bc,mdc->mad", Phi_GE_qry, Sigma_GE_end, Phi_GE_qry)
        cov_end_cond = cov_gnp_left + cov_epi_end

        cov_jnt_cond = None
        if phys.has_dual_encoder and dq0_jnt is not None and theta_E_jnt is not None and H_GN_jnt is not None:
            assert phys.dq_enc_work_norm is not None and phys.Phi_E_jnt_bal_qry is not None
            e_j_pred = torch.einsum("bjk,k->bj", X_E_j, theta_E_jnt)
            res_j_fin = phys.dq_enc_work_norm - dq0_jnt[None, :] - e_j_pred - r_sup_jnt[u_inv]
            sigma2_j = torch.sum(w_jnt_last[:, None] * (res_j_fin ** 2)).clamp_min(1e-12) / float(max(b * 6 - 18 - min(u_cnt, b * 2), 1))
            inv_neff_j = torch.sum(attn_qs_j_last ** 2, dim=-1)
            eye6 = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0)
            Sigma_GE_j = sigma2_j * torch.cholesky_inverse(safe_cholesky(H_GN_jnt))
            Phi_GE_jnt_qry = torch.cat((1e-3 * phys.A_adj_qry, phys.Phi_E_jnt_bal_qry), dim=-1)
            cov_end_cond = cov_end_cond + torch.einsum("mab,bc,mdc->mad", Phi_GE_jnt_qry, Sigma_GE_j, Phi_GE_jnt_qry)
            cov_j_al = (sigma2_j * (1.0 + inv_neff_j))[:, None, None] * eye6
            cov_jnt_cond = cov_j_al[phys.query_indices]

        return restore_from_quotient_v10(
            phys,
            gamma_g_end=gamma_G,
            theta_e_end=theta_E,
            r_end_cfg_left=r_end_left,
            cov_end_cond_left=cov_end_cond,
            dq0_jnt_mrad=dq0_jnt,
            theta_e_jnt=theta_E_jnt,
            r_jnt_cfg_mrad=r_qry_jnt if phys.has_dual_encoder else None,
            cov_jnt_cond_mrad2=cov_jnt_cond,
            zero_torque_cov_mult=zt_mult,
        )


__all__ = ["POICNPModelV10"]
