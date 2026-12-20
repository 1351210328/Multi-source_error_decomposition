"""路线 4：PFG-VNP — 诱导地标物理因子图 GNN + 腔分布标准阻尼 EP 联合后验推断网络（~160K 参数）。

核心理论与文献谱系：
- Dellaert & Kaess (2017) Factor Graphs for Robot Perception + Barfoot et al. (2014, RSS) GP/GMRF Factor Graphs；
- Satorras & Welling (2021, ICML) Neural Enhanced Belief Propagation (NEBP) + Yoon et al. (2019, ICLR)；
- Minka (2001, UAI) Expectation Propagation (EP) 腔分布截断矩匹配 + MacKay (1992) 证据启发正则。

严谨方法论定位与核心创新：
1. 严格定位为“神经辅助的 EP / 经验贝叶斯因子图联合后验推断”（不宣称严格闭式 ELBO 变分 EM），
   明确区隔三类信息源：① Zone-1 良态主刚体永久零先验（平坦无信息）；② 数据驱动结构化 ARD 与地标平滑精度；
   ③ 加性观测似然因子（由二分图 Factor-GNN 输出逐点完整 d_obs×d_obs Cholesky SPD 精度矩阵 W_i = L_i L_i^T）；
2. 数据驱动混合拓扑 FPS 诱导地标 GMRF 因子图（M_ind <= 40）+ 24D 1x/2x 机械圆周谐波节点，完整表达 6D 跨关节耦合，
   彻底区别于路线 5 固定谱字典；
3. 精确 24D/12D Schur-腔分布标准阻尼 EP（维护各约束独立站点参数，采用 torch.special.erfcx 抗下溢截断正态 Mills 比率，
   经无奇异 Woodbury 恒等式把站点精度一次性回传至完整 D×D 联合后验，完整保留 G-E-R 全部非零交叉协方差）。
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
    restore_from_quotient_v10,
    safe_cholesky,
    tcp_bal_cov_to_left_phys_cov_torch,
    tcp_bal_to_left_phys_torch,
)

SQRT_2_OVER_PI: float = math.sqrt(2.0 / math.pi)
INV_SQRT_2: float = 1.0 / math.sqrt(2.0)


def _truncated_normal_positive_moments(
    cavity_mean: torch.Tensor,
    cavity_var: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对截断正态分布 N(mu, var) |_{x >= 0} 计算数值绝对稳定的一阶均值与二阶方差。

    使用标准 erfcx 恒等式：lambda(a) = phi(a) / (1 - Phi(a)) = sqrt(2/pi) / erfcx(a / sqrt(2))，
    即使在深负尾（a = -mu / sigma >> 10）也完全不发生 0/0 下溢或 NaN。
    """
    sigma = torch.sqrt(torch.clamp(cavity_var, min=1e-12))
    a = -cavity_mean / sigma  # 标准化截断下界：z >= a
    # erfcx(x) 在 x < -20 时数值极大导致 1/erfcx -> 0（即无截断），钳位至 [-12, 30] 保证双向稳定
    a_safe = torch.clamp(a, min=-12.0, max=30.0)
    lam = SQRT_2_OVER_PI / torch.clamp(torch.special.erfcx(a_safe * INV_SQRT_2), min=1e-30)
    # 极端左尾（a < -12，几乎全在正半轴）精确退化为 lam -> 0
    lam = torch.where(a < -12.0, torch.zeros_like(lam), lam)

    # 截断后均值 mu+ = mu + sigma * lam（保证 >= 0）
    mu_plus = torch.clamp(cavity_mean + sigma * lam, min=0.0)
    # 方差缩减因子 delta = lam * (lam - a) in (0, 1)，大 a 渐近 delta -> 1 - 1/a^2
    delta = torch.clamp(lam * (lam - a_safe), min=0.0, max=0.999)
    var_plus = torch.clamp(cavity_var * (1.0 - delta), min=1e-6 * cavity_var)
    return mu_plus, var_plus


def _run_schur_cavity_damped_ep(
    *,
    mu0_full: torch.Tensor,      # (D,) 无约束联合后验均值
    Sigma0_full: torch.Tensor,   # (D, D) 无约束联合后验协方差
    e_slice: slice,              # 弹性块切片（长 d_e）
    n_sweeps: int = 3,
    rho_ep: float = 0.65,
    ep_gate: torch.Tensor | None = None,  # (d_e,) in [0, 1]，按激励可观度平滑抑制未观测维度截断正尾幽灵偏置
) -> tuple[torch.Tensor, torch.Tensor]:
    """在 d_e 维弹性边缘块上执行标准阻尼腔分布 EP（Minka 2001），再经精确 Woodbury 回传完整 D×D 联合后验。

    数学等价性：因非负因子仅依赖弹性子向量 theta_E，在边缘块上迭代求解站点参数 (tau_tilde, nu_tilde)
    与在完整 D 维联合高斯上做腔分布 EP 完全等价，且通过无奇异 Woodbury 公式保留 G-E-R 全部非零交叉协方差。
    """
    dev = mu0_full.device
    mu0_e = mu0_full[e_slice]
    S0_ee = 0.5 * (Sigma0_full[e_slice, e_slice] + Sigma0_full[e_slice, e_slice].T)
    d_e = mu0_e.shape[0]
    eye_e = torch.eye(d_e, dtype=torch.float64, device=dev)

    # 边缘基信息参数 Lambda0_ee = S0_ee^{-1}, eta0_e = Lambda0_ee @ mu0_e
    L_s0 = safe_cholesky(S0_ee)
    Lam0_ee = torch.cholesky_inverse(L_s0)
    eta0_e = Lam0_ee @ mu0_e

    # 维护每个约束独立的站点自然参数 (tau_tilde >= 0, nu_tilde)
    tau_site = torch.zeros((d_e,), dtype=torch.float64, device=dev)
    nu_site = torch.zeros((d_e,), dtype=torch.float64, device=dev)

    for _ in range(n_sweeps):
        Lam_cur = 0.5 * (Lam0_ee + Lam0_ee.T) + torch.diag(tau_site)
        L_cur = safe_cholesky(Lam_cur)
        S_cur = torch.cholesky_inverse(L_cur)
        mu_cur = S_cur @ (eta0_e + nu_site)

        # 并行计算全部 d_e 个约束的精确腔分布（同步阻尼 EP，天然消除关节更新顺序依赖！）
        diag_var = torch.clamp(torch.diagonal(S_cur), min=1e-12)
        marg_prec = 1.0 / diag_var
        cav_prec = torch.clamp(marg_prec - tau_site, min=1e-8)
        cav_nu = marg_prec * mu_cur - nu_site
        cav_var = 1.0 / cav_prec
        cav_mean = cav_nu * cav_var

        mu_plus, var_plus = _truncated_normal_positive_moments(cav_mean, cav_var)
        prec_plus = 1.0 / torch.clamp(var_plus, min=1e-12)
        tau_cap = 1e6 * torch.max(torch.diagonal(Lam0_ee)).clamp_min(1.0)
        tau_tgt = torch.minimum(torch.clamp(prec_plus - cav_prec, min=0.0), tau_cap)
        nu_tgt = mu_plus * prec_plus - cav_nu
        if ep_gate is not None:
            tau_tgt = tau_tgt * ep_gate
            nu_tgt = nu_tgt * ep_gate

        tau_site = (1.0 - rho_ep) * tau_site + rho_ep * tau_tgt
        nu_site = (1.0 - rho_ep) * nu_site + rho_ep * nu_tgt

    # 精确无奇异 Woodbury 回传至完整 D×D 联合后验：
    # Sigma_post = S0 - S0[:, E] T^{1/2} (I + T^{1/2} S0_ee T^{1/2})^{-1} T^{1/2} S0[E, :]
    # mu_post    = mu0 + S0[:, E] (I + T S0_ee)^{-1} (nu_site - T mu0_e)
    sqrt_t = torch.sqrt(torch.clamp(tau_site, min=0.0))
    S0_all_e = Sigma0_full[:, e_slice]  # (D, d_e)
    M_w = eye_e + (sqrt_t[:, None] * S0_ee) * sqrt_t[None, :]
    L_w = safe_cholesky(0.5 * (M_w + M_w.T))
    # B = L_w^{-1} (sqrt_t * S0_all_e^T) -> S0[:, E] T^{1/2} M_w^{-1} T^{1/2} S0[E, :] = B^T B
    B = torch.linalg.solve_triangular(L_w, sqrt_t[:, None] * S0_all_e.T, upper=False)  # (d_e, D)
    Sigma_post = 0.5 * (Sigma0_full + Sigma0_full.T) - B.T @ B
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)

    # 精确回传均值（无奇异形式：S0_all_e @ (nu_site - T mu0_e) - B^T L_w^{-1} sqrt_t S0_ee (nu_site - T mu0_e)）
    delta_eta = nu_site - tau_site * mu0_e  # (d_e,)
    tmp = S0_ee @ delta_eta
    corr_w = torch.cholesky_solve((sqrt_t * tmp).unsqueeze(-1), L_w).squeeze(-1) * sqrt_t
    mu_post = mu0_full + S0_all_e @ (delta_eta - corr_w)
    # 数值保护：微弱负截断误差清零并由交叉项保持一致性
    e_cur = mu_post[e_slice]
    if bool((e_cur < 0.0).any()):
        e_clamped = torch.clamp(e_cur, min=0.0)
        mu_post = mu_post.clone()
        mu_post[e_slice] = e_clamped
    return mu_post, Sigma_post


class _BipartiteFactorGNN(nn.Module):
    """共享权重二分图“观测因子 ↔ 物理变量块”神经网络（T=3 轮展开，0-齐次）。

    输出：
    1. 逐条观测的 d_obs×d_obs 下三角 Cholesky SPD 精度矩阵 W_i = L_i L_i^T > 0；
    2. FPS 地标图平滑因子正定精度（拉普拉斯带宽、平滑权重、对角基线）；
    3. 5 个正则物理块（G_Zone2, E_block, R_landmark, R_harm, 编码器）的严格正值经验贝叶斯 ARD 调节倍率。
    """

    def __init__(self, d_hid: int = 64) -> None:
        super().__init__()
        self.d_hid = d_hid
        # 观测因子初始特征：e_tilde(6) + obs_mask(6) + rad_tan(2) + rep_disp(1) + lev_joint(1) + zero_prox(6) = 22
        self.fac_in = nn.Sequential(nn.Linear(22, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        # 6 个物理变量块固定身份嵌入（G_Z2, E_lin, E_odd, R_lm, R_harm, Enc）+ 统计输入(4)
        self.var_emb = nn.Parameter(torch.randn(6, d_hid) * 0.05)
        self.var_stat_proj = nn.Linear(4, d_hid)
        self.glob_enc = nn.Sequential(
            nn.Linear(135, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
        )

        # 共享权重每轮二分消息传递模块（迭代 T=3 轮）
        self.fac_res_proj = nn.Linear(3, d_hid)  # 每轮马氏残差、相对误差、均值归一化残差
        self.f2v_attn = nn.MultiheadAttention(d_hid, num_heads=4, batch_first=True)
        self.v2f_attn = nn.MultiheadAttention(d_hid, num_heads=4, batch_first=True)
        self.norm_v1 = nn.LayerNorm(d_hid)
        self.norm_v2 = nn.LayerNorm(d_hid)
        self.ffn_v = nn.Sequential(nn.Linear(d_hid, d_hid * 2), nn.GELU(), nn.Linear(d_hid * 2, d_hid))
        self.norm_f1 = nn.LayerNorm(d_hid)
        self.norm_f2 = nn.LayerNorm(d_hid)
        self.ffn_f = nn.Sequential(nn.Linear(d_hid, d_hid * 2), nn.GELU(), nn.Linear(d_hid * 2, d_hid))

        # 逐点 6×6 Cholesky SPD 观测精度头（21 下三角参数）+ 6 维关节编码器对角精度头
        self.chol6_head = nn.Sequential(nn.Linear(d_hid, 48), nn.GELU(), nn.Linear(48, 21))
        self.jnt_prec_head = nn.Sequential(nn.Linear(d_hid, 32), nn.GELU(), nn.Linear(32, 6))
        # 变量块 ARD 证据倍率头（每块 1 标量）+ 地标图平滑头（带宽、拉普拉斯权重、对角下界）
        self.ard_head = nn.Linear(d_hid, 1)
        self.smooth_head = nn.Sequential(nn.Linear(d_hid * 2, 32), nn.GELU(), nn.Linear(32, 4))
        self.qry_zt_net = nn.Sequential(nn.Linear(6 + d_hid, 32), nn.GELU(), nn.Linear(32, 1))

        nn.init.zeros_(self.chol6_head[-1].weight)
        nn.init.zeros_(self.chol6_head[-1].bias)
        nn.init.zeros_(self.jnt_prec_head[-1].weight)
        nn.init.zeros_(self.jnt_prec_head[-1].bias)
        nn.init.zeros_(self.ard_head.weight)
        nn.init.zeros_(self.ard_head.bias)
        nn.init.zeros_(self.smooth_head[-1].weight)
        nn.init.zeros_(self.smooth_head[-1].bias)
        nn.init.zeros_(self.qry_zt_net[-1].weight)
        nn.init.zeros_(self.qry_zt_net[-1].bias)

    def init_states(
        self,
        gr_diag: GRDiagTensors,
        e_diag: EDiagTensors,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = gr_diag.e_tilde.shape[0]
        m_cond = e_diag.zero_torque_proximity_qry.shape[0]
        rep_sup = gr_diag.repeat_dispersion_norm[gr_diag.sup_unique_inv].unsqueeze(-1)
        x_fac = torch.cat(
            (
                gr_diag.e_tilde,
                gr_diag.obs_dim_mask,
                gr_diag.radial_tangential_energy,
                rep_sup,
                e_diag.leverage_joint_sup.unsqueeze(-1),
                e_diag.zero_torque_proximity_sup,
            ),
            dim=-1,
        )
        h_fac = self.fac_in(x_fac)  # (b, D)
        c_glob = self.glob_enc(
            torch.cat(
                (
                    gr_diag.svd_G_norm,
                    e_diag.svd_E_norm,
                    e_diag.principal_angle_cos_GE,
                    e_diag.load_excitation_vec,
                    gr_diag.band_power_ratio.reshape(-1),
                    gr_diag.band_aliasing_cond.reshape(-1),
                    gr_diag.budget_visibility_vec,
                ),
                dim=0,
            )
        )
        h_var = self.var_emb + c_glob.unsqueeze(0)  # (6, D)
        raw_zt = self.qry_zt_net(
            torch.cat((e_diag.zero_torque_proximity_qry, c_glob.unsqueeze(0).expand(m_cond, -1)), dim=-1)
        ).squeeze(-1).to(dtype=torch.float64)
        zt_mult = torch.exp(0.45 * torch.tanh(raw_zt))
        return h_fac, h_var, c_glob, zt_mult

    def forward(
        self,
        h_fac: torch.Tensor,          # (b, D)
        h_var: torch.Tensor,          # (6, D)
        c_glob: torch.Tensor,         # (D,)
        fac_stats: torch.Tensor,      # (b, 3) 本轮观测残差无量纲统计
        var_stats: torch.Tensor,      # (6, 4) 本轮各块有效自由度比/能量比统计
        d_obs: int,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # 注入本轮后验证据统计
        hf = h_fac + 0.25 * self.fac_res_proj(fac_stats.to(dtype=h_fac.dtype))
        hv = h_var + 0.25 * self.var_stat_proj(var_stats.to(dtype=h_var.dtype))

        # 因子 -> 变量块双向注意力消息传递
        hv_n = self.norm_v1(hv).unsqueeze(0)
        hf_n = self.norm_f1(hf).unsqueeze(0)
        v_msg, _ = self.f2v_attn(hv_n, hf_n, hf_n, need_weights=False)
        hv = hv + v_msg.squeeze(0)
        hv = hv + self.ffn_v(self.norm_v2(hv))

        hv_n2 = self.norm_v1(hv).unsqueeze(0)
        f_msg, _ = self.v2f_attn(hf_n, hv_n2, hv_n2, need_weights=False)
        hf = hf + f_msg.squeeze(0)
        hf = hf + self.ffn_f(self.norm_f2(hf))

        # 解码逐点严格 SPD Cholesky 观测精度矩阵 W_i = L_i L_i^T（几何平均迹归一化保持全局尺度纯证据定标）
        dev = hf.device
        b = hf.shape[0]
        raw21 = self.chol6_head(hf).to(dtype=torch.float64)  # (b, 21)
        tril_idx = torch.tril_indices(6, 6, device=dev)
        diag_mask = tril_idx[0] == tril_idx[1]
        L6 = torch.zeros((b, 6, 6), dtype=torch.float64, device=dev)
        vals = torch.where(
            diag_mask.unsqueeze(0),
            F.softplus(raw21 + 0.5413) + 0.20,
            0.25 * torch.tanh(raw21),
        )
        L6[:, tril_idx[0], tril_idx[1]] = vals
        L_obs = L6[:, :d_obs, :d_obs]
        W_obs = L_obs @ L_obs.transpose(-1, -2) + 1e-4 * torch.eye(d_obs, dtype=torch.float64, device=dev).unsqueeze(0)
        mean_tr = torch.clamp(torch.mean(torch.diagonal(W_obs, dim1=-2, dim2=-1)), min=1e-6)
        W_obs = W_obs / mean_tr  # 平均对角元素归一化为 1.0

        # 关节编码器逐点 6D 对角精度
        j_raw = self.jnt_prec_head(hf).to(dtype=torch.float64)
        W_jnt = torch.exp(1.2 * torch.tanh(j_raw))
        W_jnt = W_jnt / torch.clamp(torch.mean(W_jnt), min=1e-6)

        # 6 个物理块严格正值经验贝叶斯 ARD 倍率
        ard_mult = torch.exp(torch.clamp(self.ard_head(hv).squeeze(-1).to(dtype=torch.float64), -3.5, 3.5))

        sm = self.smooth_head(torch.cat((hv[3], c_glob), dim=0)).to(dtype=torch.float64)
        lm_bw = F.softplus(sm[0] - 0.3) + 0.15
        lm_lap_w = torch.exp(torch.clamp(sm[1], -3.0, 4.0))
        lm_diag_w = torch.exp(torch.clamp(sm[2] - 1.5, -4.0, 3.0))
        aleat_mult = F.softplus(sm[3] + 0.5413) + 0.15

        out = {
            "W_obs": W_obs,
            "W_jnt": W_jnt,
            "ard_mult": ard_mult,
            "lm_bw": lm_bw,
            "lm_lap_w": lm_lap_w,
            "lm_diag_w": lm_diag_w,
            "aleat_mult": aleat_mult,
        }
        return hf, hv, out


class PFGVNPModelV10(V10ModelBase):
    """路线 4：诱导地标物理因子图 GNN + 腔分布标准阻尼 EP 联合后验推断网络（`PFG-VNP`）。"""

    route_name: str = "pfg_vnp"

    def __init__(self, d_hid: int = 64, n_gnn_rounds: int = 3, ep_sweeps: int = 3) -> None:
        super().__init__()
        self.n_gnn_rounds = n_gnn_rounds
        self.ep_sweeps = ep_sweeps
        self.factor_gnn = _BipartiteFactorGNN(d_hid=d_hid)

    def neural_modules(self) -> tuple[nn.Module, ...]:
        return (self.factor_gnn,)

    @staticmethod
    def _build_harmonic_24_basis(spec_1d: torch.Tensor) -> torch.Tensor:
        """从单轴字典切片 6 轴 1x/2x 机械圆周谐波基 (N, 6, 24)（严格零查询负载）。"""
        n = spec_1d.shape[0]
        dev = spec_1d.device
        # spec_1d[..., 3:7] 为 [sin(q), cos(q), sin(2q), cos(2q)]
        h4 = spec_1d[:, :, 3:7].to(dtype=torch.float64)  # (N, 6, 4)
        psi = torch.zeros((n, 6, 24), dtype=torch.float64, device=dev)
        for j in range(6):
            psi[:, j, j * 4 : (j + 1) * 4] = h4[:, j, :]
        return psi

    def _solve_factor_graph_domain(
        self,
        *,
        y_obs: torch.Tensor,          # (b, d_obs)
        X_G: torch.Tensor,            # (b, d_obs, r_g)
        X_E: torch.Tensor,            # (b, d_obs, d_e)
        J_lm: torch.Tensor,           # (b, d_obs, m_ind * lm_ch) 诱导地标观测雅可比
        J_harm: torch.Tensor,         # (b, d_obs, d_harm) 1x/2x 谐波观测雅可比
        lm_dist: torch.Tensor,        # (m_ind, m_ind) FPS 地标混合距离矩阵
        lm_ch: int,                   # 每个诱导地标的通道数（单通道关节流形与全量均为 6）
        well_rank: int,
        h_fac: torch.Tensor,
        h_var: torch.Tensor,
        c_glob: torch.Tensor,
        is_joint_domain: bool,
    ) -> dict[str, torch.Tensor]:
        b, d_obs = y_obs.shape
        r_g = X_G.shape[-1]
        d_e = X_E.shape[-1]
        m_ind = lm_dist.shape[0]
        d_lm = m_ind * lm_ch
        d_harm = J_harm.shape[-1]
        d_tot = r_g + d_e + d_lm + d_harm
        dev = y_obs.device

        # 拼接完整联合观测雅可比 J_all [b, d_obs, D]（完整保留 G-E-R 跨块联合相关性）
        J_all = torch.cat((X_G, X_E, J_lm, J_harm), dim=-1)  # (b, d_obs, D)
        sl_g = slice(0, r_g)
        sl_e = slice(r_g, r_g + d_e)
        sl_lm = slice(r_g + d_e, r_g + d_e + d_lm)
        sl_h = slice(r_g + d_e + d_lm, d_tot)

        # 计算各物理块基础能量参照（仅作尺度无关相对归一化）
        tr_g = torch.clamp(torch.sum(X_G ** 2) / max(r_g, 1), min=1e-12) if r_g > 0 else torch.tensor(1.0, dtype=torch.float64, device=dev)
        tr_e = torch.clamp(torch.sum(X_E ** 2) / max(d_e, 1), min=1e-12)
        tr_lm = torch.clamp(torch.sum(J_lm ** 2) / max(d_lm, 1), min=1e-12)
        tr_h = torch.clamp(torch.sum(J_harm ** 2) / max(d_harm, 1), min=1e-12) if d_harm > 0 else torch.tensor(1.0, dtype=torch.float64, device=dev)

        # 初始无量纲统计量（全零/中性）
        fac_stats = torch.zeros((b, 3), dtype=torch.float64, device=dev)
        var_stats = torch.zeros((6, 4), dtype=torch.float64, device=dev)

        # MacKay 经验贝叶斯块精度初值（在 T=3 轮中结合后验统计量与 Factor-GNN 动态更新）
        alpha_g2 = 0.08 * tr_g
        alpha_e = 0.08 * tr_e
        alpha_lm_base = 0.25 * tr_lm
        alpha_harm = 0.20 * tr_h

        mu_post = torch.zeros((d_tot,), dtype=torch.float64, device=dev)
        Sigma_post = torch.eye(d_tot, dtype=torch.float64, device=dev)
        last_W_obs = torch.eye(d_obs, dtype=torch.float64, device=dev).unsqueeze(0).expand(b, d_obs, d_obs)
        aleat_mult = torch.tensor(1.0, dtype=torch.float64, device=dev)

        eye_m = torch.eye(m_ind, dtype=torch.float64, device=dev)
        eye_lm = torch.eye(lm_ch, dtype=torch.float64, device=dev)
        last_Lam_lik = torch.zeros((d_tot, d_tot), dtype=torch.float64, device=dev)

        for r_idx in range(self.n_gnn_rounds):
            h_fac, h_var, gn_out = self.factor_gnn(h_fac, h_var, c_glob, fac_stats, var_stats, d_obs)
            aleat_mult = gn_out["aleat_mult"]
            if is_joint_domain:
                W_obs = torch.diag_embed(gn_out["W_jnt"])  # (b, 6, 6)
            else:
                W_obs = gn_out["W_obs"]                    # (b, d_obs, d_obs)
            last_W_obs = W_obs

            # 1) 汇聚加性观测自然参数 Lambda_lik = sum_i J_i^T W_i J_i, eta_lik = sum_i J_i^T W_i y_i
            WJ = torch.einsum("bij,bjk->bik", W_obs, J_all)
            Lam_lik = torch.einsum("bij,bik->jk", J_all, WJ)
            last_Lam_lik = Lam_lik
            Wy = torch.einsum("bij,bj->bi", W_obs, y_obs)
            eta_lik = torch.einsum("bij,bi->j", J_all, Wy)

            # 2) 构造数据驱动先验精度（Zone-1 刚体永久严格零先验；3D 不可观弹性列自动增强先验稳态收缩）
            ard_m = gn_out["ard_mult"]
            Lam_base = 0.5 * (Lam_lik + Lam_lik.T)
            diag_prior = torch.zeros((d_tot,), dtype=torch.float64, device=dev)
            if well_rank < r_g:
                diag_prior[well_rank:r_g] = alpha_g2 * ard_m[0]
            exc_e = torch.clamp(torch.diagonal(Lam_lik[sl_e, sl_e]), min=0.0) / (tr_e + 1e-12)
            unobs_boost = 1.0 + 30.0 * torch.exp(-exc_e / 0.03)
            diag_prior[sl_e] = alpha_e * ard_m[1] * unobs_boost
            ep_gate = exc_e / (exc_e + 0.02)
            if d_harm > 0:
                diag_prior[sl_h] = alpha_harm * ard_m[4]
            Lam_base = Lam_base + torch.diag(diag_prior)

            # FPS 诱导地标图拉普拉斯平滑因子精度（按地标通道 lm_ch Kronecker 扩展）
            A_lm = torch.exp(-0.5 * ((lm_dist / gn_out["lm_bw"]) ** 2)) * (1.0 - eye_m)
            deg = torch.sum(A_lm, dim=-1)
            L_graph = torch.diag(deg) - A_lm
            P_lm_1d = alpha_lm_base * (gn_out["lm_lap_w"] * L_graph + gn_out["lm_diag_w"] * eye_m) * ard_m[3]
            P_lm_full = torch.kron(P_lm_1d, eye_lm)
            Lam_base = Lam_base.clone()
            Lam_base[sl_lm, sl_lm] = Lam_base[sl_lm, sl_lm] + P_lm_full
            # 极微数值安全底线（1e-11）保持 Zone-1 零先验语义
            Lam_base = Lam_base + (1e-11 * tr_g) * torch.eye(d_tot, dtype=torch.float64, device=dev)

            # 3) 求无约束联合高斯后验 -> 24D/12D Schur-腔分布标准阻尼 EP（保留全量 G-E-R 交叉协方差！）
            L_base = safe_cholesky(Lam_base)
            Sigma0 = torch.cholesky_inverse(L_base)
            mu0 = Sigma0 @ eta_lik
            sweeps = self.ep_sweeps if r_idx == self.n_gnn_rounds - 1 else 1
            mu_post, Sigma_post = _run_schur_cavity_damped_ep(
                mu0_full=mu0, Sigma0_full=Sigma0, e_slice=sl_e, n_sweeps=sweeps, rho_ep=0.65, ep_gate=ep_gate
            )

            # 4) 更新下一轮无量纲后验证据统计（供二分 Factor-GNN 与 MacKay 经验贝叶斯更新）
            if r_idx < self.n_gnn_rounds - 1:
                pred_i = torch.einsum("bdk,k->bd", J_all, mu_post)
                res_i = y_obs - pred_i
                mahal2 = torch.sum(res_i * torch.einsum("bij,bj->bi", W_obs, res_i), dim=-1)
                m_mean = torch.clamp(torch.mean(mahal2), min=1e-12)
                res_norm2 = torch.sum(res_i ** 2, dim=-1)
                r_mean = torch.clamp(torch.mean(res_norm2), min=1e-12)
                fac_stats = torch.stack(
                    (
                        torch.log1p(mahal2 / m_mean),
                        torch.log1p(res_norm2 / r_mean),
                        torch.tanh((mahal2 - m_mean) / (m_mean + 1e-6)),
                    ),
                    dim=-1,
                ).detach()

                # 计算各块无量纲有效自由度比 gamma_k / d_k 与后验能量占比
                def _block_stat(sl: slice, p_ref: torch.Tensor) -> torch.Tensor:
                    d_k = sl.stop - sl.start
                    if d_k <= 0:
                        return torch.zeros((4,), dtype=torch.float64, device=dev)
                    s_tr = torch.trace(Sigma_post[sl, sl]).clamp_min(1e-12)
                    m_n2 = torch.sum(mu_post[sl] ** 2)
                    gamma_ratio = torch.clamp(1.0 - (p_ref * s_tr) / float(d_k), min=0.0, max=1.0)
                    snr_b = torch.log1p(m_n2 / s_tr)
                    return torch.stack((gamma_ratio, snr_b, torch.log1p(m_n2), torch.tensor(float(d_k) / 100.0, dtype=torch.float64, device=dev)))

                v_rows = [
                    _block_stat(slice(well_rank, r_g), alpha_g2 * ard_m[0]),
                    _block_stat(sl_e, alpha_e * ard_m[1]),
                    _block_stat(sl_e, alpha_e * ard_m[1]),
                    _block_stat(sl_lm, alpha_lm_base * ard_m[3]),
                    _block_stat(sl_h, alpha_harm * ard_m[4]),
                    torch.zeros((4,), dtype=torch.float64, device=dev),
                ]
                var_stats = torch.stack(v_rows, dim=0).detach()

                # MacKay 证据比率温和更新（严格与当前残差方差同尺度锚定，保证约束 1 等变）
                res_var_now = torch.clamp(torch.mean(mahal2) / float(d_obs), min=1e-12).detach()
                e_en = (torch.sum(mu_post[sl_e] ** 2) + torch.trace(Sigma_post[sl_e, sl_e])).detach().clamp_min(1e-12)
                alpha_e = torch.clamp(0.5 * alpha_e + 0.5 * (float(d_e) * res_var_now / e_en), min=1e-4 * tr_e, max=20.0 * tr_e)

        # 在线 MacKay 有效自由度方差定标：gamma_eff = tr(Lam_lik @ Sigma_post)
        res_fin = y_obs - torch.einsum("bdk,k->bd", J_all, mu_post)
        quad_fin = torch.sum(res_fin * torch.einsum("bij,bj->bi", last_W_obs, res_fin)).clamp_min(1e-12)
        with torch.no_grad():
            df_bayes = float(torch.sum(last_Lam_lik * Sigma_post).item())
            dof_eff = max(float(b * d_obs) - min(max(df_bayes, float(well_rank)), 0.85 * float(b * d_obs)), max(1.0, 0.05 * float(b * d_obs)))
        sigma2 = quad_fin / dof_eff
        Sigma_post_cal = sigma2 * Sigma_post

        return {
            "gamma_G": mu_post[sl_g],
            "theta_E": mu_post[sl_e],
            "u_lm": mu_post[sl_lm].view(m_ind, lm_ch),
            "c_harm": mu_post[sl_h],
            "mu_post": mu_post,
            "Sigma_post": Sigma_post_cal,
            "sigma2": sigma2,
            "aleat_mult": aleat_mult,
            "h_fac": h_fac,
            "h_var": h_var,
        }

    def forward_episode(self, ep: PreparedEpisodeV10) -> ModelForwardOutputV10:
        gr, eb, phys = ep.gr, ep.eb, ep.phys
        dev = phys.y_work_norm.device
        b, m_cfg, m_cond = phys.b, phys.m_cfg, phys.m_cond

        h_fac, h_var, c_glob, zt_mult = self.factor_gnn.init_states(gr, eb)

        # FPS 地标稀疏插值矩阵与混合距离矩阵
        lm_dist = gr.lm_dist_mat.to(dtype=torch.float64)        # (M_ind, M_ind)
        W_lm_sup = gr.lm_interp_sup_u.to(dtype=torch.float64)[phys.sup_unique_inv]  # (b, M_ind)
        W_lm_qry = gr.lm_interp_qry_u.to(dtype=torch.float64)    # (M_cfg, M_ind)
        m_ind = lm_dist.shape[0]

        # 24D 1x/2x 机械圆周谐波基
        Psi_h_sup_u = self._build_harmonic_24_basis(gr.spec_1d_sup_u)  # (U, 6, 24)
        Psi_h_qry_u = self._build_harmonic_24_basis(gr.spec_1d_qry_u)  # (M_cfg, 6, 24)
        Psi_h_sup = Psi_h_sup_u[phys.sup_unique_inv]                   # (b, 6, 24)

        # 1. 末端域联合因子图 + 腔分布标准阻尼 EP
        d_obs, y_tcp, xg_tcp, xe_tcp, _ = build_tcp_obs_system(phys)
        eye_d = torch.eye(d_obs, dtype=torch.float64, device=dev)

        if not phys.has_dual_encoder:
            # 单通道（mq / 3d）：FPS 诱导地标与 24D 谐波全部建在 6D 关节流形上，经精确伴随矩阵推前至 TCP 观测空间！
            a_tcp_obs, _ = build_adjoint_tcp_mrad_torch(phys)  # (b, d_obs, 6)
            J_lm_end = (W_lm_sup[:, None, :, None] * a_tcp_obs[:, :, None, :]).reshape(b, d_obs, m_ind * 6)
            J_harm_end = torch.einsum("bdj,bjk->bdk", a_tcp_obs, Psi_h_sup)  # (b, d_obs, 24)
            lm_ch_end = 6
        else:
            # 双编码器末端域：关节地标与谐波留在关节域无泄漏直解，末端域仅留笛卡尔 FPS 地标承接静态二阶余项
            J_lm_end = (W_lm_sup[:, :, None, None] * eye_d[None, None, :, :]).permute(0, 2, 1, 3).reshape(b, d_obs, m_ind * d_obs)
            J_harm_end = torch.zeros((b, d_obs, 0), dtype=torch.float64, device=dev)
            lm_ch_end = d_obs

        sol_end = self._solve_factor_graph_domain(
            y_obs=y_tcp,
            X_G=xg_tcp,
            X_E=xe_tcp,
            J_lm=J_lm_end,
            J_harm=J_harm_end,
            lm_dist=lm_dist,
            lm_ch=lm_ch_end,
            well_rank=phys.well_rank,
            h_fac=h_fac,
            h_var=h_var,
            c_glob=c_glob,
            is_joint_domain=False,
        )

        # 构造查询点残差均值与完整联合后验协方差前推（保留 G-E-R 全部非零交叉协方差！）
        inv_d6 = torch.tensor([1.0, 1.0, 1.0, 1e-3, 1e-3, 1e-3], dtype=torch.float64, device=dev)
        if not phys.has_dual_encoder:
            a_qry_left = 1e-3 * phys.A_adj_qry_u  # (M_cfg, 6, 6)
            dq_lm_qry = W_lm_qry @ sol_end["u_lm"]  # (M_cfg, 6) mrad
            dq_h_qry = torch.einsum("cjk,k->cj", Psi_h_qry_u, sol_end["c_harm"])
            r_end_left = torch.einsum("cab,cb->ca", a_qry_left, dq_lm_qry + dq_h_qry)
            Phi_lm_qry = (W_lm_qry[:, None, :, None] * a_qry_left[:, :, None, :]).reshape(m_cfg, 6, m_ind * 6)[phys.query_indices]
            Phi_harm_qry = torch.einsum("cab,cbk->cak", a_qry_left, Psi_h_qry_u)[phys.query_indices]
            Phi_all_end = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry, Phi_lm_qry, Phi_harm_qry), dim=-1)
        else:
            r_lm_qry = W_lm_qry @ sol_end["u_lm"]  # (M_cfg, d_obs)
            r_lm_tcp6 = torch.zeros((m_cfg, 6), dtype=torch.float64, device=dev)
            r_lm_tcp6[:, :d_obs] = r_lm_qry
            r_end_left = tcp_bal_to_left_phys_torch(r_lm_tcp6, phys.p_nom_qry_u_m)

            J_lm_qry_tcp6 = torch.zeros((m_cfg, 6, m_ind * d_obs), dtype=torch.float64, device=dev)
            J_lm_qry_obs = (W_lm_qry[:, :, None, None] * eye_d[None, None, :, :]).permute(0, 2, 1, 3).reshape(m_cfg, d_obs, m_ind * d_obs)
            J_lm_qry_tcp6[:, :d_obs, :] = J_lm_qry_obs
            p_q = phys.p_nom_qry_u_m
            J_lm_dp = J_lm_qry_tcp6[:, :3, :] + torch.cross(p_q.unsqueeze(-1).expand(m_cfg, 3, m_ind * d_obs), J_lm_qry_tcp6[:, 3:, :], dim=1)
            Phi_lm_qry = (torch.cat((J_lm_dp, J_lm_qry_tcp6[:, 3:, :]), dim=1) * inv_d6[None, :, None])[phys.query_indices]
            Phi_all_end = torch.cat((phys.Phi_G_red_qry, phys.Phi_E_bal_qry, Phi_lm_qry), dim=-1)

        cov_joint_epi = torch.einsum("mab,bc,mdc->mad", Phi_all_end, sol_end["Sigma_post"], Phi_all_end)
        # 叠加在线定标的偶然观测噪声与查询稀疏度认知兜底
        knn_d = torch.mean(gr.qry_knn_hybrid_dist.to(dtype=torch.float64), dim=-1)[phys.query_indices]
        eye6 = torch.eye(6, dtype=torch.float64, device=dev).unsqueeze(0)
        cov_al_tcp = (sol_end["sigma2"] * sol_end["aleat_mult"] * (1.0 + 0.5 * knn_d))[:, None, None] * eye6
        cov_end_cond = cov_joint_epi + tcp_bal_cov_to_left_phys_cov_torch(cov_al_tcp, phys.p_nom_qry_m)

        # 2. 双编码器关节域联合因子图 + 12D Schur-腔分布标准阻尼 EP（仅 full 视图）
        dq0_jnt = None
        theta_e_jnt = None
        r_jnt_cfg = None
        cov_jnt_cond = None
        if phys.has_dual_encoder:
            assert phys.dq_enc_work_norm is not None
            assert phys.tau_drv_bal_sup is not None and phys.tanh_drv_bal_sup is not None
            assert phys.Phi_E_jnt_bal_qry is not None
            eye6_2 = torch.eye(6, dtype=torch.float64, device=dev)
            X_G_j = eye6_2.unsqueeze(0).expand(b, 6, 6)
            X_E_j = torch.zeros((b, 6, 12), dtype=torch.float64, device=dev)
            j_idx = torch.arange(6, device=dev)
            X_E_j[:, j_idx, j_idx] = phys.tau_drv_bal_sup
            X_E_j[:, j_idx, 6 + j_idx] = phys.tanh_drv_bal_sup
            J_lm_j = (W_lm_sup[:, :, None, None] * eye6_2[None, None, :, :]).permute(0, 2, 1, 3).reshape(b, 6, m_ind * 6)

            sol_jnt = self._solve_factor_graph_domain(
                y_obs=phys.dq_enc_work_norm,
                X_G=X_G_j,
                X_E=X_E_j,
                J_lm=J_lm_j,
                J_harm=Psi_h_sup,
                lm_dist=lm_dist,
                lm_ch=6,
                well_rank=6,
                h_fac=sol_end["h_fac"],
                h_var=sol_end["h_var"],
                c_glob=c_glob,
                is_joint_domain=True,
            )
            dq0_jnt = sol_jnt["gamma_G"]
            theta_e_jnt = sol_jnt["theta_E"]
            r_jnt_lm = W_lm_qry @ sol_jnt["u_lm"]
            r_jnt_h = torch.einsum("cjk,k->cj", Psi_h_qry_u, sol_jnt["c_harm"])
            r_jnt_cfg = r_jnt_lm + r_jnt_h

            # 完整推前关节域联合后验（含零偏、12D 驱动/空程弹性、诱导地标与谐波的全部交叉协方差！）至左坐标卡
            a_q_cond = 1e-3 * phys.A_adj_qry
            a_q_u = 1e-3 * phys.A_adj_qry_u
            Phi_lm_j_left = (W_lm_qry[:, None, :, None] * a_q_u[:, :, None, :]).reshape(m_cfg, 6, m_ind * 6)[phys.query_indices]
            Phi_h_j_left = torch.einsum("cab,cbk->cak", a_q_u, Psi_h_qry_u)[phys.query_indices]
            Phi_j_full = torch.cat((a_q_cond, phys.Phi_E_jnt_bal_qry, Phi_lm_j_left, Phi_h_j_left), dim=-1)
            cov_j_epi_left = torch.einsum("mab,bc,mdc->mad", Phi_j_full, sol_jnt["Sigma_post"], Phi_j_full)
            cov_end_cond = cov_end_cond + cov_j_epi_left
            cov_jnt_cond = (sol_jnt["sigma2"] * sol_jnt["aleat_mult"] * (1.0 + 0.35 * knn_d))[:, None, None] * eye6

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
            zero_torque_cov_mult=zt_mult,
        )


__all__ = ["PFGVNPModelV10"]
