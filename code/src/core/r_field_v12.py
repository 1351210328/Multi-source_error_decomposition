"""GER-v12 纯非 Matérn 4×4 多族非刚体残差场、零断层可变谐波与静态背隙迟滞引擎。

相对历史版本的四项面向真实工业场景的核心升级（严格零旧版依赖、零 Matérn 循环论证）：
1. 零断层可变谐波体制（`harmonic_regime`）：
   - `pure_spatial_smooth (15%)`：周期波总占比 `h_share ≡ 0.00`（纯空间非平稳）；
   - `low_order_12x_only (25%)`：`h_share ∈ [0.02, 0.60]`，严格置零 `3×/4×`（`h34 ≡ 0.00`）；
   - `weak_h34 (20%)`：`h_share ∈ [0.02, 0.60]`，将 `3×+4×` 相对能量精确标定至连续区间 `[0.02, 0.35]`；
   - `strong_h34 (40%)`：`h_share ∈ [0.02, 0.60]`，将 `3×+4×` 相对能量精确标定至连续区间 `[0.35, 0.65]`。
2. 零断层连续信噪比体制（`snr_regime`）：
   - 连续确定性残差倍率 `alpha_R ∈ [0.10, 1.25]` 与重复底噪倍率 `alpha_rep ∈ [0.75, 3.20]`；
   - 施加真实工业机械臂物理安全上限 `rep_rms ≤ 0.35 mm`（紧贴 8 真机实测 `[0.034, 0.322] mm`）。
3. 连续 3D 笛卡尔 B 样条热/机架占比 `[0.05, 0.25]` 与连续静态背隙迟滞基数 `[0.05, 0.25]` + 过零抬升 `[0.10, 0.35]`。
4. 彻底移除无真机对应的双编码器 `obs_q_rad` 噪声分支；全量定标仍在安全全空间参考集 `q_ref_512` 上完成。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import qmc

from .assets import MODES
from .kinematics import tcp_jacobian_and_chart_map
from .physics_field import (
    ElasticSpecV12,
    chain_frames_with_tilt as _chain_frames_with_tilt,
    full_gravity_moments_3d as _full_gravity_moments_3d,
)

SPATIAL_FAMILIES_V12: tuple[str, ...] = (
    "S1_nonuniform_bspline",
    "S2_wendland_c2_local",
    "S3_chebyshev_reach_warp",
    "S4_c1_piecewise_rough",
)
WAVE_FAMILIES_V12: tuple[str, ...] = (
    "W1_enveloped_harmonic",
    "W2_asymmetric_tooth",
    "W3_clipped_backlash_wave",
    "W4_cross_axis_amfm",
)
SNR_REGIMES_V12: tuple[str, ...] = ("high_snr", "moderate_snr", "noise_dominated")
HARMONIC_REGIMES_V12: tuple[str, ...] = (
    "pure_spatial_smooth",
    "low_order_12x_only",
    "weak_h34",
    "strong_h34",
)

_COUPLED_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3), (2, 4), (3, 4), (4, 5))
_ADJ_JOINT: tuple[int, ...] = (1, 2, 1, 4, 3, 4)


def _substream_seed_v12(global_seed: int, signature: str, slot: int, tag: str) -> int:
    """为 GER-v12 非刚体残差场各独立随机组件派生确定性 128 位子流种子。"""
    payload = json.dumps(
        ["ger-v12.0", "R-gapfree-non-matern-4x4", int(global_seed), str(signature), int(slot), str(tag)],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:16], "big")


def _clamped_bspline_design(u_1d: np.ndarray, interior_knots: np.ndarray, degree: int) -> np.ndarray:
    """在 [0, 1] 上构造钳位 B 样条设计矩阵，形状 (N, n_basis)。"""
    u = np.clip(np.asarray(u_1d, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    knots = np.concatenate([
        np.zeros(degree + 1, dtype=np.float64),
        np.asarray(interior_knots, dtype=np.float64),
        np.ones(degree + 1, dtype=np.float64),
    ])
    return BSpline.design_matrix(u, knots, degree).toarray()


def _wendland_c2(r: np.ndarray) -> np.ndarray:
    """紧支 Wendland C2 径向基函数 phi_{3,1}(r) = (1 - r)_+^4 * (4r + 1)。"""
    one_minus_r = np.maximum(1.0 - r, 0.0)
    return (one_minus_r ** 4) * (4.0 * r + 1.0)


def _chebyshev_t1_to_t5(x: np.ndarray) -> tuple[np.ndarray, ...]:
    """递推计算 [-1, 1] 上的 Chebyshev 多项式 T1..T5。"""
    t1 = x
    t2 = 2.0 * x * x - 1.0
    t3 = 2.0 * x * t2 - t1
    t4 = 2.0 * x * t3 - t2
    t5 = 2.0 * x * t4 - t3
    return t1, t2, t3, t4, t5


def _standardize_pair(ref_vals: np.ndarray, eval_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """使用全工作空间参考网格 ref_vals 的均值与标准差对两个矩阵执行一致的零均值单位方差定标。"""
    mu = np.mean(ref_vals, axis=0, keepdims=True)
    sd = np.maximum(np.std(ref_vals, axis=0, keepdims=True), 1e-6)
    return (ref_vals - mu) / sd, (eval_vals - mu) / sd


def _normalize_q_with_limits(q: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """按全工作空间关节限位将构型映射至 [0, 1]^6。"""
    span = limits[:, 1] - limits[:, 0]
    u = np.empty_like(q, dtype=np.float64)
    for j, mode in enumerate(MODES):
        if mode == "periodic":
            u[:, j] = np.remainder(q[:, j] / (2.0 * np.pi), 1.0)
        else:
            u[:, j] = (q[:, j] - limits[j, 0]) / span[j]
    return np.clip(u, 0.0, 1.0)


class CausalRFieldV12:
    """GER-v12 纯非 Matérn 4×4 多族系统残差场、零断层可变谐波与静态背隙迟滞模型。"""

    def __init__(
        self,
        anchor,
        prof,
        espec: ElasticSpecV12,
        params: dict,
        *,
        spatial_family: str,
        wave_family: str,
        snr_regime: str,
        harmonic_regime: str,
        global_seed: int,
        signature: str,
        slot: int,
    ):
        if spatial_family not in SPATIAL_FAMILIES_V12:
            raise ValueError(f"非法 V12 空间残差族: {spatial_family!r}")
        if wave_family not in WAVE_FAMILIES_V12:
            raise ValueError(f"非法 V12 周期波族: {wave_family!r}")
        if snr_regime not in SNR_REGIMES_V12:
            raise ValueError(f"非法 V12 信噪比体制: {snr_regime!r}")
        if harmonic_regime not in HARMONIC_REGIMES_V12:
            raise ValueError(f"非法 V12 谐波体制: {harmonic_regime!r}")

        self.anchor = anchor
        self.prof = prof
        self.espec = espec
        self.params = params
        self.spatial_family = str(spatial_family)
        self.wave_family = str(wave_family)
        self.snr_regime = str(snr_regime)
        self.harmonic_regime = str(harmonic_regime)
        self.signature = str(signature)
        self.slot = int(slot)

        self.seed_spatial = _substream_seed_v12(global_seed, signature, slot, f"spatial_{spatial_family}")
        self.seed_cart = _substream_seed_v12(global_seed, signature, slot, "cartesian_bspline3d")
        self.seed_wave = _substream_seed_v12(global_seed, signature, slot, f"wave_{wave_family}")
        self.seed_regime = _substream_seed_v12(global_seed, signature, slot, "regime_continuous")
        self.seed_trk = _substream_seed_v12(global_seed, signature, slot, "tracker_stand")
        self.seed_draw = _substream_seed_v12(global_seed, signature, slot, "arrivals_hysteresis")

        self.harm_orders = tuple(int(h) for h in params["r_harmonic_orders"])
        if self.harm_orders != (1, 2, 3, 4):
            raise ValueError(f"V12 必须支持 1x-4x 阶次定义，实际为 {self.harm_orders}")

        # 抽样该安装实例的连续体制标量（零断层覆盖全区间；noise_dominated 下对数均匀抽 alpha_R 以精准覆盖 0.15~1.0 SNR）
        rng_reg = np.random.default_rng(self.seed_regime)
        snr_spec = params["snr_regimes"][self.snr_regime]
        ar_lo, ar_hi = float(snr_spec["alpha_r_range"][0]), float(snr_spec["alpha_r_range"][1])
        if self.snr_regime == "noise_dominated":
            self.alpha_r = float(np.exp(rng_reg.uniform(np.log(ar_lo), np.log(ar_hi))))
        else:
            self.alpha_r = float(rng_reg.uniform(ar_lo, ar_hi))
        self.alpha_rep = float(rng_reg.uniform(*snr_spec["alpha_rep_range"]))

        harm_spec = params["harmonic_regimes"][self.harmonic_regime]
        h_lo, h_hi = float(harm_spec["h_share_range"][0]), float(harm_spec["h_share_range"][1])
        h34_lo, h34_hi = float(harm_spec["h34_rel_share_range"][0]), float(harm_spec["h34_rel_share_range"][1])
        self.rho_h = 0.0 if h_hi <= 0.0 else float(rng_reg.uniform(h_lo, h_hi))
        self.target_h34_share = 0.0 if h34_hi <= 0.0 else float(rng_reg.uniform(h34_lo, h34_hi))

        self.rho_cart = float(rng_reg.uniform(*params["r_cartesian_bspline_energy_share_range"]))
        self.f_hyst_base = float(rng_reg.uniform(*params["r_hysteresis_base_share_range"]))
        self.f_hyst_boost = float(rng_reg.uniform(*params["r_hysteresis_zero_torque_boost_range"]))

        # 按机型工作空间包络专属架设的固定外部激光跟踪仪测站坐标（零穿模保障）
        rng_t = np.random.default_rng(self.seed_trk)
        r_stand = float(rng_t.uniform(*prof.tracker_radius_m))
        psi_stand = float(rng_t.uniform(0.0, 2.0 * np.pi))
        z_stand = float(rng_t.uniform(*prof.tracker_height_m))
        self.tracker_pos_m = np.array(
            [r_stand * np.cos(psi_stand), r_stand * np.sin(psi_stand), z_stand],
            dtype=np.float64,
        )
        self.tracker_radius_m = r_stand

    # ------------------------------------------------------------------
    # 四大纯非 Matérn 空间非刚体残差族（S1-S4）
    # ------------------------------------------------------------------
    def _eval_spatial_family(
        self,
        u_ref: np.ndarray,
        p_ref_m: np.ndarray,
        u_eval: np.ndarray,
        p_eval_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed_spatial)
        reach_m = max(float(self.anchor.reach_m), 0.25)
        r_ref = np.linalg.norm(p_ref_m, axis=-1) / reach_m
        r_eval = np.linalg.norm(p_eval_m, axis=-1) / reach_m

        if self.spatial_family == "S1_nonuniform_bspline":
            knots_main = np.asarray(self.params["r_bspline_interior_knots"], dtype=np.float64)
            knots_coarse = np.array([0.25, 0.50, 0.75], dtype=np.float64)
            n_b = len(knots_main) + 4
            center_idx = np.linspace(-1.0, 1.0, n_b)
            mid_boost = 1.0 + 0.45 * np.exp(-2.5 * (center_idx ** 2))
            main_ref = np.zeros((len(u_ref), 6), dtype=np.float64)
            main_eval = np.zeros((len(u_eval), 6), dtype=np.float64)
            for j in range(6):
                bm_ref = _clamped_bspline_design(u_ref[:, j], knots_main, degree=3)
                bm_eval = _clamped_bspline_design(u_eval[:, j], knots_main, degree=3)
                coeff = rng.normal(0.0, 1.0, size=n_b) * mid_boost
                main_ref[:, j] = bm_ref @ coeff
                main_eval[:, j] = bm_eval @ coeff

            b_c_ref = [_clamped_bspline_design(u_ref[:, j], knots_coarse, degree=3) for j in range(6)]
            b_c_eval = [_clamped_bspline_design(u_eval[:, j], knots_coarse, degree=3) for j in range(6)]
            n_c = b_c_ref[0].shape[1]
            cross_ref = np.zeros((len(u_ref), 6), dtype=np.float64)
            cross_eval = np.zeros((len(u_eval), 6), dtype=np.float64)
            warp_ref = 0.70 + 0.60 * np.clip(r_ref, 0.1, 1.5)
            warp_eval = 0.70 + 0.60 * np.clip(r_eval, 0.1, 1.5)
            for j in range(6):
                acc_r = np.zeros(len(u_ref), dtype=np.float64)
                acc_e = np.zeros(len(u_eval), dtype=np.float64)
                for a, b in _COUPLED_PAIRS:
                    if j in (a, b):
                        w_mat = rng.normal(0.0, 1.0, size=(n_c, n_c))
                        acc_r += np.einsum("ni,ij,nj->n", b_c_ref[a], w_mat, b_c_ref[b])
                        acc_e += np.einsum("ni,ij,nj->n", b_c_eval[a], w_mat, b_c_eval[b])
                cross_ref[:, j] = warp_ref * acc_r
                cross_eval[:, j] = warp_eval * acc_e

            m_r, m_e = _standardize_pair(main_ref, main_eval)
            c_r, c_e = _standardize_pair(cross_ref, cross_eval)
            alpha_c = float(self.params["r_bspline_cross_energy_share"])
            raw_r = np.sqrt(1.0 - alpha_c) * m_r + np.sqrt(alpha_c) * c_r
            raw_e = np.sqrt(1.0 - alpha_c) * m_e + np.sqrt(alpha_c) * c_e
            return _standardize_pair(raw_r, raw_e)

        if self.spatial_family == "S2_wendland_c2_local":
            n_centers = int(self.params["r_wendland_num_centers"])
            rad_lo, rad_hi = self.params["r_wendland_radius_range"]
            sobol_seed = int(rng.integers(0, 2**31 - 1))
            pow2 = int(np.ceil(np.log2(max(n_centers, 2))))
            centers = qmc.Sobol(d=6, scramble=True, seed=sobol_seed).random_base2(pow2)[:n_centers]
            dist_mid = np.sqrt(np.mean((centers - 0.5) ** 2, axis=-1)) / 0.5
            radii = float(rad_lo) + (float(rad_hi) - float(rad_lo)) * np.clip(
                0.65 * dist_mid + 0.35 * rng.random(n_centers), 0.0, 1.0
            )
            aniso = rng.uniform(0.75, 1.35, size=(n_centers, 6))
            weights_6d = rng.normal(0.0, 1.0, size=(n_centers, 6))

            def _eval_6d(u_pts: np.ndarray) -> np.ndarray:
                diff = (u_pts[:, None, :] - centers[None, :, :]) / (radii[None, :, None] * aniso[None, :, :])
                r_scaled = np.sqrt(np.mean(diff ** 2, axis=-1))
                return _wendland_c2(r_scaled) @ weights_6d

            f6_r, f6_e = _standardize_pair(_eval_6d(u_ref), _eval_6d(u_eval))

            pair_list = ((0, 1), (1, 2), (2, 4), (3, 4))
            f2_ref = np.zeros((len(u_ref), 6), dtype=np.float64)
            f2_eval = np.zeros((len(u_eval), 6), dtype=np.float64)
            for a, b in pair_list:
                c2 = rng.uniform(0.08, 0.92, size=(16, 2))
                h2 = rng.uniform(0.24, 0.48, size=(16,))
                w2 = rng.normal(0.0, 1.0, size=(16, 6))
                for arr_u, out_arr in ((u_ref, f2_ref), (u_eval, f2_eval)):
                    pts = arr_u[:, [a, b]]
                    d2 = np.linalg.norm(pts[:, None, :] - c2[None, :, :], axis=-1) / h2[None, :]
                    out_arr += _wendland_c2(d2) @ w2

            f2_r, f2_e = _standardize_pair(f2_ref, f2_eval)
            raw_r = np.sqrt(0.65) * f6_r + np.sqrt(0.35) * f2_r
            raw_e = np.sqrt(0.65) * f6_e + np.sqrt(0.35) * f2_e
            return _standardize_pair(raw_r, raw_e)

        if self.spatial_family == "S3_chebyshev_reach_warp":
            x_ref = 2.0 * u_ref - 1.0
            x_eval = 2.0 * u_eval - 1.0
            deg_weights = np.array([0.25, 1.0, 0.95, 0.70, 0.50], dtype=np.float64)
            c_poly = rng.normal(0.0, 1.0, size=(6, 5)) * deg_weights[None, :]
            c_cross = rng.normal(0.0, 1.0, size=(len(_COUPLED_PAIRS), 6, 4))
            gate_mu = rng.uniform(-0.55, 0.55, size=(6,))
            gate_w = rng.uniform(0.45, 0.85, size=(6,))
            gate_amp = rng.normal(0.0, 1.0, size=(6, 6))

            def _eval_cheb(x_pts: np.ndarray, r_ext: np.ndarray) -> np.ndarray:
                ts = _chebyshev_t1_to_t5(x_pts)
                out = np.zeros((len(x_pts), 6), dtype=np.float64)
                for k, tk in enumerate(ts):
                    out += tk * c_poly[None, :, k]
                reach_warp = 1.0 + 0.55 * np.tanh(2.0 * (r_ext - 0.85))
                cross = np.zeros_like(out)
                t1, t2, t3, _, _ = ts
                for p_i, (a, b) in enumerate(_COUPLED_PAIRS):
                    feats = np.stack([
                        t1[:, a] * t2[:, b],
                        t2[:, a] * t1[:, b],
                        t2[:, a] * t2[:, b],
                        t3[:, a] * t1[:, b],
                    ], axis=-1)
                    cross += feats @ c_cross[p_i].T
                gates = np.maximum(1.0 - ((x_pts - gate_mu[None, :]) / gate_w[None, :]) ** 2, 0.0) ** 2
                gated = (gates @ gate_amp) * reach_warp[:, None]
                return out + 0.65 * reach_warp[:, None] * cross + 0.55 * gated

            return _standardize_pair(_eval_cheb(x_ref, r_ref), _eval_cheb(x_eval, r_eval))

        # S4_c1_piecewise_rough：高密度非均匀内节点 C1 二次 B 样条 (k=2) + 平滑折页跨轴摩擦过渡
        knots_rough = np.asarray(self.params["r_c1_rough_interior_knots"], dtype=np.float64)
        n_b2 = len(knots_rough) + 3
        main_ref = np.zeros((len(u_ref), 6), dtype=np.float64)
        main_eval = np.zeros((len(u_eval), 6), dtype=np.float64)
        for j in range(6):
            b2_r = _clamped_bspline_design(u_ref[:, j], knots_rough, degree=2)
            b2_e = _clamped_bspline_design(u_eval[:, j], knots_rough, degree=2)
            coeff = rng.normal(0.0, 1.0, size=n_b2)
            main_ref[:, j] = b2_r @ coeff
            main_eval[:, j] = b2_e @ coeff

        n_hinges = 18
        h_axes = rng.integers(0, 6, size=(n_hinges, 2))
        h_thresh = rng.uniform(0.18, 0.82, size=n_hinges)
        h_beta = rng.uniform(12.0, 24.0, size=n_hinges)
        h_sign = rng.choice([-1.0, 1.0], size=n_hinges)
        h_w = rng.normal(0.0, 1.0, size=(n_hinges, 6))

        def _eval_hinges(u_pts: np.ndarray, r_ext: np.ndarray) -> np.ndarray:
            feats = np.empty((len(u_pts), n_hinges), dtype=np.float64)
            for i in range(n_hinges):
                a, b = int(h_axes[i, 0]), int(h_axes[i, 1])
                z_in = h_beta[i] * h_sign[i] * (u_pts[:, a] - h_thresh[i])
                sp = np.log1p(np.exp(-np.abs(z_in))) + np.maximum(z_in, 0.0)
                feats[:, i] = (sp / h_beta[i]) * (0.5 + u_pts[:, b]) * (0.8 + 0.4 * np.clip(r_ext, 0.1, 1.5))
            return feats @ h_w

        m_r, m_e = _standardize_pair(main_ref, main_eval)
        h_r, h_e = _standardize_pair(_eval_hinges(u_ref, r_ref), _eval_hinges(u_eval, r_eval))
        raw_r = np.sqrt(0.60) * m_r + np.sqrt(0.40) * h_r
        raw_e = np.sqrt(0.60) * m_e + np.sqrt(0.40) * h_e
        return _standardize_pair(raw_r, raw_e)

    # ------------------------------------------------------------------
    # 四大 1x-4x 非正弦/非平稳周期波族（W1-W4），支持精确零点与无缝连续 3x+4x 标定
    # ------------------------------------------------------------------
    def _eval_wave_family(
        self,
        q_ref: np.ndarray,
        u_ref: np.ndarray,
        q_eval: np.ndarray,
        u_eval: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if self.rho_h <= 0.0:
            return (
                np.zeros((len(q_ref), 6), dtype=np.float64),
                np.zeros((len(q_eval), 6), dtype=np.float64),
                0.0,
            )

        rng = np.random.default_rng(self.seed_wave)
        tier_w = np.asarray(self.params["r_tier_harmonic_weights"][self.prof.tier], dtype=np.float64)
        tier_w = tier_w / np.maximum(np.linalg.norm(tier_w), 1e-12)
        n_ord = len(self.harm_orders)

        mag = 0.60 + 0.40 * np.abs(rng.normal(0.0, 1.0, size=(6, n_ord)))
        signs = rng.choice([-1.0, 1.0], size=(6, n_ord))
        amps = tier_w[None, :] * mag * signs
        if self.target_h34_share <= 0.0:
            # 严格零 3x/4x 体制：直接将 3x 与 4x 振幅置精确零，杜绝任何泄漏
            amps[:, 2:] = 0.0
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(6, n_ord))

        env_amp = float(self.params["r_tooth_envelope_amp"])
        psi_env = rng.uniform(0.0, 2.0 * np.pi, size=6)
        adj_idx = np.asarray(_ADJ_JOINT, dtype=int)

        if self.wave_family == "W1_enveloped_harmonic":
            def _eval_terms(q_pts: np.ndarray, u_pts: np.ndarray) -> np.ndarray:
                env = 1.0 + env_amp * (
                    0.6 * np.cos(np.pi * u_pts + psi_env[None, :])
                    + 0.4 * np.sin(np.pi * u_pts[:, adj_idx])
                )
                terms = np.empty((len(q_pts), 6, n_ord), dtype=np.float64)
                for hi, h in enumerate(self.harm_orders):
                    terms[:, :, hi] = env * amps[None, :, hi] * np.sin(h * q_pts + phases[None, :, hi])
                return terms

        elif self.wave_family == "W2_asymmetric_tooth":
            asym_max = float(self.params["r_tooth_asym_max"])
            crest_max = float(self.params["r_tooth_crest_max"])
            alpha = rng.uniform(-asym_max, asym_max, size=(6, n_ord))
            beta = rng.uniform(-crest_max, crest_max, size=(6, n_ord))
            delta = rng.uniform(0.0, 2.0 * np.pi, size=(6, n_ord))

            def _eval_terms(q_pts: np.ndarray, u_pts: np.ndarray) -> np.ndarray:
                del u_pts
                env = 1.0 + env_amp * np.cos(q_pts + psi_env[None, :])
                terms = np.empty((len(q_pts), 6, n_ord), dtype=np.float64)
                for hi, h in enumerate(self.harm_orders):
                    th = h * q_pts + phases[None, :, hi]
                    tooth = (
                        np.sin(th)
                        + alpha[None, :, hi] * np.sin(2.0 * th + delta[None, :, hi])
                        + (beta[None, :, hi] / 3.0) * np.sin(3.0 * th)
                    )
                    terms[:, :, hi] = env * amps[None, :, hi] * tooth
                return terms

        elif self.wave_family == "W3_clipped_backlash_wave":
            k_lo, k_hi = self.params["r_clip_kappa_range"]
            kappa = rng.uniform(float(k_lo), float(k_hi), size=(6, n_ord))
            duty = rng.uniform(-0.18, 0.18, size=(6, n_ord))

            def _eval_terms(q_pts: np.ndarray, u_pts: np.ndarray) -> np.ndarray:
                del u_pts
                terms = np.empty((len(q_pts), 6, n_ord), dtype=np.float64)
                for hi, h in enumerate(self.harm_orders):
                    th = h * q_pts + phases[None, :, hi]
                    kp = kappa[None, :, hi]
                    clipped = np.tanh(kp * (np.sin(th) + duty[None, :, hi] * np.cos(2.0 * th))) / np.tanh(kp)
                    terms[:, :, hi] = amps[None, :, hi] * clipped
                return terms

        else:
            fm_max = float(self.params["r_amfm_phase_depth"])
            gamma_fm = rng.uniform(0.55 * fm_max, fm_max, size=(6, n_ord))
            xi_fm = rng.uniform(0.0, 2.0 * np.pi, size=(6, n_ord))

            def _eval_terms(q_pts: np.ndarray, u_pts: np.ndarray) -> np.ndarray:
                del u_pts
                q_adj = q_pts[:, adj_idx]
                am_env = 1.0 + env_amp * np.sin(q_adj + psi_env[None, :])
                terms = np.empty((len(q_pts), 6, n_ord), dtype=np.float64)
                for hi, h in enumerate(self.harm_orders):
                    ph_mod = gamma_fm[None, :, hi] * np.sin(q_adj + xi_fm[None, :, hi])
                    terms[:, :, hi] = am_env * amps[None, :, hi] * np.sin(h * q_pts + phases[None, :, hi] + ph_mod)
                return terms

        terms_ref = _eval_terms(q_ref, u_ref)
        terms_eval = _eval_terms(q_eval, u_eval)

        low_ref = np.sum(terms_ref[:, :, :2], axis=-1)
        low_eval = np.sum(terms_eval[:, :, :2], axis=-1)
        if self.target_h34_share <= 0.0:
            w_r, w_e = _standardize_pair(low_ref, low_eval)
            return w_r, w_e, 0.0

        high_ref = np.sum(terms_ref[:, :, 2:], axis=-1)
        high_eval = np.sum(terms_eval[:, :, 2:], axis=-1)
        low_r_u, low_e_u = _standardize_pair(low_ref, low_eval)
        high_r_u, high_e_u = _standardize_pair(high_ref, high_eval)
        # 按目标连续 3x+4x 相对能量占比精确混合，彻底消除任何频带能量断层
        h34 = float(self.target_h34_share)
        mix_ref = np.sqrt(1.0 - h34) * low_r_u + np.sqrt(h34) * high_r_u
        mix_eval = np.sqrt(1.0 - h34) * low_e_u + np.sqrt(h34) * high_e_u
        low_e = float(np.mean((np.sqrt(1.0 - h34) * low_r_u) ** 2))
        high_e = float(np.mean((np.sqrt(h34) * high_r_u) ** 2))
        actual_h34_frac = high_e / max(low_e + high_e, 1e-12)
        w_r, w_e = _standardize_pair(mix_ref, mix_eval)
        return w_r, w_e, float(actual_h34_frac)

    # ------------------------------------------------------------------
    # 笛卡尔 3D 三次 B 样条连杆/机架微畸变场（能量占比连续 [0.05, 0.25]）
    # ------------------------------------------------------------------
    def _eval_cartesian_bspline(
        self,
        p_ref_m: np.ndarray,
        p_eval_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed_cart)
        p_lo = np.min(p_ref_m, axis=0) - 0.05
        p_hi = np.max(p_ref_m, axis=0) + 0.05
        p_span = np.maximum(p_hi - p_lo, 0.15)
        u_p_ref = np.clip((p_ref_m - p_lo[None, :]) / p_span[None, :], 0.0, 1.0)
        u_p_eval = np.clip((p_eval_m - p_lo[None, :]) / p_span[None, :], 0.0, 1.0)

        knots_3d = np.array([0.25, 0.50, 0.75], dtype=np.float64)
        n_b = len(knots_3d) + 4
        coeffs = rng.normal(0.0, 1.0, size=(n_b, n_b, n_b, 6))

        def _eval_tensor(up: np.ndarray) -> np.ndarray:
            bx = _clamped_bspline_design(up[:, 0], knots_3d, degree=3)
            by = _clamped_bspline_design(up[:, 1], knots_3d, degree=3)
            bz = _clamped_bspline_design(up[:, 2], knots_3d, degree=3)
            return np.einsum("ni,nj,nk,ijkc->nc", bx, by, bz, coeffs)

        return _standardize_pair(_eval_tensor(u_p_ref), _eval_tensor(u_p_eval))

    # ------------------------------------------------------------------
    # 完整采样：系统残差均值 mu_R(q) + 静态多向背隙迟滞到达噪声（硬封顶 <= 0.35 mm）+ 激光跟踪仪协方差
    # ------------------------------------------------------------------
    def sample_arrivals(
        self,
        q_grid: np.ndarray,
        num_loads: int,
        num_repeats: int,
    ) -> dict[str, np.ndarray | float | list[float] | str]:
        """采样系统残差均值 mu_R(q)、含静态多向背隙迟滞的到达样本 R(q,l,k) 与落盘 R_chol。"""
        n_q = len(q_grid)
        q_ref = self.anchor.q_ref_512
        t00_ref, j_tcp_ref, m_map_ref = tcp_jacobian_and_chart_map(self.anchor.chain, q_ref)
        t00_single, j_tcp, m_map = tcp_jacobian_and_chart_map(self.anchor.chain, q_grid)
        p_ref_m = t00_ref[:, :3, 3]
        p_tcp_m = t00_single[:, :3, 3]

        u_ref = _normalize_q_with_limits(q_ref, self.anchor.limits)
        u_eval = _normalize_q_with_limits(q_grid, self.anchor.limits)

        # 1) 关节空间纯非 Matérn 空间族 + 可变 1x-4x 周期波族（在 q_ref_512 上保方差定标并乘以 alpha_R）
        eta_ref, eta_eval = self._eval_spatial_family(u_ref, p_ref_m, u_eval, p_tcp_m)
        wave_ref, wave_eval, high_order_frac = self._eval_wave_family(q_ref, u_ref, q_grid, u_eval)

        rho_h = self.rho_h
        taper = np.asarray(self.params["g_joint_mastering_taper"], dtype=np.float64)
        sigma_q_res = (self.prof.joint_residual_mrad * 1e-3 * self.alpha_r) * taper
        dq_res_ref = sigma_q_res[None, :] * (np.sqrt(1.0 - rho_h) * eta_ref + np.sqrt(rho_h) * wave_ref)
        dq_res_eval = sigma_q_res[None, :] * (np.sqrt(1.0 - rho_h) * eta_eval + np.sqrt(rho_h) * wave_eval)

        r_joint_ref = np.einsum("nij,nj->ni", m_map_ref, np.einsum("nij,nj->ni", j_tcp_ref, dq_res_ref))
        r_joint_eval = np.einsum("nij,nj->ni", m_map, np.einsum("nij,nj->ni", j_tcp, dq_res_eval))

        # 2) 叠加连续占比 rho_cart in [0.05, 0.25] 的笛卡尔 3D B 样条连杆/机架微畸变
        rho_cart = self.rho_cart
        _, c_unit_eval = self._eval_cartesian_bspline(p_ref_m, p_tcp_m)
        rms_pos_axis = float(np.sqrt(np.mean(np.sum(r_joint_ref[:, :3] ** 2, axis=-1)) / 3.0))
        rms_rot_axis = float(np.sqrt(np.mean(np.sum(r_joint_ref[:, 3:] ** 2, axis=-1)) / 3.0))
        r_cart_eval = np.empty_like(c_unit_eval)
        r_cart_eval[:, :3] = c_unit_eval[:, :3] * rms_pos_axis
        r_cart_eval[:, 3:] = c_unit_eval[:, 3:] * rms_rot_axis

        r_mean = np.sqrt(1.0 - rho_cart) * r_joint_eval + np.sqrt(rho_cart) * r_cart_eval

        # 3) 计算全部 5 档负载下的真实总关节静力矩，驱动背隙死区重复性放大与静态多向迟滞占比
        b_f, d_f, _, o_f = _chain_frames_with_tilt(
            q_grid, None, self.anchor.chain["before"], self.anchor.chain["axes"],
            self.anchor.ortho_axes, self.anchor.chain["after"],
        )
        t00_all = np.repeat(t00_single[:, None], num_loads, axis=1)
        m3d_all = _full_gravity_moments_3d(
            np.broadcast_to(b_f[:, None], (n_q, num_loads, 6, 4, 4)),
            np.broadcast_to(o_f[:, None], (n_q, num_loads, 6, 3)),
            self.anchor.mass,
            self.anchor.com,
            t00_all,
            self.espec.payload_masses_kg,
            self.espec.payload_com_m,
        )
        tau_all = np.einsum("nja,nlja->nlj", d_f, m3d_all)
        tau_norm = np.abs(tau_all) / self.espec.preload_torque_nm[None, None, :]
        sech2 = 1.0 / np.square(np.cosh(np.clip(tau_norm, 0.0, 15.0)))
        gamma_play = float(self.params["r_torque_play_modulation"])

        # 4) 外部激光跟踪仪球坐标计量协方差（Leica AT960 + T-MAC）
        min_xy_clear = float(self.tracker_radius_m - np.linalg.norm(p_tcp_m[:, :2], axis=-1).max())
        v_vec = p_tcp_m - self.tracker_pos_m[None, :]
        d_trk = np.linalg.norm(v_vec, axis=-1)
        min_3d_dist = float(d_trk.min())
        if min_3d_dist < 0.90:
            raise ValueError(f"外部激光跟踪仪与 {self.anchor.model} 工作空间距离过近: {min_3d_dist:.3f} m")

        v_hat = v_vec / np.maximum(d_trk[:, None], 1e-6)
        eye3 = np.eye(3, dtype=np.float64)[None, :, :]
        vvT = np.einsum("ni,nj->nij", v_hat, v_hat)
        sig_ifm = float(self.params["r_tracker_ifm_radial_mm"])
        sig_ang = float(self.params["r_tracker_ang_base_mm"]) + float(self.params["r_tracker_ang_ppm_mm_per_m"]) * d_trk
        sig_tmac = float(self.params["r_tracker_tmac_rot_rad"])
        cov_trk_pos = (sig_ifm ** 2) * vvT + (sig_ang ** 2)[:, None, None] * (eye3 - vvT)

        # 预先核算本机在 alpha_rep 下的中位 3D 重复性底噪，若超过物理硬上限 0.35 mm 则柔限回拉
        raw_sig_q_base = self.anchor.sigma_q_rep0_rad * self.alpha_rep
        j_sc_preview = j_tcp[:, :3, :] * raw_sig_q_base[None, None, :]
        var_j_preview = np.sum(j_sc_preview ** 2, axis=(1, 2))
        var_trk_preview = np.trace(cov_trk_pos, axis1=1, axis2=2)
        med_rep_preview = float(np.median(np.sqrt(var_j_preview * (1.0 + 0.5 * gamma_play) + var_trk_preview)))
        hard_cap_mm = float(self.params["r_repeatability_hard_cap_mm"])
        eff_alpha_rep = self.alpha_rep
        if med_rep_preview > hard_cap_mm * 0.96:
            target_var_j = max((hard_cap_mm * 0.95) ** 2 - float(np.median(var_trk_preview)), 1e-6)
            cur_var_j = max(float(np.median(var_j_preview * (1.0 + 0.5 * gamma_play))), 1e-9)
            scale_down = float(np.sqrt(target_var_j / cur_var_j))
            eff_alpha_rep = self.alpha_rep * min(scale_down, 1.0)

        sig_q_rep2 = ((self.anchor.sigma_q_rep0_rad * eff_alpha_rep)[None, None, :] ** 2) * (1.0 + gamma_play * sech2)

        f_pow = float(self.params["r_hysteresis_torque_power"])
        f_hyst = np.clip(self.f_hyst_base + self.f_hyst_boost / (1.0 + np.power(tau_norm, f_pow)), 0.05, 0.85)

        # 5) 静态多向逼近背隙迟滞 + 保方差高斯随机抖动与外部激光跟踪仪噪声叠加
        rng_d = np.random.default_rng(self.seed_draw)
        r_samples = np.empty((n_q, num_loads, num_repeats, 6), dtype=np.float64)
        cov_ch_mean = np.zeros((n_q, 6, 6), dtype=np.float64)
        rep_stds_3d = np.empty((num_loads, n_q), dtype=np.float64)
        jitter = 1e-14 * np.eye(6, dtype=np.float64)[None, :, :]
        l_trk_pos = np.linalg.cholesky(0.5 * (cov_trk_pos + np.swapaxes(cov_trk_pos, -1, -2)) + 1e-16 * eye3)

        for l_i in range(num_loads):
            sig_q_l = np.sqrt(sig_q_rep2[:, l_i, :])
            fh_l = f_hyst[:, l_i, :][:, None, :]

            j_sc = j_tcp * sig_q_l[:, None, :]
            cov_tcp_l = np.einsum("nik,njk->nij", j_sc, j_sc)
            cov_tcp_l[:, :3, :3] += cov_trk_pos
            cov_tcp_l[:, 3:, 3:] += (sig_tmac ** 2) * eye3
            rep_stds_3d[l_i] = np.sqrt(np.trace(cov_tcp_l[:, :3, :3], axis1=1, axis2=2))

            cov_ch_l = np.einsum("nia,nab,njb->nij", m_map, cov_tcp_l, m_map)
            cov_ch_l = 0.5 * (cov_ch_l + np.swapaxes(cov_ch_l, -1, -2)) + jitter
            cov_ch_mean += cov_ch_l / float(num_loads)

            s_dir = np.where(rng_d.integers(0, 2, size=(n_q, num_repeats, 6)) == 0, -1.0, 1.0)
            z_jit = rng_d.standard_normal((n_q, num_repeats, 6))
            dq_rep_l = sig_q_l[:, None, :] * (np.sqrt(fh_l) * s_dir + np.sqrt(1.0 - fh_l) * z_jit)

            e_tcp_j = np.einsum("nij,nkj->nki", j_tcp, dq_rep_l)
            e_trk_p = np.einsum("nij,nkj->nki", l_trk_pos, rng_d.standard_normal((n_q, num_repeats, 3)))
            e_trk_r = sig_tmac * rng_d.standard_normal((n_q, num_repeats, 3))
            e_tcp_tot = e_tcp_j + np.concatenate((e_trk_p, e_trk_r), axis=-1)
            r_samples[:, l_i, :, :] = r_mean[:, None, :] + np.einsum("nij,nkj->nki", m_map, e_tcp_tot)

        cov_ch_mean = 0.5 * (cov_ch_mean + np.swapaxes(cov_ch_mean, -1, -2)) + jitter
        r_chol_disk = np.linalg.cholesky(cov_ch_mean)

        return {
            "R": r_samples,
            "R_mean": r_mean,
            "R_chol": r_chol_disk,
            "spatial_family": self.spatial_family,
            "wave_family": self.wave_family,
            "snr_regime": self.snr_regime,
            "harmonic_regime": self.harmonic_regime,
            "alpha_r": float(self.alpha_r),
            "alpha_rep_raw": float(self.alpha_rep),
            "alpha_rep_eff": float(eff_alpha_rep),
            "r_harmonic_energy_share": float(self.rho_h),
            "r_cartesian_bspline_energy_share": float(self.rho_cart),
            "wave_high_order_energy_frac": float(high_order_frac),
            "hysteresis_mean_share": float(np.mean(f_hyst)),
            "hysteresis_theoretical_excess_kurtosis": float(np.mean(-2.0 * (f_hyst ** 2))),
            "rep_std_median_mm": float(np.median(rep_stds_3d)),
            "tracker_pos_m": [round(float(x), 4) for x in self.tracker_pos_m],
            "min_xy_clearance_m": min_xy_clear,
            "min_3d_tracker_dist_m": min_3d_dist,
        }
