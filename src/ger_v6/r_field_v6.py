"""GER-v6 Option R-B: Installation-unique configuration-conditioned distribution-parameter field (R).

Mathematical Formulation:
For each physical robot installation I = (signature, slot), this module constructs a unique,
deterministic, smooth distribution-parameter field over the 6-axis configuration space Q:

    F_I : q -> theta_I(q) = (mu_R,I(q), Sigma_R,I(q))

1. Every installation I draws its own unique field hyperparameters (amplitudes, ARD lengthscales,
   per-joint repeatability wear multipliers, heteroscedastic modulation depth, sensor floor) AND
   its own unique continuous 6D Matern-3/2 RKHS function realizations over M=256 scrambled Sobol
   inducing knots. Thus two installations (even of the exact same robot model!) possess genuinely
   distinct field functions F_{I1} != F_{I2}.
2. For a fixed installation I:
   - Evaluating F_I at the exact same q always returns bit-identical (mu_R,I(q), Sigma_R,I(q)).
   - Nearby configurations q1 ~ q2 produce smoothly close yet distinct (mu_R,I, Sigma_R,I) via
     continuous C^1 Matern-3/2 basis functions and C^inf kinematic Jacobians J_tcp(q).
   - Sigma_R,tcp,I(q) = J_tcp(q) diag(sigma_{q,I}^2(q)) J_tcp(q)^T + exp(gamma_0 g_0(q)) Sigma_sensor
     captures true kinematic lever-arm anisotropy and spatial roughness modulation, then maps
     exactly into the SE(3) left logarithm chart via M_{chart<-tcp}(q) so rotation noise acts at
     the TCP without artificial base-origin lever swing.
3. On every physical arrival (q_i, load_l, repeat_k), an independent sample is drawn:
       r_{i,l,k} = mu_R,I(q_i) + L_R,I(q_i) * eps_{i,l,k},    eps_{i,l,k} ~ i.i.d. N(0, I_6).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
for _sub in ("geu_v5_2_1", "geu_v5_2", "geu_v5"):
    _p = str(ROOT / "docs" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geu_v5.physics import chain_frames, skew  # noqa: E402
from .geometry_v6 import characteristic_reach
from .robots_v6 import get_profile


def _substream_seed(global_seed: int, signature: str, slot: int, tag: str) -> int:
    payload = json.dumps(["ger-v6.0", "R-field", int(global_seed), str(signature), int(slot), str(tag)],
                         ensure_ascii=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:16], "big")


def _matern32_kernel(x1: np.ndarray, x2: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    d = cdist(x1 / lengths[None, :], x2 / lengths[None, :], metric="euclidean")
    a = np.sqrt(3.0) * d
    return (1.0 + a) * np.exp(-a)


@dataclass(frozen=True)
class ContinuousGPField:
    """Exact continuous C^1 Matern-3/2 function f: [0, 1]^6 -> R^D anchored on M Sobol knots."""
    knots: np.ndarray        # (M, 6) in [0, 1]^6
    lengths: np.ndarray      # (6,) ARD lengthscales in normalized joint coordinates
    chol_uu: np.ndarray      # (M, M) lower Cholesky of K(U, U)
    dual_weights: np.ndarray  # (M, D) L_uu^(-T) @ z_std, where z_std ~ N(0, I)

    @classmethod
    def create(
        cls,
        num_knots: int,
        out_dim: int,
        lengths: np.ndarray,
        seed_int: int,
    ) -> "ContinuousGPField":
        rng = np.random.default_rng(seed_int)
        sobol = qmc.Sobol(d=6, scramble=True, seed=int(rng.integers(2**31)))
        # num_knots should be power of 2 (e.g., 256 = 2^8)
        m_pow = int(np.round(np.log2(num_knots)))
        if 2 ** m_pow != num_knots:
            raise ValueError("num_knots must be a power of 2 for scrambled Sobol knots")
        knots = sobol.random_base2(m_pow)
        k_uu = _matern32_kernel(knots, knots, lengths) + 1e-9 * np.eye(num_knots)
        chol_uu = cholesky(k_uu, lower=True, check_finite=True)
        z = rng.standard_normal((num_knots, out_dim))
        # Solve L_uu^T @ alpha = z so Var[k(x, U) @ alpha] = k(x, U) K_uu^(-1) k(U, x) <= 1
        dual = solve_triangular(chol_uu.T, z, lower=False, check_finite=True)
        return cls(knots=knots, lengths=lengths.copy(), chol_uu=chol_uu, dual_weights=dual)

    def __call__(self, u_norm: np.ndarray) -> np.ndarray:
        """Evaluate continuous smooth field at arbitrary normalized coordinates u_norm (N, 6)."""
        k_xu = _matern32_kernel(u_norm, self.knots, self.lengths)  # (N, M)
        # Normalize local projection norm slightly so marginal prior variance equals 1.0 everywhere
        v = solve_triangular(self.chol_uu, k_xu.T, lower=True, check_finite=True)  # (M, N)
        proj_std = np.sqrt(np.maximum(np.sum(v * v, axis=0), 0.25))[:, None]
        return (k_xu @ self.dual_weights) / proj_std


def tcp_jacobian_and_chart_map(chain: dict, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute nominal TCP pose, TCP geometric Jacobian J_tcp [mm/rad, rad/rad], and chart map M_{chart<-tcp}.

    Returns:
      t00: (N, 4, 4) nominal flange/TCP pose in metres
      j_tcp: (N, 6, 6) mapping delta_q (rad) -> [delta_p_tcp (mm), delta_phi (rad)]
      m_chart_from_tcp: (N, 6, 6) mapping [dp_tcp_mm, dphi_rad] -> left-chart [drho_mm, dphi_rad]
    """
    q = np.asarray(q, dtype=float)
    bodies, directions, origins = chain_frames(q, chain["before"], chain["axes"], chain["after"])
    t00 = bodies[..., -1, :, :] @ chain["flange"]  # (N, 4, 4)
    p_tcp = t00[..., :3, 3]  # (N, 3) in metres

    # Linear velocity Jacobian columns: a_j x (p_tcp - o_j), converted to mm/rad
    lever = p_tcp[:, None, :] - origins  # (N, 6, 3)
    jv_mm = 1000.0 * np.cross(directions, lever)  # (N, 6, 3)
    jw_rad = directions  # (N, 6, 3)

    j_tcp = np.empty((len(q), 6, 6), dtype=float)
    j_tcp[:, :3, :] = np.swapaxes(jv_mm, 1, 2)
    j_tcp[:, 3:, :] = np.swapaxes(jw_rad, 1, 2)

    # Left SE(3) chart twist: drho_mm = dp_tcp_mm - 1000 * (dphi x p_tcp) = dp_tcp_mm + 1000 * [p_tcp]_x dphi
    m_map = np.broadcast_to(np.eye(6, dtype=float), (len(q), 6, 6)).copy()
    m_map[:, :3, 3:] = 1000.0 * skew(p_tcp)
    return t00, j_tcp, m_map


class InstallationRFieldV6:
    """Installation-unique configuration-conditioned distribution-parameter field F_I(q)."""

    def __init__(
        self,
        model_name: str,
        chain: dict,
        bounds: np.ndarray,
        modes: tuple[str, ...],
        params: dict,
        *,
        global_seed: int,
        signature: str,
        slot: int,
    ):
        self.model_name = model_name
        self.chain = chain
        self.bounds = np.asarray(bounds, dtype=float)
        self.modes = tuple(modes)
        self.signature = signature
        self.slot = int(slot)
        self.global_seed = int(global_seed)

        if self.bounds.shape != (6, 2) or np.any(self.bounds[:, 0] >= self.bounds[:, 1]):
            raise ValueError("Invalid 6-axis joint bounds for InstallationRFieldV6")

        profile, _ = get_profile(model_name)
        self.reach_m = characteristic_reach(chain)
        self.iso9283_mm = float(profile.iso9283_repeatability_mm)

        # Draw installation-unique field hyperparameters (different for every installation slot!)
        hp_rng = np.random.default_rng(_substream_seed(global_seed, signature, slot, "hyperparams"))
        num_knots = int(params.get("r_num_inducing_knots", 256))

        base_len_mu = np.asarray(params["r_mean_base_lengths"], dtype=float)
        base_len_sig = np.asarray(params["r_cov_base_lengths"], dtype=float)

        self.kappa_mu = float(np.exp(hp_rng.uniform(-0.26, 0.26)))
        self.lengths_mu = base_len_mu * np.exp(hp_rng.uniform(-0.18, 0.18, size=6))

        self.kappa_rep = float(np.exp(hp_rng.uniform(-0.26, 0.32)))
        self.joint_rep_factors = np.exp(hp_rng.uniform(-0.20, 0.20, size=6))
        self.gamma_sigma = float(hp_rng.uniform(
            float(params["r_heteroscedastic_gamma_min"]),
            float(params["r_heteroscedastic_gamma_max"]),
        ))
        self.lengths_sigma = base_len_sig * np.exp(hp_rng.uniform(-0.18, 0.18, size=6))

        self.kappa_amb = float(np.exp(hp_rng.uniform(-0.20, 0.24)))
        self.gamma_amb = float(hp_rng.uniform(0.10, 0.24))

        # Calibrate physical scales:
        # 1) Unmodeled deterministic systematic residual mean mu_R(q) (~0.15 - 0.38 mm RMS)
        reach_factor = (self.reach_m / 1.20) ** 0.35
        self.mu_joint_rad_scale = (
            float(params["r_mean_joint_mrad"]) * 1e-3 * self.kappa_mu / max(self.reach_m, 0.45) ** 0.65
        ) * np.array([1.0, 1.0, 1.0, 1.15, 1.25, 1.35], dtype=float)
        self.mu_tcp_pos_mm_scale = float(params["r_mean_tcp_mm"]) * self.kappa_mu * reach_factor
        self.mu_tcp_rot_rad_scale = float(params["r_mean_rot_rad"]) * self.kappa_mu

        # 2) Joint repeatability baseline anchored to ISO 9283 (+/- RP_l ~ 3 * sigma_3D)
        # Convert 3D TCP ISO repeatability to characteristic per-joint angular repeatability std
        sigma_3d_rep_mm = (self.iso9283_mm / 3.0) * float(params["r_repeatability_scale"]) * self.kappa_rep
        # Characteristic RMS lever across 6 joints is ~ 1.15 * reach_m (1150 * reach_m in mm)
        sigma_q_base_rad = (sigma_3d_rep_mm / (1150.0 * max(self.reach_m, 0.35)))
        wrist_taper = np.array([0.95, 1.00, 1.05, 1.20, 1.30, 1.40], dtype=float)
        self.sigma_q0_rad = sigma_q_base_rad * wrist_taper * self.joint_rep_factors

        # 3) Laser-tracker / ambient metrology floor at TCP (independent of arm Jacobian singularity)
        self.sensor_pos_std_mm = float(params["r_sensor_pos_mm"]) * self.kappa_amb
        self.sensor_rot_std_rad = float(params["r_sensor_rot_rad"]) * self.kappa_amb

        # Construct installation-unique continuous smooth GP functions
        self.gp_eta_q = ContinuousGPField.create(
            num_knots, 6, self.lengths_mu,
            _substream_seed(global_seed, signature, slot, "gp_eta_q"),
        )
        self.gp_eta_tcp = ContinuousGPField.create(
            num_knots, 6, self.lengths_mu,
            _substream_seed(global_seed, signature, slot, "gp_eta_tcp"),
        )
        self.gp_logvar = ContinuousGPField.create(
            num_knots, 7, self.lengths_sigma,
            _substream_seed(global_seed, signature, slot, "gp_logvar"),
        )

    def normalize_q(self, q: np.ndarray) -> np.ndarray:
        """Map physical joint angles q (N, 6) into canonical [0, 1]^6 box."""
        q = np.asarray(q, dtype=float)
        if q.ndim == 1:
            q = q[None, :]
        if q.ndim != 2 or q.shape[1] != 6 or not np.isfinite(q).all():
            raise ValueError("Expected finite (N, 6) joint configuration array")
        lo = self.bounds[:, 0]
        span = self.bounds[:, 1] - self.bounds[:, 0]
        u = np.empty_like(q)
        for j, mode in enumerate(self.modes):
            if mode == "periodic":
                u[:, j] = np.round(np.remainder(q[:, j] / (2.0 * np.pi), 1.0), 13) % 1.0
            else:
                u[:, j] = (q[:, j] - lo[j]) / span[j]
        return u

    def distribution_params(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """Deterministic field evaluation q -> (mu_R(q), Sigma_R(q)) in both chart and TCP frames."""
        q_arr = np.asarray(q, dtype=float)
        single = q_arr.ndim == 1
        if single:
            q_arr = q_arr[None, :]

        u = self.normalize_q(q_arr)
        _, j_tcp, m_map = tcp_jacobian_and_chart_map(self.chain, q_arr)

        # 1) Smooth local mean mu_R(q)
        eta_q = self.gp_eta_q(u) * self.mu_joint_rad_scale[None, :]  # (N, 6) rad
        raw_tcp = self.gp_eta_tcp(u)
        eta_tcp = np.column_stack((
            raw_tcp[:, :3] * self.mu_tcp_pos_mm_scale,
            raw_tcp[:, 3:] * self.mu_tcp_rot_rad_scale,
        ))
        mu_tcp = np.einsum("nij,nj->ni", j_tcp, eta_q) + eta_tcp
        mu_chart = np.einsum("nij,nj->ni", m_map, mu_tcp)

        # 2) Smooth local heteroscedastic anisotropic covariance Sigma_R(q)
        g_mod = np.clip(self.gp_logvar(u), -3.0, 3.0)  # (N, 7)
        sigma_q = self.sigma_q0_rad[None, :] * np.exp(0.5 * self.gamma_sigma * g_mod[:, 1:])  # (N, 6)
        amb_mult = np.exp(self.gamma_amb * g_mod[:, 0])  # (N,)

        sensor_diag = np.array(
            [self.sensor_pos_std_mm ** 2] * 3 + [self.sensor_rot_std_rad ** 2] * 3,
            dtype=float,
        )
        # Sigma_tcp(q) = J_tcp diag(sigma_q^2) J_tcp^T + amb_mult * Sigma_sensor
        j_scaled = j_tcp * sigma_q[:, None, :]  # (N, 6, 6)
        cov_tcp = np.einsum("nik,njk->nij", j_scaled, j_scaled) + amb_mult[:, None, None] * np.diag(sensor_diag)[None, :, :]
        cov_tcp = 0.5 * (cov_tcp + np.swapaxes(cov_tcp, -1, -2))

        cov_chart = np.einsum("nia,nab,njb->nij", m_map, cov_tcp, m_map)
        cov_chart = 0.5 * (cov_chart + np.swapaxes(cov_chart, -1, -2))

        chol_tcp = np.linalg.cholesky(cov_tcp)
        chol_chart = np.linalg.cholesky(cov_chart)

        out = {
            "mu_chart": mu_chart,
            "cov_chart": cov_chart,
            "chol_chart": chol_chart,
            "mu_tcp": mu_tcp,
            "cov_tcp": cov_tcp,
            "chol_tcp": chol_tcp,
        }
        if single:
            return {k: v[0] for k, v in out.items()}
        return out

    def sample_arrivals(
        self,
        q: np.ndarray,
        num_loads: int,
        num_repeats: int,
        *,
        arrival_tag: str = "arrivals",
    ) -> dict[str, np.ndarray]:
        """Evaluate field parameters at q (N, 6) and draw independent arrival realizations (N, L, K, 6)."""
        params = self.distribution_params(q)
        mu_chart = params["mu_chart"]      # (N, 6)
        chol_chart = params["chol_chart"]  # (N, 6, 6)

        rng = np.random.default_rng(
            _substream_seed(self.global_seed, self.signature, self.slot, arrival_tag)
        )
        eps = rng.standard_normal((len(q), num_loads, num_repeats, 6))
        jitter = np.einsum("nij,nlkj->nlki", chol_chart, eps)
        r_chart = mu_chart[:, None, None, :] + jitter

        return {
            "R": r_chart,                  # (N, L, K, 6) independent per-arrival realizations
            "R_mean": mu_chart,            # (N, 6) exact true distribution mean in SE(3) chart
            "R_chol": chol_chart,          # (N, 6, 6) exact true distribution lower Cholesky in SE(3) chart
            "R_tcp_mean": params["mu_tcp"],
            "R_tcp_chol": params["chol_tcp"],
        }

    def summary_metadata(self) -> dict:
        """Compact JSON-serializable summary of this installation's unique R-field parameters."""
        return {
            "iso9283_repeatability_mm": self.iso9283_mm,
            "kappa_mu": self.kappa_mu,
            "lengths_mu": self.lengths_mu.tolist(),
            "kappa_rep": self.kappa_rep,
            "joint_rep_factors": self.joint_rep_factors.tolist(),
            "gamma_sigma": self.gamma_sigma,
            "lengths_sigma": self.lengths_sigma.tolist(),
            "kappa_amb": self.kappa_amb,
            "gamma_amb": self.gamma_amb,
            "sigma_q0_rad": self.sigma_q0_rad.tolist(),
            "sensor_pos_std_mm": self.sensor_pos_std_mm,
            "sensor_rot_std_rad": self.sensor_rot_std_rad,
        }
