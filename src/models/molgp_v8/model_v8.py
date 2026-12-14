"""MO-LGP Model Architecture (v8): Clean Morphology-Amortized Orthogonal Lie-Algebraic GP.

Eliminates stitched patches while achieving full mathematical self-consistency:
1. Morphology-Amortized Prior `KGHyperPrior` with minimum compliance coefficient-of-variation
   floor (`min_e_cv=0.38`) so multi-load real robots adapt freely to true structural/fixture
   compliance while single-load robots remain safely anchored.
2. Dual-Tier Operator-Orthogonal Kernel `tilde_K_perp^{(M)}` over 160 deterministic 6D Halton nodes.
3. Coherent 6x6 Adjoint-Pushforward Heteroscedastic Aleatoric Measure `Sigma_rep^{(M)}(q)` strictly
   decoupled from deterministic basis-discrepancy variance `Sigma_disc`.
4. Exact Universal-Kriging Cone-Consistent Epistemic + Query Latent-Load Predictive Covariance.
5. Clean Inductive Hybrid `[Base+Tip (12) + Bounded Neural Operator]` in chainless views (removing
   harmful small-sample support boundary subtraction).
6. Strictly Single-Factor Ablation Flags (zero multi-mechanism bundling).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docs.geu_v5.geu_v5.physics import chart_log  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v8.metrics_v8 import PredictionV8  # noqa: E402
from src.models.ger_aolgp_v7.aolgp_model import BoundaryOrthogonalLatentBasis  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj.robot_graph import KGHyperPrior, extract_robot_graph  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_phyj_v6.priors_v6 import matern32_ard_np  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402
from src.models.molgp_v8.solver_v8 import (  # noqa: E402
    MOLGPSolveResult,
    MOLGPSolverV8,
    build_operator_orthogonal_factors,
    halton_sequence_6d,
)

VALID_ABLATIONS_V8 = (
    None,                           # Clean full MO-LGP (with single-pass Cochran cal & shifted physical cone)
    "ab_no_ortho_kernel",           # Single-factor: disable K_perp projection ONLY
    "ab_no_cone_schur",             # Single-factor: disable Mahalanobis cone-Schur coupling ONLY
    "ab_no_morph_prior",            # Single-factor: disable graph morphology prior ONLY
    "ab_no_adjoint_het",            # Single-factor: disable 6x6 Adjoint-Heteroscedastic measure ONLY
    "ab_no_cochran_cal",            # Single-factor: disable 2-component Cochran posterior variance calibration ONLY
    "ab_single_gn",                 # Single-factor: 1-step tangent linearization instead of 3-step SE(3) Laplace-GN
    "ab_no_latent_load_phys",       # Single-factor: disable no_load 54-D latent-wrench physics ONLY
    "ab_add_legacy_eb_patch",       # Subtraction check: re-enable legacy 2-pass heuristic Online-EB patch
    "ab_add_legacy_boundary_orth",  # Subtraction check: re-enable legacy chainless support Pi_partial subtraction
)

_HALTON_160_V8 = halton_sequence_6d(160, skip=17)


@dataclass
class MOLGPOutputV8:
    base: MOLGPSolveResult
    rep_cov_qry_cfg: torch.Tensor    # [M_cfg, 6, 6] pure intrinsic aleatoric repeatability Sigma_rep(q)
    pred_cov_cond: torch.Tensor      # [Q_rows, 6, 6] exact full predictive covariance per query condition
    disc_var_diag: torch.Tensor      # [6] deterministic basis-discrepancy variance floor
    prior_mu_z: torch.Tensor         # [d] morphology prior mean (for transparent Prior vs Posterior K audit)


class MOLGPv8(nn.Module):
    """MO-LGP: Clean Morphology-Amortized Orthogonal Lie-Algebraic Gaussian Process."""

    def __init__(
        self,
        graph_stats: dict,
        phys_mean: np.ndarray,
        phys_chol: np.ndarray,
        phys_shared: np.ndarray,
        phys_row: np.ndarray,
        r_mean_sd: np.ndarray,
        r_arrival_sd: np.ndarray,
        r_length: np.ndarray,
        config: dict | None = None,
    ):
        super().__init__()
        self.graph_stats = graph_stats
        self.config = dict(config or {})
        self.ablation = self.config.get("ablation")
        if self.ablation not in VALID_ABLATIONS_V8:
            raise ValueError(f"Unknown MOLGPv8 ablation flag: {self.ablation!r}")

        hp_ablation = "H_ab1_no_hyperprior" if self.ablation == "ab_no_morph_prior" else None
        hidden = int(self.config.get("hidden", 96))
        dropout = float(self.config.get("dropout", 0.05))
        self.min_e_cv = float(self.config.get("min_e_cv", 0.38))

        arr_var = np.asarray(r_arrival_sd, dtype=np.float64) ** 2
        if self.ablation == "ab_no_adjoint_het":
            eff_phys_row = np.asarray(phys_row, dtype=np.float64)
        else:
            eff_phys_row = np.maximum(
                np.asarray(phys_row, dtype=np.float64) - 0.85 * arr_var,
                0.15 * np.asarray(phys_row, dtype=np.float64),
            )

        self.hyperprior = KGHyperPrior(
            stats=graph_stats,
            phys_mean=phys_mean,
            phys_chol=phys_chol,
            phys_shared=phys_shared,
            phys_row=eff_phys_row,
            hidden=hidden,
            steps=int(self.config.get("steps", 3)),
            g_rank=int(self.config.get("g_rank", 8)),
            e_rank=int(self.config.get("e_rank", 2)),
            dropout=dropout,
            ablation=hp_ablation,
        )
        self.latent_basis = BoundaryOrthogonalLatentBasis(
            width=int(self.config.get("neural_width", 256)),
            dropout=float(self.config.get("neural_dropout", 0.05)),
        )

        self.het_joint_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.het_sensor_head = nn.Sequential(
            nn.Linear(4 * hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )
        self.ortho_lambda_head = nn.Sequential(
            nn.Linear(4 * hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2),
        )
        for hd in (self.het_joint_head[-1], self.het_sensor_head[-1], self.ortho_lambda_head[-1]):
            nn.init.zeros_(hd.weight)
            nn.init.zeros_(hd.bias)

        # Initialize near realistic ISO-9283 joint repeatability (~2e-5 rad) and laser-tracker floor (~0.02 mm)
        self.log_sigma_q_base = nn.Parameter(torch.full((6,), math.log(2.0e-5), dtype=torch.float64))
        self.log_sigma_sens_base = nn.Parameter(
            torch.tensor([math.log(0.022), math.log(3.2e-5)], dtype=torch.float64)
        )
        self.log_ortho_lambda_base = nn.Parameter(
            torch.tensor([math.log(0.08), math.log(0.08)], dtype=torch.float64)
        )
        self.log_homo_rep_mult = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.log_qry_disc_mult = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        gn_steps = 1 if self.ablation == "ab_single_gn" else int(self.config.get("gn_steps", 3))
        cone_schur = (self.ablation != "ab_no_cone_schur")
        cochran_cal = (self.ablation != "ab_no_cochran_cal")
        legacy_eb = (self.ablation == "ab_add_legacy_eb_patch")

        self.solver = MOLGPSolverV8(
            gn_steps=gn_steps,
            positive_e=True,
            cone_schur=cone_schur,
            cochran_calibrate=cochran_cal,
            legacy_eb_patch=legacy_eb,
        )

        e_res_only = np.maximum(np.asarray(phys_row, dtype=np.float64) - arr_var, 1e-12)
        self.multiload_row_floor_frac = float(self.config.get("multiload_row_floor_frac", 0.30))

        self.register_buffer("phys_mean_anchor", torch.tensor(phys_mean, dtype=torch.float64))
        self.register_buffer("phys_chol_anchor", torch.tensor(phys_chol, dtype=torch.float64))
        self.register_buffer("r_mean_sd_anchor", torch.tensor(r_mean_sd, dtype=torch.float64))
        self.register_buffer("r_arrival_sd_anchor", torch.tensor(r_arrival_sd, dtype=torch.float64))
        self.register_buffer("r_length_anchor", torch.tensor(r_length, dtype=torch.float64))
        self.register_buffer("e_res_only_anchor", torch.tensor(e_res_only, dtype=torch.float64))

        self._anchors = {
            "phys_mean": np.asarray(phys_mean, dtype=np.float64),
            "phys_chol": np.asarray(phys_chol, dtype=np.float64),
            "phys_shared": np.asarray(phys_shared, dtype=np.float64),
            "phys_row": np.asarray(phys_row, dtype=np.float64),
            "r_mean_sd": np.asarray(r_mean_sd, dtype=np.float64),
            "r_arrival_sd": np.asarray(r_arrival_sd, dtype=np.float64),
            "r_length": np.asarray(r_length, dtype=np.float64),
        }
        self._quad_cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _to_t(self, arr, dtype=torch.float64) -> torch.Tensor:
        if isinstance(arr, np.ndarray) and not arr.flags.writeable:
            arr = arr.copy()
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    def _get_robot_quadrature_basis(self, robot: Robot, span_np: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        f = np.asarray(robot.features, dtype=np.float64)
        if not (bool(f[188]) and bool(f[208]) and bool(f[227])):
            return None
        lim = np.asarray(robot.limits, dtype=np.float64) if robot.limits is not None else np.c_[
            np.full(6, -np.pi), np.full(6, np.pi)
        ]
        key = np.round(np.r_[f, lim.ravel()], 7).tobytes()
        cached = self._quad_cache.get(key)
        if cached is not None:
            return cached

        q_lo, q_hi = lim[:, 0], lim[:, 1]
        u_box = 0.05 + 0.90 * _HALTON_160_V8
        q_nu = q_lo[None, :] + u_box * (q_hi - q_lo)[None, :]
        zeros_m = np.zeros(len(q_nu), dtype=np.float64)
        zeros_c = np.zeros((len(q_nu), 3), dtype=np.float64)
        design_nu, b_mode, _ = build_basis(robot, q_nu, zeros_m, zeros_c)
        if design_nu is None or b_mode != "full":
            return None
        x_nu = q_nu / span_np[None, :]
        out = (x_nu.astype(np.float64), design_nu.astype(np.float64))
        if len(self._quad_cache) < 256:
            self._quad_cache[key] = out
        return out

    def _apply_compliance_cv_floor(self, prior: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Ensure elastic compliance prior std >= min_e_cv * mu_e so multi-load real robots never over-shrink."""
        if self.min_e_cv <= 0.0:
            return prior
        mu_z = prior["mu_z"]
        chol_z = prior["chol_z"]
        if mu_z.shape[0] < 48:
            return prior
        mu_e = mu_z[42:48]
        cov_e = chol_z[42:48, 42:48] @ chol_z[42:48, 42:48].transpose(-1, -2)
        diag_e = torch.diagonal(cov_e)
        min_var = (self.min_e_cv * mu_e) ** 2
        extra_var = torch.clamp(min_var - diag_e, min=0.0)
        cov_e_new = cov_e + torch.diag(extra_var)
        chol_new = chol_z.clone()
        chol_new[42:48, 42:48] = torch.linalg.cholesky(0.5 * (cov_e_new + cov_e_new.T))
        return {**prior, "chol_z": chol_new}

    def _decode_morphology_diffusion_and_ortho(
        self,
        nodes_t: torch.Tensor | None,
        edges_t: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.ablation == "ab_no_morph_prior" or nodes_t is None or edges_t is None:
            dq_mod = torch.zeros(6, dtype=torch.float64, device=self.device)
            ds_mod = torch.zeros(2, dtype=torch.float64, device=self.device)
            dl_mod = torch.zeros(2, dtype=torch.float64, device=self.device)
        else:
            h = self.hyperprior.encode_graph(nodes_t, edges_t)
            g_pool = torch.cat((h[0], h[1:7].mean(0), h[1:7].amax(0), h[7]), dim=-1)
            dq_mod = self.het_joint_head(h[1:7]).squeeze(-1).to(torch.float64)
            ds_mod = self.het_sensor_head(g_pool).to(torch.float64)
            dl_mod = self.ortho_lambda_head(g_pool).to(torch.float64)

        sigma_q = torch.exp(torch.clamp(self.log_sigma_q_base + dq_mod, math.log(1e-6), math.log(3e-3)))
        sigma_s = torch.exp(torch.clamp(self.log_sigma_sens_base + ds_mod, math.log(1e-6), math.log(1.0)))
        sens_var = torch.stack((
            sigma_s[0] ** 2, sigma_s[0] ** 2, sigma_s[0] ** 2,
            sigma_s[1] ** 2, sigma_s[1] ** 2, sigma_s[1] ** 2,
        ))
        ortho_lam = torch.exp(
            torch.clamp(self.log_ortho_lambda_base + dl_mod, math.log(2e-4), math.log(2.0))
        ).repeat_interleave(3)
        return sigma_q, sens_var, ortho_lam

    def _eval_pure_aleatoric_rep_cov(
        self,
        sigma_q: torch.Tensor,
        sens_var: torch.Tensor,
        j_tcp: torch.Tensor | None,
        m_map: torch.Tensor | None,
        n_pts: int,
        *,
        chainless: bool = False,
    ) -> torch.Tensor:
        """Evaluate PURE intrinsic aleatoric repeatability covariance Sigma_rep(q) [N, 6, 6] (never polluted by basis disc!)."""
        use_het = (
            self.ablation != "ab_no_adjoint_het"
            and not chainless
            and j_tcp is not None
            and m_map is not None
        )
        if not use_het:
            mult = torch.exp(torch.clamp(self.log_homo_rep_mult, -2.5, 2.5)).repeat_interleave(3)
            var_diag = (self.r_arrival_sd_anchor * mult) ** 2 + 1e-12
            return torch.diag(var_diag).unsqueeze(0).expand(n_pts, -1, -1)

        j_sc = j_tcp * sigma_q[None, None, :]
        cov_tcp = torch.matmul(j_sc, j_sc.transpose(-1, -2)) + torch.diag(sens_var)[None, :, :]
        cov_chart = torch.matmul(torch.matmul(m_map, cov_tcp), m_map.transpose(-1, -2))
        cov_chart = 0.5 * (cov_chart + cov_chart.transpose(-1, -2))
        floor_6 = torch.tensor([1e-10, 1e-10, 1e-10, 1e-13, 1e-13, 1e-13], dtype=torch.float64, device=self.device)
        return cov_chart + torch.diag(floor_6)[None, :, :]

    def _assemble_condition_pred_cov(
        self,
        res: MOLGPSolveResult,
        qry_cfg_inv: torch.Tensor,          # [Q_rows] long mapping row -> unique config [0..M_cfg-1]
        rep_cov_qry_cfg: torch.Tensor,      # [M_cfg, 6, 6] pure aleatoric repeatability
        disc_var_diag: torch.Tensor,        # [6] deterministic basis-discrepancy variance
        e_unit_qry: torch.Tensor | None = None,      # [Q_rows, 6, 6] for 'no_load'
        noload_row_sd: torch.Tensor | None = None,   # [6] for 'no_load'
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact condition-level predictive covariance [Q_rows, 6, 6] & epistemic factor J_epi [Q_rows, d, 6]."""
        s = res.r_scale_eff
        k_diag = res.k_diag_qry  # [M_cfg, 6]

        # 1. Config-level Orthogonal GP Posterior Covariance [M_cfg, 6, 6]
        if res.full_axis_mode:
            red_diag = (res.reduction ** 2).sum(dim=1).T  # [M_cfg, 6]
            gp_diag = torch.clamp(k_diag - red_diag, min=1e-7) * (s * s)[None, :]
            gp_cov_cfg = torch.diag_embed(gp_diag)
        else:
            red_m = res.reduction.permute(1, 0, 2)  # [M_cfg, R_eff, 6]
            red_cov = torch.matmul(red_m.transpose(-1, -2), red_m)
            norm_cov = torch.diag_embed(k_diag) - red_cov
            gp_cov_cfg = norm_cov * (s[None, :, None] * s[None, None, :])

        # 2. Exact Universal-Kriging Cone-Consistent Parameter Epistemic Covariance [Q_rows, 6, 6]:
        #    D_net[q] = P_qry[q]^T - gp_u_sens[:, cfg_inv[q], :]  -> [Q_rows, d, 6]
        #    J_epi[q] = cone_u_root @ D_net[q]                    -> [Q_rows, d, 6]
        p_qry_T = res.P_qry.transpose(-1, -2)                     # [Q_rows, d, 6]
        gp_sens_cond = res.gp_u_sens.permute(1, 0, 2)[qry_cfg_inv]  # [Q_rows, d, 6]
        d_net = p_qry_T - gp_sens_cond
        j_epi = torch.matmul(res.cone_u_root.unsqueeze(0), d_net)   # [Q_rows, d, 6]
        epi_cov_cond = torch.matmul(j_epi.transpose(-1, -2), j_epi)  # [Q_rows, 6, 6]

        # 3. 2-Component Single-Pass Cochran Variance Calibration:
        #    - Structural uncertainty (GP_post + Epistemic) scaled by gamma_gp
        #    - Condition uncertainty (Aleatoric + Basis Discrepancy) scaled by gamma_cond
        #    (Pure intrinsic aleatoric field `rep_cov_qry_cfg` itself remains 100% unscaled!)
        disc_mult = torch.exp(torch.clamp(self.log_qry_disc_mult, -2.5, 2.0)).repeat_interleave(3)
        disc_mat = torch.diag(disc_var_diag * disc_mult)[None, :, :]

        g_gp = res.gamma_gp
        g_cd = res.gamma_cond
        struct_cov = (gp_cov_cfg[qry_cfg_inv] + epi_cov_cond) * (g_gp[None, :, None] * g_gp[None, None, :])
        cond_cov = (rep_cov_qry_cfg[qry_cfg_inv] + disc_mat) * (g_cd[None, :, None] * g_cd[None, None, :])
        total_cov = struct_cov + cond_cov

        if e_unit_qry is not None and noload_row_sd is not None:
            b_sd_q = e_unit_qry * noload_row_sd[None, None, :]
            total_cov = total_cov + torch.matmul(b_sd_q, b_sd_q.transpose(-1, -2))

        total_cov = 0.5 * (total_cov + total_cov.transpose(-1, -2))
        vals, vecs = torch.linalg.eigh(total_cov)
        safe_vals = torch.clamp(vals, min=1e-9)
        spd_cov = torch.matmul(vecs * safe_vals.unsqueeze(-2), vecs.transpose(-1, -2))
        return spd_cov, j_epi * g_gp[None, None, :]

    def predict_tensors(
        self,
        robot: Robot,
        q_sup: np.ndarray,
        q_qry: np.ndarray,
        q_qry_unique: np.ndarray,
        qry_cfg_inv: np.ndarray,
        mode: str,
        *,
        B_sup: np.ndarray | None = None,
        B_qry: np.ndarray | None = None,
        y_obs: np.ndarray | None = None,
        y_pos_mm: np.ndarray | None = None,
        p00_m: np.ndarray | None = None,
        e_unit_sup: np.ndarray | None = None,
        e_unit_qry: np.ndarray | None = None,
        row_x_all: np.ndarray | None = None,
        load_scale_all: np.ndarray | None = None,
        bt_basis_all: np.ndarray | None = None,
        j_tcp_sup_u: np.ndarray | None = None,
        m_map_sup_u: np.ndarray | None = None,
        j_tcp_qry: np.ndarray | None = None,
        m_map_qry: np.ndarray | None = None,
        no_load_prior: bool | None = None,
        include_latent_load_noise: bool = True,
        g_only: bool = False,
    ) -> MOLGPOutputV8:
        if robot.limits is not None:
            span_np = np.ptp(np.asarray(robot.limits, dtype=np.float64), axis=1)
            if not np.all(span_np > 1e-6):
                span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)
        else:
            span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)

        u_q, inv_np, cnt_np = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = self._to_t(u_q / span_np[None, :])
        X_qry_u = self._to_t(q_qry_unique / span_np[None, :])
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.device)
        q_inv_t = torch.as_tensor(qry_cfg_inv, dtype=torch.long, device=self.device)
        cnt_t = self._to_t(cnt_np)

        use_ortho_kernel = (self.ablation != "ab_no_ortho_kernel")
        use_legacy_b_orth = (self.ablation == "ab_add_legacy_boundary_orth")

        # 1. Chainless Views ('no_physical', 'native') — Clean Inductive Hybrid Basis
        if mode in ("no_physical", "native"):
            kappa = torch.exp(torch.clamp(self.hyperprior.log_kappa, math.log(2.0), math.log(500.0)))
            eb_s = (
                torch.sigmoid(self.hyperprior.eb_gate)
                if self.ablation == "ab_add_legacy_eb_patch"
                else torch.zeros(2, dtype=torch.float64, device=self.device)
            )
            n = len(q_sup)
            bt_t = self._to_t(bt_basis_all, dtype=torch.float64)
            design_all, prior = self.latent_basis(
                self._to_t(row_x_all, dtype=torch.float32),
                self._to_t(load_scale_all, dtype=torch.float32),
                bt_t,
                n_sup=n,
                a2_sd=self.r_mean_sd_anchor,
                k1_len=self.r_length_anchor,
                kappa=kappa,
                eb_strength=eb_s,
                native=(mode == "native"),
                orthogonalize_boundary=use_legacy_b_orth,
            )
            prior = dict(prior)
            prior.setdefault("gn_damping", torch.tensor(0.75, dtype=torch.float64, device=self.device))
            solve_mode = "no_orientation" if (y_obs is None and y_pos_mm is not None) else mode
            res = self.solver.solve_unified(
                mode=solve_mode,
                B_sup=design_all[:n],
                B_qry=design_all[n:],
                X_sup_u=X_sup_u,
                X_qry_u=X_qry_u,
                inv_idx=inv_t,
                counts=cnt_t,
                prior=prior,
                rep_cov_sup_u=None,
                y_obs=None if y_obs is None else self._to_t(y_obs),
                y_pos_mm=None if y_pos_mm is None else self._to_t(y_pos_mm),
                p00_m=None if p00_m is None else self._to_t(p00_m),
                X_nu=None,
                P_nu=None,
            )
            zero_q = torch.zeros(6, dtype=torch.float64, device=self.device)
            rep_cov_q = self._eval_pure_aleatoric_rep_cov(
                zero_q, zero_q, None, None, len(q_qry_unique), chainless=True
            )
            disc_diag = prior["shared_var"] + prior["row_var"]
            pred_cov_cond, _ = self._assemble_condition_pred_cov(
                res, q_inv_t, rep_cov_q, disc_diag
            )
            return MOLGPOutputV8(
                base=res,
                rep_cov_qry_cfg=rep_cov_q,
                pred_cov_cond=pred_cov_cond,
                disc_var_diag=disc_diag,
                prior_mu_z=prior["mu_z"],
            )

        # 2. Known-Morphology Views ('full', 'no_orientation', 'no_load')
        nodes_np, edges_np = extract_robot_graph(robot)
        nodes_t = self._to_t(nodes_np, dtype=torch.float32)
        edges_t = self._to_t(edges_np, dtype=torch.float32)

        use_noload_hp = (mode == "no_load") if no_load_prior is None else bool(no_load_prior)
        raw_prior = self.hyperprior(
            nodes_t, edges_t, self.r_mean_sd_anchor, self.r_length_anchor, no_load=use_noload_hp
        )
        if not use_noload_hp:
            prior = self._apply_compliance_cv_floor(raw_prior)
            if self.multiload_row_floor_frac > 0.0 and self.ablation != "ab_no_adjoint_het":
                prior = {
                    **prior,
                    "row_var": torch.maximum(prior["row_var"], self.multiload_row_floor_frac * self.e_res_only_anchor),
                }
        else:
            prior = raw_prior
        if g_only:
            prior = dict(prior)
            mu_g = prior["mu_z"].clone()
            mu_g[GEOMETRY_DIM:] = 0.0
            chol_g = prior["chol_z"].clone()
            chol_g[GEOMETRY_DIM:, :] = 0.0
            chol_g[:, GEOMETRY_DIM:] = 0.0
            chol_g[GEOMETRY_DIM:, GEOMETRY_DIM:] = 1e-6 * torch.eye(
                len(mu_g) - GEOMETRY_DIM, dtype=torch.float64, device=mu_g.device
            )
            prior["mu_z"] = mu_g
            prior["chol_z"] = chol_g
            B_sup = B_sup.copy()
            B_qry = B_qry.copy()
            B_sup[:, :, GEOMETRY_DIM:] = 0.0
            B_qry[:, :, GEOMETRY_DIM:] = 0.0
        sigma_q, sens_var, ortho_lam = self._decode_morphology_diffusion_and_ortho(nodes_t, edges_t)

        if j_tcp_sup_u is None or m_map_sup_u is None:
            jm_s = compute_tcp_jacobian_and_map(robot, u_q)
            if jm_s is not None:
                j_tcp_sup_u, m_map_sup_u = jm_s
        if j_tcp_qry is None or m_map_qry is None:
            jm_q = compute_tcp_jacobian_and_map(robot, q_qry_unique)
            if jm_q is not None:
                j_tcp_qry, m_map_qry = jm_q

        use_coherent_het = (
            self.ablation != "ab_no_adjoint_het"
            and j_tcp_sup_u is not None
            and m_map_sup_u is not None
        )
        if use_coherent_het:
            rep_cov_sup_u = self._eval_pure_aleatoric_rep_cov(
                sigma_q, sens_var, self._to_t(j_tcp_sup_u), self._to_t(m_map_sup_u),
                len(u_q), chainless=False,
            )
        else:
            rep_cov_sup_u = None

        j_q_t = self._to_t(j_tcp_qry) if j_tcp_qry is not None else None
        m_q_t = self._to_t(m_map_qry) if m_map_qry is not None else None
        rep_cov_qry_cfg = self._eval_pure_aleatoric_rep_cov(
            sigma_q, sens_var, j_q_t, m_q_t, len(q_qry_unique), chainless=False
        )

        X_nu_t, P_nu_t = None, None
        if use_ortho_kernel:
            quad = self._get_robot_quadrature_basis(robot, span_np)
            if quad is not None:
                x_nu_np, f_nu_np = quad
                X_nu_t, P_nu_t, v_bar = build_operator_orthogonal_factors(
                    self._to_t(x_nu_np),
                    self._to_t(f_nu_np),
                    prior["chol_z"][:48, :48],
                    prior["r_length"],
                    ortho_lam,
                )
                prior = {**prior, "r_scale": prior["r_scale"] / torch.sqrt(v_bar)}

        use_lat_load = bool(include_latent_load_noise and use_noload_hp and not g_only)
        res = self.solver.solve_unified(
            mode=mode,
            B_sup=self._to_t(B_sup),
            B_qry=self._to_t(B_qry),
            X_sup_u=X_sup_u,
            X_qry_u=X_qry_u,
            inv_idx=inv_t,
            counts=cnt_t,
            prior=prior,
            rep_cov_sup_u=rep_cov_sup_u,
            y_obs=None if y_obs is None else self._to_t(y_obs),
            y_pos_mm=None if y_pos_mm is None else self._to_t(y_pos_mm),
            p00_m=None if p00_m is None else self._to_t(p00_m),
            e_unit_sup=None if (e_unit_sup is None or not use_lat_load) else self._to_t(e_unit_sup),
            X_nu=X_nu_t,
            P_nu=P_nu_t,
        )

        disc_diag = prior["shared_var"] + prior["row_var"]
        eu_q_t = self._to_t(e_unit_qry) if (use_lat_load and e_unit_qry is not None) else None
        pred_cov_cond, _ = self._assemble_condition_pred_cov(
            res, q_inv_t, rep_cov_qry_cfg, disc_diag,
            e_unit_qry=eu_q_t, noload_row_sd=prior.get("noload_row_sd") if use_lat_load else None,
        )
        return MOLGPOutputV8(
            base=res,
            rep_cov_qry_cfg=rep_cov_qry_cfg,
            pred_cov_cond=pred_cov_cond,
            disc_var_diag=disc_diag,
            prior_mu_z=prior["mu_z"],
        )

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": "MOLGPv8",
            "version": "8.0.0",
            "config": self.config,
            "graph_stats": self.graph_stats,
            "anchors": {k: v.tolist() for k, v in self._anchors.items()},
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> "MOLGPv8":
        p = torch.load(Path(path), map_location="cpu", weights_only=False)
        if p.get("model_type") != "MOLGPv8":
            raise ValueError(f"Expected MOLGPv8 checkpoint, got {p.get('model_type')!r}")
        a = p["anchors"]
        m = cls(
            graph_stats=p["graph_stats"],
            phys_mean=np.asarray(a["phys_mean"], dtype=np.float64),
            phys_chol=np.asarray(a["phys_chol"], dtype=np.float64),
            phys_shared=np.asarray(a["phys_shared"], dtype=np.float64),
            phys_row=np.asarray(a["phys_row"], dtype=np.float64),
            r_mean_sd=np.asarray(a["r_mean_sd"], dtype=np.float64),
            r_arrival_sd=np.asarray(a["r_arrival_sd"], dtype=np.float64),
            r_length=np.asarray(a["r_length"], dtype=np.float64),
            config=p["config"],
        )
        m.load_state_dict(p["state_dict"], strict=True)
        m.to(device)
        m.eval()
        return m


class MOLGPPredictorV8:
    """UnifiedRequestV6 -> PredictionV8 inference adapter across all 5 observation regimes."""

    def __init__(
        self,
        model: MOLGPv8,
        *,
        include_latent_load_noise: bool = True,
        g_only: bool = False,
    ):
        self.model = model
        self.model.eval()
        self.include_latent_load_noise = bool(include_latent_load_noise)
        self.g_only = bool(g_only)
        self.last_rep_cov: np.ndarray | None = None
        self.last_prior_mu_z: np.ndarray | None = None
        self.last_post_z_map: np.ndarray | None = None

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6) -> PredictionV8:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        q_sup = q_all[:n]
        q_qry = q_all[n:]
        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        has_rot = all(obs.orientation is not None for obs in req.observations)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None

        design_all, b_mode, e_unit_all = build_basis(req.robot, q_all, mass_all, com_all)
        if b_mode == "no_load" and self.model.ablation == "ab_no_latent_load_phys":
            b_mode = "none"

        if b_mode == "none":
            mode = "no_physical" if has_load else "native"
            tcp_all = np.stack([r.tcp for r in rows_all])
            rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
            rx_all, ls_all = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)
            bt_all = base_tip_basis(tcp_all)
            if has_rot:
                y_obs = np.empty((n, 6), dtype=np.float64)
                for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                    T_obs = np.eye(4, dtype=np.float64)
                    T_obs[:3, :3] = obs.orientation
                    T_obs[:3, 3] = obs.position
                    y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    qry_cfg_inv=req.indices, mode=mode, y_obs=y_obs,
                    row_x_all=rx_all, load_scale_all=ls_all, bt_basis_all=bt_all,
                )
            else:
                y_pos = np.stack([
                    1000.0 * (obs.position - row.tcp[:3, 3])
                    for obs, row in zip(req.observations, req.support, strict=True)
                ])
                p00 = np.stack([row.tcp[:3, 3] for row in req.support])
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    qry_cfg_inv=req.indices, mode=mode, y_pos_mm=y_pos, p00_m=p00,
                    row_x_all=rx_all, load_scale_all=ls_all, bt_basis_all=bt_all,
                )
        else:
            u_q = np.unique(q_sup, axis=0)
            jm_s = compute_tcp_jacobian_and_map(req.robot, u_q)
            j_s, m_s = jm_s if jm_s is not None else (None, None)
            jm_q = compute_tcp_jacobian_and_map(req.robot, req.query_q)
            j_q, m_q = jm_q if jm_q is not None else (None, None)

            if not has_rot:
                y_pos = np.stack([
                    1000.0 * (obs.position - row.tcp[:3, 3])
                    for obs, row in zip(req.observations, req.support, strict=True)
                ])
                p00 = np.stack([row.tcp[:3, 3] for row in req.support])
                eu_s = None if e_unit_all is None else e_unit_all[:n]
                eu_q = None if e_unit_all is None else e_unit_all[n:]
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    qry_cfg_inv=req.indices, mode="no_orientation",
                    B_sup=design_all[:n], B_qry=design_all[n:],
                    y_pos_mm=y_pos, p00_m=p00,
                    e_unit_sup=eu_s, e_unit_qry=eu_q,
                    j_tcp_sup_u=j_s, m_map_sup_u=m_s, j_tcp_qry=j_q, m_map_qry=m_q,
                    no_load_prior=(b_mode == "no_load"),
                    include_latent_load_noise=self.include_latent_load_noise,
                    g_only=self.g_only,
                )
            else:
                y_obs = np.empty((n, 6), dtype=np.float64)
                for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                    T_obs = np.eye(4, dtype=np.float64)
                    T_obs[:3, :3] = obs.orientation
                    T_obs[:3, 3] = obs.position
                    y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
                eu_s = None if e_unit_all is None else e_unit_all[:n]
                eu_q = None if e_unit_all is None else e_unit_all[n:]
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    qry_cfg_inv=req.indices, mode=b_mode,
                    B_sup=design_all[:n], B_qry=design_all[n:],
                    y_obs=y_obs, e_unit_sup=eu_s, e_unit_qry=eu_q,
                    j_tcp_sup_u=j_s, m_map_sup_u=m_s, j_tcp_qry=j_q, m_map_qry=m_q,
                    include_latent_load_noise=self.include_latent_load_noise,
                    g_only=self.g_only,
                )

        res = out.base
        r_scale = res.r_scale_eff.cpu().numpy()
        g_gp_np = res.gamma_gp.cpu().numpy()
        r_scale_cal = r_scale * g_gp_np
        r_len = res.r_length.cpu().numpy()
        g_hat = res.g_hat.cpu().numpy()
        e_hat = res.e_hat.cpu().numpy()
        r_mean = res.r_mean_norm.cpu().numpy() * r_scale[None, :]
        pred_cov_cond = out.pred_cov_cond.cpu().numpy()
        rep_cov = out.rep_cov_qry_cfg.cpu().numpy()

        self.last_rep_cov = rep_cov
        self.last_prior_mu_z = out.prior_mu_z.cpu().numpy()
        self.last_post_z_map = res.z_map.cpu().numpy()

        # Precompute exact Cochran-calibrated Universal-Kriging J_epi [Q_rows, d, 6] for multi-site block joint NLL
        p_qry_T = res.P_qry.transpose(-1, -2)
        gp_sens_cond = res.gp_u_sens.permute(1, 0, 2)[torch.as_tensor(req.indices, dtype=torch.long, device=res.P_qry.device)]
        j_epi_np = (torch.matmul(res.cone_u_root.unsqueeze(0), p_qry_T - gp_sens_cond) * res.gamma_gp[None, None, :]).cpu().numpy()
        red_np = res.reduction.cpu().numpy()
        psi_qry_np = None if res.psi_qry is None else res.psi_qry.cpu().numpy()
        full_axis = res.full_axis_mode

        if req.robot.limits is not None:
            span = np.ptp(np.asarray(req.robot.limits, dtype=np.float64), axis=1)
            if not np.all(span > 1e-6):
                span = np.full(6, 2.0 * np.pi, dtype=np.float64)
        else:
            span = np.full(6, 2.0 * np.pi, dtype=np.float64)
        x_qry_u = req.query_q / span[None, :]

        def block_cov_fn(blk: np.ndarray, rows_blk: np.ndarray | None = None) -> np.ndarray:
            blk = np.asarray(blk, dtype=int)
            b = len(blk)
            if rows_blk is None:
                rows_blk = np.array([int(np.flatnonzero(req.indices == c)[0]) for c in blk], dtype=int)
            else:
                rows_blk = np.asarray(rows_blk, dtype=int)

            xb = x_qry_u[blk]
            k0_bb = matern32_ard_np(xb, xb, r_len)
            cov = np.zeros((6 * b, 6 * b), dtype=np.float64)
            for a in range(6):
                if psi_qry_np is not None:
                    psi_ab = psi_qry_np[a, blk, :]
                    k_perp_ab = k0_bb - (psi_ab @ psi_ab.T)
                else:
                    k_perp_ab = k0_bb
                cov[a::6, a::6] = (r_scale_cal[a] ** 2) * k_perp_ab

            if full_axis:
                for a in range(6):
                    sub = red_np[a][:, blk]
                    cov[a::6, a::6] -= (r_scale_cal[a] ** 2) * (sub.T @ sub)
            else:
                rb = (red_np[:, blk, :] * r_scale_cal[None, None, :]).reshape(red_np.shape[0], 6 * b)
                cov -= rb.T @ rb

            # Exact cross-site Universal-Kriging parameter epistemic covariance J_epi^T @ J_epi!
            j_blk = j_epi_np[rows_blk].transpose(1, 0, 2).reshape(j_epi_np.shape[1], 6 * b)  # (d, 6*b)
            cov += j_blk.T @ j_blk

            for idx_i, (site, r_idx) in enumerate(zip(blk, rows_blk, strict=True)):
                sl = slice(6 * idx_i, 6 * idx_i + 6)
                cov[sl, sl] = pred_cov_cond[r_idx]

            cov = 0.5 * (cov + cov.T)
            vals, vecs = np.linalg.eigh(cov)
            return (vecs * np.maximum(vals, 1e-9)) @ vecs.T

        return PredictionV8(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            pred_cov=pred_cov_cond,
            rep_cov=rep_cov,
            block_covariance_fn=block_cov_fn,
        )
