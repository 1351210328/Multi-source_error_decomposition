"""Zero-Retraining Real-World Sim-to-Real Inference Adapter for AO-LGP (v7).

Adapts frozen simulation-trained AO-LGP checkpoints to real 3D position-only laser-tracker metrology
across all regimes (explicit payload 'no_orientation', zero-load 'pos_only_no_load', and chainless
'native_pos_only') while preserving:
  1. Operator-Orthogonal Projected Kernel K_perp^{(M)} on 64-node Halton quadrature measure nu_M,
  2. Coherent End-to-End 6x6 Adjoint-Heteroscedastic support + query measure Sigma_rep^{(M)}(q),
  3. Analytic Latent-Wrench Anisotropic Marginalization in 'pos_only_no_load',
  4. Mahalanobis Cone-Consistent Conditional Schur Update on (theta_G, theta_E).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.models.ger_aolgp_v7.aolgp_model import AOLGPv7  # noqa: E402
from src.models.ger_aolgp_v7.aolgp_solver import build_operator_orthogonal_factors  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import BASE_TIP_DIM, base_tip_basis, extract_chainless_features  # noqa: E402
from src.models.ger_phyj.robot_graph import extract_robot_graph  # noqa: E402
from src.models.ger_phyj_v6.phyj_v6 import compute_tcp_jacobian_and_map  # noqa: E402
from src.models.ger_phyj_v6.real_adapter_v6 import (  # noqa: E402
    RealPrediction3D,
    _z_to_stiffness,
    project_chart_to_pos_mm,
    project_cov_to_pos_mm2,
)


class RealAOLGPAdapterV7:
    """Zero-retraining 3D metrology adapter for frozen AOLGPv7."""

    def __init__(self, model: AOLGPv7, *, g_only: bool = False, no_gp: bool = False):
        self.model = model
        self.model.eval()
        self.g_only = bool(g_only)
        self.no_gp = bool(no_gp)

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6, denom_nm: float = 1.0) -> RealPrediction3D:
        rows_all = list(req.support) + list(req.query)
        n = len(req.support)
        q_all = np.stack([r.q for r in rows_all])
        q_sup = q_all[:n]
        p00_sup = np.stack([r.tcp[:3, 3] for r in req.support])
        p00_qry = np.stack([r.tcp[:3, 3] for r in req.query])
        y_pos_mm = np.stack([
            1000.0 * (obs.position - row.tcp[:3, 3])
            for obs, row in zip(req.observations, req.support, strict=True)
        ])

        has_load = all(r.mass is not None and r.com is not None for r in rows_all)
        mass_all = np.array([float(r.mass) for r in rows_all]) if has_load else None
        com_all = np.stack([r.com for r in rows_all]) if has_load else None
        design_all, b_mode, e_unit_all = build_basis(req.robot, q_all, mass_all, com_all)
        if b_mode == "no_load" and self.model.ablation == "AOLGP_ab6_no_latent_orth":
            design_all = None

        if req.robot.limits is not None:
            span_np = np.ptp(np.asarray(req.robot.limits, dtype=np.float64), axis=1)
            if not np.all(span_np > 1e-6):
                span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)
        else:
            span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)

        u_q, inv_np, cnt_np = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = self.model._to_t(u_q / span_np[None, :])
        X_qry_u = self.model._to_t(req.query_q / span_np[None, :])
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.model.device)
        cnt_t = self.model._to_t(cnt_np)

        use_ortho_kernel = (self.model.ablation != "AOLGP_ab1_no_ortho_kernel")
        use_latent_orth = (self.model.ablation != "AOLGP_ab6_no_latent_orth")

        if design_all is None:
            tcp_all = np.stack([r.tcp for r in rows_all])
            rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
            rx_all, ls_all = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)
            bt_all = base_tip_basis(tcp_all)
            bt_t = self.model._to_t(bt_all, dtype=torch.float64)
            kappa = torch.exp(torch.clamp(self.model.hyperprior.log_kappa, math.log(2.0), math.log(500.0)))
            eb_s = (
                torch.zeros(2, dtype=torch.float64, device=self.model.device)
                if self.model.ablation == "AOLGP_ab5_no_eb_scale"
                else torch.sigmoid(self.model.hyperprior.eb_gate)
            )
            des_t, prior = self.model.latent_basis(
                self.model._to_t(rx_all, dtype=torch.float32),
                self.model._to_t(ls_all, dtype=torch.float32),
                bt_t,
                n_sup=n,
                a2_sd=self.model.r_mean_sd_anchor,
                k1_len=self.model.r_length_anchor,
                kappa=kappa,
                eb_strength=eb_s,
                native=(not has_load),
                orthogonalize_boundary=use_latent_orth,
            )
            prior = dict(prior)
            prior.setdefault("gn_damping", torch.tensor(0.75, dtype=torch.float64, device=self.model.device))

            X_nu_t, P_nu_t = None, None
            if use_ortho_kernel and use_latent_orth and len(u_q) >= 24:
                first_occ = np.zeros(len(u_q), dtype=int)
                for idx_row in range(n - 1, -1, -1):
                    first_occ[inv_np[idx_row]] = idx_row
                first_t = torch.as_tensor(first_occ, dtype=torch.long, device=self.model.device)
                bt_sup_u = bt_t[first_t]
                chol_bt = prior["chol_z"][:BASE_TIP_DIM, :BASE_TIP_DIM]
                X_nu_t, P_nu_t, v_bar = build_operator_orthogonal_factors(
                    X_sup_u, bt_sup_u, chol_bt, prior["r_length"], prior["ortho_lambda"]
                )
                prior = {**prior, "r_scale": prior["r_scale"] / torch.sqrt(v_bar)}

            res = self.model.solver.solve_unified(
                mode="no_orientation",
                B_sup=des_t[:n],
                B_qry=des_t[n:],
                X_sup_u=X_sup_u,
                X_qry_u=X_qry_u,
                inv_idx=inv_t,
                counts=cnt_t,
                prior=prior,
                rep_cov_sup_u=None,
                y_pos_mm=self.model._to_t(y_pos_mm),
                p00_m=self.model._to_t(p00_sup),
                X_nu=X_nu_t,
                P_nu=P_nu_t,
            )
            zero_q = torch.zeros(6, dtype=torch.float64, device=self.model.device)
            rep_cov = self.model._eval_adjoint_rep_cov(
                zero_q, zero_q, None, None, len(req.query_q), prior["row_var"], chainless=True
            )
            pred_cov = self.model._assemble_marginal_pred_cov(res, rep_cov)
            z_np, stiff = None, None
        else:
            if self.g_only:
                design_all = design_all.copy()
                design_all[:, :, GEOMETRY_DIM:] = 0.0
            nodes_np, edges_np = extract_robot_graph(req.robot)
            nodes_t = self.model._to_t(nodes_np, dtype=torch.float32)
            edges_t = self.model._to_t(edges_np, dtype=torch.float32)
            no_load_flag = (b_mode == "no_load")
            prior = self.model.hyperprior(
                nodes_t, edges_t, self.model.r_mean_sd_anchor, self.model.r_length_anchor, no_load=no_load_flag
            )
            if self.g_only:
                prior = dict(prior)
                mu_new = prior["mu_z"].clone()
                mu_new[GEOMETRY_DIM:] = 0.0
                chol_new = prior["chol_z"].clone()
                chol_new[GEOMETRY_DIM:, :] = 0.0
                chol_new[:, GEOMETRY_DIM:] = 0.0
                chol_new[GEOMETRY_DIM:, GEOMETRY_DIM:] = 1e-6 * torch.eye(
                    len(mu_new) - GEOMETRY_DIM, dtype=torch.float64, device=mu_new.device
                )
                prior["mu_z"] = mu_new
                prior["chol_z"] = chol_new

            sigma_q, sens_var, ortho_lam = self.model._decode_morphology_diffusion_and_ortho(nodes_t, edges_t)
            jm_s = compute_tcp_jacobian_and_map(req.robot, u_q)
            jm_q = compute_tcp_jacobian_and_map(req.robot, req.query_q)

            if self.model.ablation != "AOLGP_ab2_no_adjoint_het" and jm_s is not None:
                rep_cov_sup_u = self.model._eval_adjoint_rep_cov(
                    sigma_q, sens_var, self.model._to_t(jm_s[0]), self.model._to_t(jm_s[1]),
                    len(u_q), prior["row_var"], chainless=False,
                )
            else:
                rep_cov_sup_u = None

            # In pos_only_no_load, include latent-wrench anisotropic covariance on unique support configs!
            if no_load_flag and not self.g_only and e_unit_all is not None and prior.get("noload_row_sd") is not None:
                first_occ = np.zeros(len(u_q), dtype=int)
                for idx_row in range(n - 1, -1, -1):
                    first_occ[inv_np[idx_row]] = idx_row
                eu_u = self.model._to_t(e_unit_all[first_occ])  # [U, 6, 6]
                b_sd = eu_u * prior["noload_row_sd"][None, None, :]
                lat_load_cov = torch.matmul(b_sd, b_sd.transpose(-1, -2))
                if rep_cov_sup_u is None:
                    rep_cov_sup_u = lat_load_cov
                else:
                    rep_cov_sup_u = rep_cov_sup_u + lat_load_cov

            j_qt = self.model._to_t(jm_q[0]) if jm_q is not None else None
            m_qt = self.model._to_t(jm_q[1]) if jm_q is not None else None
            rep_cov = self.model._eval_adjoint_rep_cov(
                sigma_q, sens_var, j_qt, m_qt, len(req.query_q), prior["row_var"], chainless=False
            )

            X_nu_t, P_nu_t = None, None
            if use_ortho_kernel:
                quad = self.model._get_robot_quadrature_basis(req.robot, span_np)
                if quad is not None:
                    x_nu_np, f_nu_np = quad
                    if self.g_only:
                        f_nu_np = f_nu_np[:, :, :GEOMETRY_DIM]
                        chol_p = prior["chol_z"][:GEOMETRY_DIM, :GEOMETRY_DIM]
                    else:
                        chol_p = prior["chol_z"][:48, :48]
                    X_nu_t, P_nu_t, v_bar = build_operator_orthogonal_factors(
                        self.model._to_t(x_nu_np),
                        self.model._to_t(f_nu_np),
                        chol_p,
                        prior["r_length"],
                        ortho_lam,
                    )
                    prior = {**prior, "r_scale": prior["r_scale"] / torch.sqrt(v_bar)}

            res = self.model.solver.solve_unified(
                mode="no_orientation",
                B_sup=self.model._to_t(design_all[:n]),
                B_qry=self.model._to_t(design_all[n:]),
                X_sup_u=X_sup_u,
                X_qry_u=X_qry_u,
                inv_idx=inv_t,
                counts=cnt_t,
                prior=prior,
                rep_cov_sup_u=rep_cov_sup_u,
                y_pos_mm=self.model._to_t(y_pos_mm),
                p00_m=self.model._to_t(p00_sup),
                X_nu=X_nu_t,
                P_nu=P_nu_t,
            )
            pred_cov = self.model._assemble_marginal_pred_cov(res, rep_cov)
            z_np = res.z_map.cpu().numpy()
            stiff = _z_to_stiffness(z_np, denom_nm)

        r_scale = res.r_scale_eff.cpu().numpy()
        g_hat = res.g_hat.cpu().numpy()
        e_hat = np.zeros_like(g_hat) if self.g_only else res.e_hat.cpu().numpy()
        r_mean = (
            np.zeros((len(req.query_q), 6), dtype=np.float64)
            if self.no_gp
            else (res.r_mean_norm.cpu().numpy() * r_scale[None, :])
        )

        g_pos = project_chart_to_pos_mm(g_hat, p00_qry)
        e_pos = project_chart_to_pos_mm(e_hat, p00_qry)
        r_pos = project_chart_to_pos_mm(r_mean[req.indices], p00_qry)
        pos_cov = project_cov_to_pos_mm2(pred_cov.cpu().numpy()[req.indices], p00_qry)
        rep_pos_cov = project_cov_to_pos_mm2(rep_cov.cpu().numpy()[req.indices], p00_qry)

        return RealPrediction3D(
            y_pos_mm=g_pos + e_pos + r_pos,
            g_pos_mm=g_pos,
            e_pos_mm=e_pos,
            r_pos_mm=r_pos,
            pos_cov_mm2=pos_cov,
            rep_cov_mm2=rep_pos_cov,
            z_map=z_np,
            stiffness_nm_rad=stiff,
        )
