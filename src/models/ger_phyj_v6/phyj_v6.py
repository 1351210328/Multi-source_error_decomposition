"""Model H_v6 (PhyJ-DGP v6): Physics-Informed Kinematic-Graph Hyper-Prior, Unified 5-View Basis,
Differentiable Unrolled GN-GP Solver, Online EB & Kinematic Heteroscedastic Arrival-Noise Head.

Designed cleanly for the unified GER-v6 contract (Option R-B, merged Task A/B, 8 loads [0-80%],
48-DoF rigid G, 4-tier VJM + lost-motion E, and installation-unique heteroscedastic R fields).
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

from docs.geu_v5.geu_v5.physics import chain_frames, chart_log, skew  # noqa: E402
from src.ger_v6.data_v6 import UnifiedRequestV6  # noqa: E402
from src.ger_v6.metrics_v6 import UnifiedPredictionV6  # noqa: E402
from src.models.ger_neural.graph import chain as unpack_chain  # noqa: E402
from src.models.ger_phyj.basis import GEOMETRY_DIM, build_basis  # noqa: E402
from src.models.ger_phyj.neural_basis import (  # noqa: E402
    NeuralLinearBasis,
    base_tip_basis,
    extract_chainless_features,
)
from src.models.ger_phyj.robot_graph import KGHyperPrior, extract_robot_graph  # noqa: E402
from src.models.ger_phyj.solver import JointGPSolver, SolveResult, matern32_ard  # noqa: E402
from src.models.ger_v0.public import Robot  # noqa: E402

VALID_ABLATIONS_V6 = (
    None,
    "H_v6_ab1_no_hyperprior",
    "H_v6_ab2_single_gn",
    "H_v6_ab3_no_eb",
    "H_v6_ab4_no_joint_marg",
    "H_v6_ab5_no_het_rep",
    "H_v6_ab6_no_noload_phys",
)


def compute_tcp_jacobian_and_map(robot: Robot, q: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute analytical J_tcp [N, 6, 6] (mm/rad, rad/rad) and M_{chart<-tcp} [N, 6, 6] from public chain."""
    spec = unpack_chain(robot)
    if spec is None:
        return None
    q_arr = np.asarray(q, dtype=np.float64)
    bodies, directions, origins = chain_frames(
        q_arr, spec["joint_pre_m"], spec["joint_axis_local"], spec["joint_post_m"]
    )
    t00 = bodies[..., -1, :, :] @ spec["link6_to_flange_m"]
    p_tcp = t00[..., :3, 3]
    lever = p_tcp[:, None, :] - origins
    jv_mm = 1000.0 * np.cross(directions, lever)

    j_tcp = np.empty((len(q_arr), 6, 6), dtype=np.float64)
    j_tcp[:, :3, :] = np.swapaxes(jv_mm, 1, 2)
    j_tcp[:, 3:, :] = np.swapaxes(directions, 1, 2)

    m_map = np.broadcast_to(np.eye(6, dtype=np.float64), (len(q_arr), 6, 6)).copy()
    m_map[:, :3, 3:] = 1000.0 * skew(p_tcp)
    return j_tcp, m_map


@dataclass
class SolveResultV6:
    base: SolveResult
    rep_cov_qry: torch.Tensor   # [M, 6, 6] predicted heteroscedastic local arrival covariance Sigma_rep(q)
    pred_cov_qry: torch.Tensor  # [M, 6, 6] total predictive covariance (GP_post + epistemic + rep_cov)


class PhyJDGPv6(nn.Module):
    """Model H_v6: Unified 5-View Physics-Informed Differentiable Joint GP + Kinematic Heteroscedastic Head."""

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
        if self.ablation not in VALID_ABLATIONS_V6:
            raise ValueError(f"Unknown PhyJDGPv6 ablation: {self.ablation}")

        # Map v6 ablation names to KGHyperPrior internal flags where shared
        hp_ablation = None
        if self.ablation == "H_v6_ab1_no_hyperprior":
            hp_ablation = "H_ab1_no_hyperprior"
        elif self.ablation == "H_v6_ab3_no_eb":
            hp_ablation = "H_ab3_no_eb"

        hidden = int(self.config.get("hidden", 96))
        dropout = float(self.config.get("dropout", 0.05))

        self.hyperprior = KGHyperPrior(
            stats=graph_stats,
            phys_mean=phys_mean,
            phys_chol=phys_chol,
            phys_shared=phys_shared,
            phys_row=phys_row,
            hidden=hidden,
            steps=int(self.config.get("steps", 3)),
            g_rank=int(self.config.get("g_rank", 8)),
            e_rank=int(self.config.get("e_rank", 2)),
            dropout=dropout,
            ablation=hp_ablation,
        )
        self.neural_basis = NeuralLinearBasis(
            width=int(self.config.get("neural_width", 256)),
            dropout=float(self.config.get("neural_dropout", 0.05)),
        )

        # Module 5 (NEW): Kinematic-Jacobian Heteroscedastic Arrival-Noise Head
        # Predicts robot-conditioned joint repeatability log-std (6) + TCP sensor floor log-std (2)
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
        nn.init.zeros_(self.het_joint_head[-1].weight)
        nn.init.zeros_(self.het_joint_head[-1].bias)
        nn.init.zeros_(self.het_sensor_head[-1].weight)
        nn.init.zeros_(self.het_sensor_head[-1].bias)

        # Base log-scales for joint repeatability (rad) and TCP sensor (mm, rad)
        self.log_sigma_q_base = nn.Parameter(torch.full((6,), math.log(1.8e-5), dtype=torch.float64))
        self.log_sigma_sens_base = nn.Parameter(
            torch.tensor([math.log(0.022), math.log(3.5e-5)], dtype=torch.float64)
        )
        # Fallback homoscedastic arrival variance multiplier (used when ab5 disables het head or chainless)
        self.log_homo_rep_mult = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        gn_steps = 1 if self.ablation == "H_v6_ab2_single_gn" else int(self.config.get("gn_steps", 3))
        eb_refine = (self.ablation != "H_v6_ab3_no_eb")
        joint_marg = (self.ablation != "H_v6_ab4_no_joint_marg")

        self.solver = JointGPSolver(
            eta=1.0,  # Unified task (no legacy Task B sweep attenuation)
            gn_steps=gn_steps,
            eb_refine=eb_refine,
            positive_e=True,
            joint_marginalize=joint_marg,
        )

        self.register_buffer("r_mean_sd_anchor", torch.tensor(r_mean_sd, dtype=torch.float64))
        self.register_buffer("r_arrival_sd_anchor", torch.tensor(r_arrival_sd, dtype=torch.float64))
        self.register_buffer("r_length_anchor", torch.tensor(r_length, dtype=torch.float64))

        self._anchors = {
            "phys_mean": np.asarray(phys_mean, dtype=np.float64),
            "phys_chol": np.asarray(phys_chol, dtype=np.float64),
            "phys_shared": np.asarray(phys_shared, dtype=np.float64),
            "phys_row": np.asarray(phys_row, dtype=np.float64),
            "r_mean_sd": np.asarray(r_mean_sd, dtype=np.float64),
            "r_arrival_sd": np.asarray(r_arrival_sd, dtype=np.float64),
            "r_length": np.asarray(r_length, dtype=np.float64),
        }

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _to_t(self, arr, dtype=torch.float64) -> torch.Tensor:
        if isinstance(arr, np.ndarray) and not arr.flags.writeable:
            arr = arr.copy()
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    def _compute_het_rep_cov(
        self,
        nodes_t: torch.Tensor | None,
        edges_t: torch.Tensor | None,
        j_tcp_qry: torch.Tensor | None,
        m_map_qry: torch.Tensor | None,
        num_qry: int,
        row_var_fallback: torch.Tensor,
    ) -> torch.Tensor:
        """Compute configuration-conditioned heteroscedastic arrival covariance [M, 6, 6]."""
        use_het = (
            self.ablation != "H_v6_ab5_no_het_rep"
            and j_tcp_qry is not None
            and m_map_qry is not None
        )
        if not use_het:
            mult = torch.exp(torch.clamp(self.log_homo_rep_mult, -2.5, 2.5)).repeat_interleave(3)
            if j_tcp_qry is None:
                # Chainless views (no_physical / native): include full learned chainless row discrepancy floor
                var_diag = (self.r_arrival_sd_anchor * mult) ** 2 + row_var_fallback
            else:
                # Homoscedastic ablation (H_v6_ab5_no_het_rep) with visible kinematics
                var_diag = (self.r_arrival_sd_anchor * mult) ** 2 + 1e-10
            return torch.diag(var_diag).unsqueeze(0).expand(num_qry, -1, -1)

        if self.ablation == "H_v6_ab1_no_hyperprior" or nodes_t is None or edges_t is None:
            dq_mod = torch.zeros(6, dtype=torch.float64, device=self.device)
            ds_mod = torch.zeros(2, dtype=torch.float64, device=self.device)
        else:
            h = self.hyperprior.encode_graph(nodes_t, edges_t)  # [8, H]
            g_pool = torch.cat((h[0], h[1:7].mean(0), h[1:7].amax(0), h[7]), dim=-1)
            dq_mod = self.het_joint_head(h[1:7]).squeeze(-1).to(torch.float64)
            ds_mod = self.het_sensor_head(g_pool).to(torch.float64)

        sigma_q = torch.exp(torch.clamp(self.log_sigma_q_base + dq_mod, math.log(1e-6), math.log(5e-3)))  # [6]
        sigma_s = torch.exp(torch.clamp(self.log_sigma_sens_base + ds_mod, math.log(1e-6), math.log(2.0)))  # [2]
        sens_var = torch.stack((
            sigma_s[0] ** 2, sigma_s[0] ** 2, sigma_s[0] ** 2,
            sigma_s[1] ** 2, sigma_s[1] ** 2, sigma_s[1] ** 2,
        ))
        # Sigma_tcp(q) = J_tcp @ diag(sigma_q^2) @ J_tcp^T + diag(sens_var)
        j_sc = j_tcp_qry * sigma_q[None, None, :]  # [M, 6, 6]
        cov_tcp = torch.matmul(j_sc, j_sc.transpose(-1, -2)) + torch.diag(sens_var)[None, :, :]
        cov_chart = torch.matmul(torch.matmul(m_map_qry, cov_tcp), m_map_qry.transpose(-1, -2))
        cov_chart = 0.5 * (cov_chart + cov_chart.transpose(-1, -2))
        return cov_chart + 1e-10 * torch.eye(6, dtype=torch.float64, device=self.device)[None, :, :]

    def _assemble_marginal_pred_cov(
        self,
        res: SolveResult,
        rep_cov_qry: torch.Tensor,  # [M, 6, 6]
    ) -> torch.Tensor:
        """Assemble full [M, 6, 6] marginal predictive covariance = GP_post + epistemic + rep_cov."""
        M = res.r_mean_norm.shape[0]
        device = res.r_mean_norm.device
        s = res.r_scale_eff  # [6]

        if res.full_axis_mode:
            # reduction is [6, U, M] -> diagonal reduction per axis
            red_diag = (res.reduction ** 2).sum(dim=1).T  # [M, 6]
            gp_diag = torch.clamp(1.0 - red_diag, min=1e-6) * (s * s)[None, :]
            gp_cov = torch.diag_embed(gp_diag)  # [M, 6, 6]
        else:
            # reduction is [R_eff, M, 6] -> full 6x6 reduction per site
            red_m = res.reduction.permute(1, 0, 2)  # [M, R_eff, 6]
            red_cov = torch.matmul(red_m.transpose(-1, -2), red_m)  # [M, 6, 6]
            eye6 = torch.eye(6, dtype=torch.float64, device=device)[None]
            norm_cov = eye6 - red_cov
            gp_cov = norm_cov * (s[None, :, None] * s[None, None, :])

        # Epistemic covariance from joint parameter uncertainty: [d, M, 6] -> [M, 6, 6]
        epi_m = (res.epistemic * s[None, None, :]).permute(1, 0, 2)  # [M, d, 6]
        epi_cov = torch.matmul(epi_m.transpose(-1, -2), epi_m)

        total_cov = gp_cov + epi_cov + rep_cov_qry
        total_cov = 0.5 * (total_cov + total_cov.transpose(-1, -2))
        # Ensure strict SPD numerically
        eye6 = torch.eye(6, dtype=torch.float64, device=device)[None]
        return total_cov + 1e-8 * eye6

    def predict_tensors(
        self,
        robot: Robot,
        q_sup: np.ndarray,
        q_qry: np.ndarray,
        q_qry_unique: np.ndarray,
        mode: str,
        *,
        B_sup: np.ndarray | None = None,
        B_qry: np.ndarray | None = None,
        y_obs: np.ndarray | None = None,
        y_pos_mm: np.ndarray | None = None,
        p00_m: np.ndarray | None = None,
        e_unit_sup: np.ndarray | None = None,
        row_x_all: np.ndarray | None = None,
        load_scale_all: np.ndarray | None = None,
        bt_basis_all: np.ndarray | None = None,
        j_tcp_qry: np.ndarray | None = None,
        m_map_qry: np.ndarray | None = None,
    ) -> SolveResultV6:
        if robot.limits is not None:
            span_np = np.ptp(np.asarray(robot.limits, dtype=np.float64), axis=1)
        else:
            span_np = np.full(6, 2.0 * np.pi, dtype=np.float64)

        u_q, inv_np, cnt_np = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = self._to_t(u_q / span_np[None, :])
        X_qry_u = self._to_t(q_qry_unique / span_np[None, :])
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.device)
        cnt_t = self._to_t(cnt_np)

        if mode in ("no_physical", "native"):
            kappa = torch.exp(torch.clamp(self.hyperprior.log_kappa, math.log(2.0), math.log(500.0)))
            eb_s = (
                torch.zeros(2, dtype=torch.float64, device=self.device)
                if self.ablation == "H_v6_ab3_no_eb"
                else torch.sigmoid(self.hyperprior.eb_gate)
            )
            design_all, prior = self.neural_basis(
                self._to_t(row_x_all, dtype=torch.float32),
                self._to_t(load_scale_all, dtype=torch.float32),
                self._to_t(bt_basis_all, dtype=torch.float64),
                self.r_mean_sd_anchor,
                self.r_length_anchor,
                kappa,
                eb_s,
                native=(mode == "native"),
            )
            n = len(q_sup)
            res = self.solver.solve_full(
                self._to_t(y_obs), design_all[:n], design_all[n:], X_sup_u, X_qry_u, inv_t, cnt_t, prior
            )
            rep_cov = self._compute_het_rep_cov(None, None, None, None, len(q_qry_unique), prior["row_var"])
            pred_cov = self._assemble_marginal_pred_cov(res, rep_cov)
            return SolveResultV6(base=res, rep_cov_qry=rep_cov, pred_cov_qry=pred_cov)

        nodes_np, edges_np = extract_robot_graph(robot)
        nodes_t = self._to_t(nodes_np, dtype=torch.float32)
        edges_t = self._to_t(edges_np, dtype=torch.float32)

        prior = self.hyperprior(
            nodes_t, edges_t, self.r_mean_sd_anchor, self.r_length_anchor, no_load=(mode == "no_load")
        )
        B_sup_t = self._to_t(B_sup)
        B_qry_t = self._to_t(B_qry)

        if mode == "full":
            res = self.solver.solve_full(
                self._to_t(y_obs), B_sup_t, B_qry_t, X_sup_u, X_qry_u, inv_t, cnt_t, prior
            )
        elif mode == "no_orientation":
            res = self.solver.solve_position_only(
                self._to_t(y_pos_mm), self._to_t(p00_m), B_sup_t, B_qry_t, X_sup_u, X_qry_u, inv_t, prior
            )
        elif mode == "no_load":
            res = self.solver.solve_no_load(
                self._to_t(y_obs), B_sup_t, B_qry_t, self._to_t(e_unit_sup),
                X_sup_u, X_qry_u, inv_t, prior,
            )
        else:
            raise ValueError(f"Unsupported PhyJDGPv6 mode: {mode}")

        j_t = self._to_t(j_tcp_qry) if j_tcp_qry is not None else None
        m_t = self._to_t(m_map_qry) if m_map_qry is not None else None
        rep_cov = self._compute_het_rep_cov(nodes_t, edges_t, j_t, m_t, len(q_qry_unique), prior["row_var"])
        pred_cov = self._assemble_marginal_pred_cov(res, rep_cov)
        return SolveResultV6(base=res, rep_cov_qry=rep_cov, pred_cov_qry=pred_cov)

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_type": "PhyJDGPv6",
            "version": "6.0.0",
            "config": self.config,
            "graph_stats": self.graph_stats,
            "anchors": {k: v.tolist() for k, v in self._anchors.items()},
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }, path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str | torch.device = "cpu") -> "PhyJDGPv6":
        p = torch.load(Path(path), map_location="cpu", weights_only=False)
        if p.get("model_type") != "PhyJDGPv6":
            raise ValueError("Not a PhyJDGPv6 checkpoint")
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


class PhyJPredictorV6:
    """Official UnifiedRequestV6 -> UnifiedPredictionV6 inference adapter across all 5 views."""

    def __init__(self, model: PhyJDGPv6):
        self.model = model
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, req: UnifiedRequestV6) -> UnifiedPredictionV6:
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
        if b_mode == "no_load" and self.model.ablation == "H_v6_ab6_no_noload_phys":
            b_mode = "none"

        if b_mode == "none":
            mode = "no_physical" if has_load else "native"
            tcp_all = np.stack([r.tcp for r in rows_all])
            rating = float(req.robot.features[228]) if bool(req.robot.features[229]) else None
            rx_all, ls_all = extract_chainless_features(q_all, tcp_all, mass_all, com_all, rating)
            bt_all = base_tip_basis(tcp_all)
            y_obs = np.empty((n, 6), dtype=np.float64)
            for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                T_obs = np.eye(4, dtype=np.float64)
                T_obs[:3, :3] = obs.orientation if obs.orientation is not None else row.tcp[:3, :3]
                T_obs[:3, 3] = obs.position
                y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
            out = self.model.predict_tensors(
                robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                mode=mode, y_obs=y_obs, row_x_all=rx_all, load_scale_all=ls_all, bt_basis_all=bt_all,
            )
        else:
            jm = compute_tcp_jacobian_and_map(req.robot, req.query_q)
            j_tcp_q, m_map_q = jm if jm is not None else (None, None)
            if b_mode == "full" and not has_rot:
                y_pos = np.stack([
                    1000.0 * (obs.position - row.tcp[:3, 3])
                    for obs, row in zip(req.observations, req.support, strict=True)
                ])
                p00 = np.stack([row.tcp[:3, 3] for row in req.support])
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    mode="no_orientation", B_sup=design_all[:n], B_qry=design_all[n:],
                    y_pos_mm=y_pos, p00_m=p00, j_tcp_qry=j_tcp_q, m_map_qry=m_map_q,
                )
            else:
                y_obs = np.empty((n, 6), dtype=np.float64)
                for i, (obs, row) in enumerate(zip(req.observations, req.support, strict=True)):
                    T_obs = np.eye(4, dtype=np.float64)
                    T_obs[:3, :3] = obs.orientation
                    T_obs[:3, 3] = obs.position
                    y_obs[i] = chart_log(T_obs @ np.linalg.inv(row.tcp))
                out = self.model.predict_tensors(
                    robot=req.robot, q_sup=q_sup, q_qry=q_qry, q_qry_unique=req.query_q,
                    mode=b_mode, B_sup=design_all[:n], B_qry=design_all[n:],
                    y_obs=y_obs,
                    e_unit_sup=None if e_unit_all is None else e_unit_all[:n],
                    j_tcp_qry=j_tcp_q, m_map_qry=m_map_q,
                )

        res = out.base
        r_scale = res.r_scale_eff.cpu().numpy()
        r_len = res.r_length.cpu().numpy()
        g_hat = res.g_hat.cpu().numpy()
        e_hat = res.e_hat.cpu().numpy()
        r_mean = res.r_mean_norm.cpu().numpy() * r_scale[None, :]
        pred_cov = out.pred_cov_qry.cpu().numpy()
        rep_cov = out.rep_cov_qry.cpu().numpy()
        self.last_rep_cov = rep_cov
        red_np = res.reduction.cpu().numpy()
        epi_np = res.epistemic.cpu().numpy() * r_scale[None, None, :]
        full_axis = res.full_axis_mode

        span = np.ptp(np.asarray(req.robot.limits, dtype=np.float64), axis=1) if req.robot.limits is not None else np.full(6, 2.0 * np.pi)
        x_qry_u = req.query_q / span[None, :]

        def block_cov_fn(blk: np.ndarray) -> np.ndarray:
            blk = np.asarray(blk, dtype=int)
            b = len(blk)
            xb = x_qry_u[blk]
            from src.models.ger_phyj_v6.priors_v6 import matern32_ard_np
            k_bb = matern32_ard_np(xb, xb, r_len)
            cov = np.kron(k_bb, np.diag(r_scale ** 2))
            if full_axis:
                for a in range(6):
                    sub = red_np[a][:, blk]  # (U, b)
                    cov[a::6, a::6] -= (r_scale[a] ** 2) * (sub.T @ sub)
            else:
                rb = (red_np[:, blk, :] * r_scale[None, None, :]).reshape(red_np.shape[0], 6 * b)
                cov -= rb.T @ rb
            eb = epi_np[:, blk, :].reshape(epi_np.shape[0], 6 * b)
            cov += eb.T @ eb
            # Add diagonal heteroscedastic arrival noise blocks
            for idx_i, site in enumerate(blk):
                sl = slice(6 * idx_i, 6 * idx_i + 6)
                cov[sl, sl] += rep_cov[site]
            cov = 0.5 * (cov + cov.T)
            vals, vecs = np.linalg.eigh(cov)
            return (vecs * np.maximum(vals, 1e-10)) @ vecs.T

        return UnifiedPredictionV6(
            g_hat=g_hat,
            e_hat=e_hat,
            y_hat=g_hat + e_hat + r_mean[req.indices],
            config_indices=req.indices.copy(),
            r_mean=r_mean,
            r_marginal_cov=pred_cov,
            block_covariance_fn=block_cov_fn,
        )
