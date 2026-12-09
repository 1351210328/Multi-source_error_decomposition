"""Full PhyJ-DGP (Model H) module and official Request-compliant predictor."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

from docs.geu_v5.geu_v5.physics import chart_log, pose
from src.models.ger_joint.posterior import ResponseField
from src.models.ger_probability.geometry import canonical_law
from src.models.ger_v0.model import Model as V0Model, Prediction
from src.models.ger_v0.public import Request

from .basis import build_basis
from .robot_graph import KGHyperPrior, extract_robot_graph
from .solver import JointGPSolver, SolveResult


class PhyJDGP(nn.Module):
    """Model H: Physics-Informed Neural Hyper-Prior & Differentiable Joint GP Solver."""

    def __init__(
        self,
        base: V0Model,
        graph_stats: dict,
        phys_mean: np.ndarray,
        phys_chol: np.ndarray,
        phys_shared: np.ndarray,
        phys_row: np.ndarray,
        config: dict | None = None,
    ):
        super().__init__()
        self.base = base
        self.graph_stats = graph_stats
        self.config = dict(config or {})
        self.hyperprior = KGHyperPrior(
            stats=graph_stats,
            phys_mean=phys_mean,
            phys_chol=phys_chol,
            phys_shared=phys_shared,
            phys_row=phys_row,
            hidden=int(self.config.get("hidden", 128)),
            steps=int(self.config.get("steps", 3)),
            g_rank=int(self.config.get("g_rank", 8)),
            e_rank=int(self.config.get("e_rank", 2)),
        )
        self.solver = JointGPSolver(
            eta=float(self.config.get("eta", 0.3)),
            gn_steps=int(self.config.get("gn_steps", 3)),
            eb_refine=bool(self.config.get("eb_refine", True)),
        )
        # Keep initial anchor arrays for clean checkpoint serialization
        self._anchors = {
            "phys_mean": np.asarray(phys_mean, dtype=np.float64),
            "phys_chol": np.asarray(phys_chol, dtype=np.float64),
            "phys_shared": np.asarray(phys_shared, dtype=np.float64),
            "phys_row": np.asarray(phys_row, dtype=np.float64),
        }

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _to_t(self, arr, dtype=torch.float64) -> torch.Tensor:
        if isinstance(arr, np.ndarray) and not arr.flags.writeable:
            arr = arr.copy()
        return torch.as_tensor(arr, dtype=dtype, device=self.device)

    def predict_tensors(
        self,
        robot,
        q_sup: np.ndarray,
        q_qry: np.ndarray,
        q_qry_unique: np.ndarray,
        B_sup: np.ndarray,
        B_qry: np.ndarray,
        mode: str,
        *,
        y_obs: np.ndarray | None = None,
        y_pos_mm: np.ndarray | None = None,
        p00_m: np.ndarray | None = None,
        e_unit_sup: np.ndarray | None = None,
        graph_tensors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> SolveResult:
        """Core differentiable forward pass on prepared numpy/tensor episode arrays."""
        if graph_tensors is None:
            nodes_np, edges_np = extract_robot_graph(robot)
            nodes_t = self._to_t(nodes_np)
            edges_t = self._to_t(edges_np)
        else:
            nodes_t, edges_t = graph_tensors

        # Obtain exact GP v4 A2 + K1 anchors strictly from public robot & support q
        kern_a2, span_np = canonical_law(self.base, robot, q_sup)
        a2_sd = self._to_t(kern_a2.scale)
        k1_len = self._to_t(np.broadcast_to(np.asarray(kern_a2.length, dtype=np.float64), (6,)))

        prior = self.hyperprior(nodes_t, edges_t, a2_sd, k1_len, no_load=(mode == "no_load"))

        # Unique support configurations
        u_q, inv_np, cnt_np = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = self._to_t(u_q / span_np)
        X_qry_u = self._to_t(q_qry_unique / span_np)
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.device)
        cnt_t = self._to_t(cnt_np)

        B_sup_t = self._to_t(B_sup)
        B_qry_t = self._to_t(B_qry)

        if mode == "full":
            return self.solver.solve_full(
                self._to_t(y_obs), B_sup_t, B_qry_t, X_sup_u, X_qry_u, inv_t, cnt_t, prior
            )
        if mode == "no_orientation":
            return self.solver.solve_position_only(
                self._to_t(y_pos_mm), self._to_t(p00_m), B_sup_t, B_qry_t, X_sup_u, X_qry_u, inv_t, prior
            )
        if mode == "no_load":
            return self.solver.solve_no_load(
                self._to_t(y_obs), B_sup_t, B_qry_t, self._to_t(e_unit_sup),
                X_sup_u, X_qry_u, inv_t, prior,
            )
        raise ValueError(f"Unsupported PhyJDGP mode: {mode}")

    def save_checkpoint(self, path: Path, extra: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_type": "PhyJDGP",
            "version": self.config.get("version", "v0.1"),
            "config": self.config,
            "graph_stats": self.graph_stats,
            "anchors": {k: v.tolist() for k, v in self._anchors.items()},
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "extra": extra or {},
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: Path, base: V0Model, device: str | torch.device = "cpu") -> "PhyJDGP":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("model_type") != "PhyJDGP":
            raise ValueError("Not a PhyJDGP checkpoint")
        anchors = payload["anchors"]
        model = cls(
            base=base,
            graph_stats=payload["graph_stats"],
            phys_mean=np.asarray(anchors["phys_mean"], dtype=np.float64),
            phys_chol=np.asarray(anchors["phys_chol"], dtype=np.float64),
            phys_shared=np.asarray(anchors["phys_shared"], dtype=np.float64),
            phys_row=np.asarray(anchors["phys_row"], dtype=np.float64),
            config=payload["config"],
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model


class PhyJPredictor:
    """Official Request -> (Prediction A, Prediction B) adapter compatible with validation.evaluate."""

    def __init__(self, model: PhyJDGP, fallback=None):
        self.model = model
        self.fallback = fallback

    @torch.inference_mode()
    def __call__(self, request: Request) -> tuple[Prediction, Prediction]:
        if not isinstance(request, Request) or self.model.training:
            raise ValueError("Expected a parsed public Request and eval-mode PhyJDGP")

        rows = request.support + request.query
        n = len(request.support)
        q = np.stack([r.q for r in rows])
        mass = np.array([np.nan if r.mass is None else r.mass.item() for r in rows], dtype=np.float64)
        com = np.stack([np.full(3, np.nan) if r.com is None else r.com for r in rows]).astype(np.float64)

        design, basis_mode, e_unit = build_basis(request.robot, q, mass, com)
        if basis_mode == "none":
            if self.fallback is None:
                raise ValueError("No physical chain available and no fallback configured")
            return self.fallback(request)

        has_all_rot = all(o.position is not None and o.orientation is not None for o in request.observations)
        has_pos_only = all(o.position is not None and o.orientation is None for o in request.observations)

        B_sup = design[:n]
        B_qry = design[n:]
        q_sup = q[:n]
        q_qry = q[n:]

        if basis_mode == "no_load":
            if not has_all_rot:
                # Position-only + no_load not in standard 5 views, guard cleanly
                raise ValueError("no_load currently expects full support pose observations")
            nom = np.stack([r.tcp for r in request.support])
            act = np.tile(np.eye(4), (n, 1, 1))
            act[:, :3, 3] = np.stack([o.position for o in request.observations])
            act[:, :3, :3] = np.stack([o.orientation for o in request.observations])
            rel = act.copy()
            rel[:, :3, :3] = act[:, :3, :3] @ nom[:, :3, :3].swapaxes(1, 2)
            rel[:, :3, 3] -= (rel[:, :3, :3] @ nom[:, :3, 3:4])[..., 0]
            y_obs = chart_log(rel)
            res = self.model.predict_tensors(
                request.robot, q_sup, q_qry, request.query_q, B_sup, B_qry, "no_load",
                y_obs=y_obs, e_unit_sup=e_unit[:n],
            )
        elif has_all_rot:
            nom = np.stack([r.tcp for r in request.support])
            act = np.tile(np.eye(4), (n, 1, 1))
            act[:, :3, 3] = np.stack([o.position for o in request.observations])
            act[:, :3, :3] = np.stack([o.orientation for o in request.observations])
            rel = act.copy()
            rel[:, :3, :3] = act[:, :3, :3] @ nom[:, :3, :3].swapaxes(1, 2)
            rel[:, :3, 3] -= (rel[:, :3, :3] @ nom[:, :3, 3:4])[..., 0]
            y_obs = chart_log(rel)
            res = self.model.predict_tensors(
                request.robot, q_sup, q_qry, request.query_q, B_sup, B_qry, "full",
                y_obs=y_obs,
            )
        elif has_pos_only:
            p00_m = np.stack([r.tcp[:3, 3] for r in request.support])
            obs_pos_m = np.stack([o.position for o in request.observations])
            y_pos_mm = 1000.0 * (obs_pos_m - p00_m)
            res = self.model.predict_tensors(
                request.robot, q_sup, q_qry, request.query_q, B_sup, B_qry, "no_orientation",
                y_pos_mm=y_pos_mm, p00_m=p00_m,
            )
        else:
            raise ValueError("Mixed partial support observations not supported in prototype")

        # Build exact official ResponseField for Task A and Task B
        kern_a2, span_np = canonical_law(self.model.base, request.robot, q_sup)
        kernel = replace(
            kern_a2,
            scale=res.r_scale_eff.detach().cpu().numpy(),
            length=res.r_length.detach().cpu().numpy(),
            eta=res.eta,
        )
        coords = request.query_q / span_np
        g_hat = res.g_hat.detach().cpu().numpy()
        e_hat = res.e_hat.detach().cpu().numpy()
        mean_norm = res.r_mean_norm.detach().cpu().numpy()
        red = res.reduction.detach().cpu().numpy()
        if res.full_axis_mode:
            red = red[..., None]  # ResponseField expects [6, U, M, 1] for axis-separable mode
        epi = res.epistemic.detach().cpu().numpy()

        field_a = ResponseField(kernel, coords, mean_norm, red, epi)
        field_b = ResponseField(kernel, coords, res.eta * mean_norm, res.eta * red, res.eta * epi)
        pred_a = Prediction("A", request.indices, g_hat, e_hat, field_a)
        pred_b = Prediction("B", request.indices, g_hat, e_hat, field_b)
        return pred_a, pred_b
