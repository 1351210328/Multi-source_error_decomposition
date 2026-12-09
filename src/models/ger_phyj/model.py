"""Full PhyJ-DGP (Model H) module covering all 5 views and official Request predictor."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from docs.geu_v5.geu_v5.physics import chart_log
from src.models.ger_joint.posterior import ResponseField
from src.models.ger_probability.geometry import canonical_law
from src.models.ger_v0.model import Model as V0Model, Prediction
from src.models.ger_v0.public import Request

from .basis import build_basis
from .neural_basis import NeuralLinearBasis, base_tip_basis, extract_chainless_features
from .robot_graph import KGHyperPrior, extract_robot_graph
from .solver import JointGPSolver, SolveResult

VALID_ABLATIONS = (
    None,
    "H_ab1_no_hyperprior",
    "H_ab2_single_gn",
    "H_ab3_no_eb",
    "H_ab4_no_joint_marg",
    "H_ab5_no_pos_e",
    "H_ab6_no_noload_phys",
)


class PhyJDGP(nn.Module):
    """Model H: Physics-Informed Neural Hyper-Prior, Unified 5-View Basis & Joint GP Solver."""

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
        self.ablation = self.config.get("ablation")
        if self.ablation not in VALID_ABLATIONS:
            raise ValueError(f"Unknown PhyJDGP ablation: {self.ablation}")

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
            dropout=float(self.config.get("dropout", 0.0)),
            ablation=self.ablation,
        )
        self.use_neural_basis = bool(self.config.get("use_neural_basis", True))
        if self.use_neural_basis:
            self.neural_basis = NeuralLinearBasis(
                width=int(self.config.get("neural_width", 256)),
                dropout=float(self.config.get("neural_dropout", 0.05)),
            )
        else:
            self.neural_basis = None

        gn_steps = 1 if self.ablation == "H_ab2_single_gn" else int(self.config.get("gn_steps", 3))
        eb_refine = False if self.ablation == "H_ab3_no_eb" else bool(self.config.get("eb_refine", True))
        positive_e = False if self.ablation == "H_ab5_no_pos_e" else bool(self.config.get("positive_e", True))
        joint_marg = False if self.ablation == "H_ab4_no_joint_marg" else bool(self.config.get("joint_marginalize", True))

        self.solver = JointGPSolver(
            eta=float(self.config.get("eta", 0.3)),
            gn_steps=gn_steps,
            eb_refine=eb_refine,
            positive_e=positive_e,
            joint_marginalize=joint_marg,
        )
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
        graph_tensors: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> SolveResult:
        """Unified differentiable forward pass across all 5 views."""
        kern_a2, span_np = canonical_law(self.base, robot, q_sup)
        a2_sd = self._to_t(kern_a2.scale)
        k1_len = self._to_t(np.broadcast_to(np.asarray(kern_a2.length, dtype=np.float64), (6,)))

        u_q, inv_np, cnt_np = np.unique(q_sup, axis=0, return_inverse=True, return_counts=True)
        X_sup_u = self._to_t(u_q / span_np)
        X_qry_u = self._to_t(q_qry_unique / span_np)
        inv_t = torch.as_tensor(inv_np, dtype=torch.long, device=self.device)
        cnt_t = self._to_t(cnt_np)

        if mode in ("no_physical", "native"):
            if self.neural_basis is None:
                raise RuntimeError("NeuralLinearBasis not enabled on this PhyJDGP checkpoint")
            kappa = torch.exp(torch.clamp(self.hyperprior.log_kappa, float(np.log(2.0)), float(np.log(500.0))))
            eb_s = (
                torch.zeros(2, dtype=torch.float64, device=self.device)
                if self.ablation == "H_ab3_no_eb"
                else torch.sigmoid(self.hyperprior.eb_gate)
            )
            design_all, prior = self.neural_basis(
                self._to_t(row_x_all, dtype=torch.float32),
                self._to_t(load_scale_all, dtype=torch.float32),
                self._to_t(bt_basis_all, dtype=torch.float64),
                a2_sd,
                k1_len,
                kappa,
                eb_s,
                native=(mode == "native"),
            )
            n = len(q_sup)
            return self.solver.solve_full(
                self._to_t(y_obs), design_all[:n], design_all[n:], X_sup_u, X_qry_u, inv_t, cnt_t, prior
            )

        if graph_tensors is None:
            nodes_np, edges_np = extract_robot_graph(robot)
            nodes_t = self._to_t(nodes_np, dtype=torch.float32)
            edges_t = self._to_t(edges_np, dtype=torch.float32)
        else:
            nodes_t, edges_t = graph_tensors

        prior = self.hyperprior(nodes_t, edges_t, a2_sd, k1_len, no_load=(mode == "no_load"))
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
            "version": self.config.get("version", "v0.2"),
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
        cfg = dict(payload["config"])
        sd = payload["state_dict"]
        # Backward compatibility with v0_1_proto checkpoints (which lacked neural_basis & dropout layers)
        has_nb = any(k.startswith("neural_basis.") for k in sd)
        cfg["use_neural_basis"] = has_nb
        model = cls(
            base=base,
            graph_stats=payload["graph_stats"],
            phys_mean=np.asarray(anchors["phys_mean"], dtype=np.float64),
            phys_chol=np.asarray(anchors["phys_chol"], dtype=np.float64),
            phys_shared=np.asarray(anchors["phys_shared"], dtype=np.float64),
            phys_row=np.asarray(anchors["phys_row"], dtype=np.float64),
            config=cfg,
        )
        # Map v0_1_proto sequential indices (without dropout layer at index 2) if needed
        if "hyperprior.msg_mlp.2.weight" in sd and "hyperprior.msg_mlp.3.weight" in model.state_dict():
            remapped = {}
            for k, v in sd.items():
                nk = k
                for prefix in (
                    "hyperprior.msg_mlp.", "hyperprior.upd_mlp.",
                    "hyperprior.g_scale_head.", "hyperprior.g_factor_head.",
                    "hyperprior.e_head.", "hyperprior.noload_e_head.",
                    "hyperprior.global_head.", "hyperprior.ard_head.",
                ):
                    if nk.startswith(prefix + "2."):
                        nk = prefix + "3." + nk[len(prefix + "2."):]
                remapped[nk] = v
            sd = remapped
        model.load_state_dict(sd, strict=True)
        model.to(device)
        model.eval()
        return model


class PhyJPredictor:
    """Official Request -> (Prediction A, Prediction B) adapter covering all 5 views natively."""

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
        q_sup, q_qry = q[:n], q[n:]
        tcp_all = np.stack([r.tcp for r in rows])
        mass = np.array([np.nan if r.mass is None else r.mass.item() for r in rows], dtype=np.float64)
        com = np.stack([np.full(3, np.nan) if r.com is None else r.com for r in rows]).astype(np.float64)

        design, basis_mode, e_unit = build_basis(request.robot, q, mass, com)
        has_all_rot = all(o.position is not None and o.orientation is not None for o in request.observations)
        has_pos_only = all(o.position is not None and o.orientation is None for o in request.observations)

        # Ablation H_ab6: disable physical no_load basis (route to chainless native branch)
        if basis_mode == "no_load" and self.model.ablation == "H_ab6_no_noload_phys":
            basis_mode = "none"

        def _support_y_obs():
            nom = tcp_all[:n]
            act = np.tile(np.eye(4), (n, 1, 1))
            act[:, :3, 3] = np.stack([o.position for o in request.observations])
            act[:, :3, :3] = np.stack([o.orientation for o in request.observations])
            rel = act.copy()
            rel[:, :3, :3] = act[:, :3, :3] @ nom[:, :3, :3].swapaxes(1, 2)
            rel[:, :3, 3] -= (rel[:, :3, :3] @ nom[:, :3, 3:4])[..., 0]
            return chart_log(rel)

        if basis_mode == "none":
            if self.model.neural_basis is None:
                if self.fallback is None:
                    raise ValueError("No physical chain available and no neural_basis/fallback configured")
                return self.fallback(request)
            if not has_all_rot:
                raise ValueError("Chainless neural basis currently expects full support pose observations")
            has_load = np.isfinite(mass).all() and np.isfinite(com).all()
            rating = float(request.robot.features[228]) if bool(request.robot.features[229]) else None
            row_x, load_sc = extract_chainless_features(
                q, tcp_all,
                mass if has_load else None,
                com if has_load else None,
                rating if has_load else None,
            )
            bt = base_tip_basis(tcp_all)
            mode = "no_physical" if has_load else "native"
            res = self.model.predict_tensors(
                request.robot, q_sup, q_qry, request.query_q, mode,
                y_obs=_support_y_obs(), row_x_all=row_x, load_scale_all=load_sc, bt_basis_all=bt,
            )
        elif basis_mode == "no_load":
            if not has_all_rot:
                raise ValueError("no_load currently expects full support pose observations")
            res = self.model.predict_tensors(
                request.robot, q_sup, q_qry, request.query_q, "no_load",
                B_sup=design[:n], B_qry=design[n:], y_obs=_support_y_obs(), e_unit_sup=e_unit[:n],
            )
        elif has_all_rot:
            res = self.model.predict_tensors(
                request.robot, q_sup, q_qry, request.query_q, "full",
                B_sup=design[:n], B_qry=design[n:], y_obs=_support_y_obs(),
            )
        elif has_pos_only:
            p00_m = tcp_all[:n, :3, 3]
            obs_pos_m = np.stack([o.position for o in request.observations])
            y_pos_mm = 1000.0 * (obs_pos_m - p00_m)
            res = self.model.predict_tensors(
                request.robot, q_sup, q_qry, request.query_q, "no_orientation",
                B_sup=design[:n], B_qry=design[n:], y_pos_mm=y_pos_mm, p00_m=p00_m,
            )
        else:
            raise ValueError("Mixed partial support observations not supported")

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
            red = red[..., None]
        epi = res.epistemic.detach().cpu().numpy()

        field_a = ResponseField(kernel, coords, mean_norm, red, epi)
        field_b = ResponseField(kernel, coords, res.eta * mean_norm, res.eta * red, res.eta * epi)
        pred_a = Prediction("A", request.indices, g_hat, e_hat, field_a)
        pred_b = Prediction("B", request.indices, g_hat, e_hat, field_b)
        return pred_a, pred_b
