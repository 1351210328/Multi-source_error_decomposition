"""Module 1: Morphology-Conditioned Kinematic Graph Hyper-Prior (KG-HyperPrior)."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from src.models.ger_probability.geometry import size_features
from src.models.ger_v0.model import FeatureMoments
from src.models.ger_v0.public import Robot

NODE_DIM = 48
EDGE_DIM = 28


def _transform_from_12(block: np.ndarray) -> np.ndarray:
    rows = block.reshape(-1, 3, 4)
    out = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
    out[:, :3, :3] = rows[:, :, :3]
    out[:, :3, 3] = rows[:, :, 3]
    return out


def _inverse_rigid(t: np.ndarray) -> np.ndarray:
    rot_t = t[..., :3, :3].swapaxes(-1, -2)
    out = np.broadcast_to(np.eye(4), t.shape).copy()
    out[..., :3, :3] = rot_t
    out[..., :3, 3] = -(rot_t @ t[..., :3, 3:4])[..., 0]
    return out


def extract_robot_graph(robot: Robot) -> tuple[np.ndarray, np.ndarray]:
    """Extract static public-only 8-node, 14-edge kinematic graph from Robot.features.

    Uses strictly whitelisted public fields; never consults any asset cache or hidden ID.
    """
    f = np.asarray(robot.features, dtype=np.float64)
    if f.shape != (230,):
        raise ValueError(f"Expected 230-dim public Robot.features, got {f.shape}")
    if not bool(f[188]):
        raise ValueError("Kinematic graph requires visible nominal_chain")

    pre = _transform_from_12(f[0:72])        # [6, 4, 4]
    post = _transform_from_12(f[72:144])     # [6, 4, 4]
    axes = f[144:162].reshape(6, 3)          # [6, 3]
    flange = _transform_from_12(f[162:174])[0]  # [4, 4]
    lengths = f[174:181]                     # [7]: base->j1 .. j6->flange
    rel_lengths = f[181:188]                 # [7]
    total_len = max(float(lengths.sum()), 1e-6)
    log_len = math.log(total_len)

    has_limits = bool(f[201]) and robot.limits is not None
    limits = np.asarray(robot.limits, dtype=np.float64) if has_limits else np.zeros((6, 2))
    has_mass = bool(f[208])
    masses = f[202:208] if has_mass else np.zeros(6)
    has_com = bool(f[227])
    coms = f[209:227].reshape(6, 3) if has_com else np.zeros((6, 3))
    has_rating = bool(f[229])
    rating = float(f[228]) if has_rating else 0.0

    ws = size_features(robot)
    has_ws = ws is not None
    ws_rad = float(ws[0]) if has_ws else log_len
    ws_ext = float(ws[1]) if has_ws else log_len

    # Cumulative downstream mass-moment proxy for each joint (intrinsic torque capacity scale)
    downstream_mass = np.zeros(6)
    downstream_moment = np.zeros(6)
    if has_mass:
        for j in range(6):
            reach_from_j = np.cumsum(lengths[j + 1:])  # j->j+1 .. j->flange
            dm = masses[j:].sum()
            mom = float(np.sum(masses[j:] * reach_from_j[:6 - j]))
            if has_rating:
                dm += rating
                mom += rating * float(lengths[j + 1:].sum())
            downstream_mass[j] = math.log1p(max(dm, 0.0))
            downstream_moment[j] = math.log1p(max(mom, 0.0))

    nodes = np.zeros((8, NODE_DIM), dtype=np.float64)
    # 0:3 node type one-hot: base, joint, flange
    nodes[0, 0] = 1.0
    nodes[1:7, 1] = 1.0
    nodes[7, 2] = 1.0

    # 3:15 pre[:3] (or flange[:3] on node 7)
    nodes[1:7, 3:15] = pre[:, :3, :].reshape(6, 12)
    nodes[7, 3:15] = flange[:3, :].reshape(12)
    # 15:27 post[:3]
    nodes[1:7, 15:27] = post[:, :3, :].reshape(6, 12)
    # 27:30 joint axis
    nodes[1:7, 27:30] = axes
    # 30:34 limits [lo, hi, span, mask]
    if has_limits:
        nodes[1:7, 30] = limits[:, 0]
        nodes[1:7, 31] = limits[:, 1]
        nodes[1:7, 32] = limits[:, 1] - limits[:, 0]
        nodes[1:7, 33] = 1.0
    # 34:37 segment length, rel length, log total length
    nodes[0, 34] = lengths[0]
    nodes[0, 35] = rel_lengths[0]
    nodes[1:7, 34] = lengths[1:7]
    nodes[1:7, 35] = rel_lengths[1:7]
    nodes[7, 34] = float(np.linalg.norm(flange[:3, 3]))
    nodes[7, 35] = nodes[7, 34] / total_len
    nodes[:, 36] = log_len
    # 37:42 link mass/com + mask
    if has_mass:
        nodes[1:7, 37] = np.log1p(np.maximum(masses, 0.0))
        nodes[0, 37] = math.log1p(max(float(masses.sum()), 0.0))
        nodes[:, 41] = 1.0
    if has_com:
        nodes[1:7, 38:41] = coms
    # 42:48 workspace size, rating, downstream mass/moment
    nodes[:, 42] = ws_rad
    nodes[:, 43] = ws_ext
    nodes[:, 44] = 1.0 if has_ws else 0.0
    nodes[:, 45] = math.log1p(max(rating, 0.0)) if has_rating else 0.0
    nodes[1:7, 46] = downstream_mass
    nodes[1:7, 47] = downstream_moment
    nodes[7, 46] = 1.0 if has_rating else 0.0
    nodes[7, 47] = math.log1p(max(rating * total_len, 0.0)) if has_rating else 0.0

    # 14 directed edges: 0..6 forward (k -> k+1), 7..13 backward (k+1 -> k)
    before = np.concatenate((pre, flange[None]), axis=0)            # [7, 4, 4]
    after = np.concatenate((post, np.eye(4)[None]), axis=0)         # [7, 4, 4]
    edges = np.zeros((14, EDGE_DIM), dtype=np.float64)
    for offset, (a_mat, b_mat, direction) in (
        (0, (before, after, 1.0)),
        (7, (_inverse_rigid(after), _inverse_rigid(before), -1.0)),
    ):
        side = edges[offset:offset + 7]
        side[:, 0:12] = a_mat[:, :3, :].reshape(7, 12)
        side[:, 12:24] = b_mat[:, :3, :].reshape(7, 12)
        side[:, 24] = direction
        side[:, 25] = lengths
        side[:, 26] = rel_lengths
        side[:, 27] = log_len

    return nodes, edges


def fit_robot_graph_stats(robots: list[Robot]) -> dict:
    """Fit standardization moments strictly over Train robots."""
    node_m, edge_m = FeatureMoments(), FeatureMoments()
    for robot in robots:
        if bool(robot.features[188]):
            n, e = extract_robot_graph(robot)
            node_m.add(n)
            edge_m.add(e)
    ns, es = node_m.freeze(), edge_m.freeze()
    return {
        "node_center": ns.center.tolist(),
        "node_scale": ns.scale.tolist(),
        "edge_center": es.center.tolist(),
        "edge_scale": es.scale.tolist(),
    }


class KGHyperPrior(nn.Module):
    """Predicts robot-conditioned physics priors (mu_z, Sigma_z) and GP kernel parameters."""

    def __init__(
        self,
        stats: dict,
        phys_mean: np.ndarray,
        phys_chol: np.ndarray,
        phys_shared: np.ndarray,
        phys_row: np.ndarray,
        hidden: int = 128,
        steps: int = 3,
        g_rank: int = 8,
        e_rank: int = 2,
        dropout: float = 0.0,
        ablation: str | None = None,
    ):
        super().__init__()
        self.hidden = hidden
        self.steps = steps
        self.g_rank = g_rank
        self.e_rank = e_rank
        self.ablation = ablation

        self.register_buffer("node_center", torch.tensor(stats["node_center"], dtype=torch.float32))
        self.register_buffer("node_scale", torch.tensor(stats["node_scale"], dtype=torch.float32))
        self.register_buffer("edge_center", torch.tensor(stats["edge_center"], dtype=torch.float32))
        self.register_buffer("edge_scale", torch.tensor(stats["edge_scale"], dtype=torch.float32))

        # Anchor buffers from Train-only global physics prior (float64 for exact Cholesky)
        pm = np.asarray(phys_mean, dtype=np.float64)
        pc = np.asarray(phys_chol, dtype=np.float64)
        cov = pc @ pc.T
        cov_g = cov[:42, :42]
        cov_e = cov[42:, 42:]
        sd_e = np.sqrt(np.maximum(np.diag(cov_e), 1e-8))
        mu_e = np.maximum(pm[42:], 1e-3)

        self.register_buffer("cov_g_base", torch.tensor(cov_g, dtype=torch.float64))
        self.register_buffer("mu_e_base", torch.tensor(mu_e, dtype=torch.float64))
        self.register_buffer("sd_e_base", torch.tensor(sd_e, dtype=torch.float64))
        self.register_buffer("shared_base", torch.tensor(np.maximum(phys_shared, 1e-10), dtype=torch.float64))
        self.register_buffer("row_base", torch.tensor(np.maximum(phys_row, 1e-10), dtype=torch.float64))

        # Graph encoder in float32 for fast GPU execution (Ampere FP32 Tensor/CUDA cores)
        self.drop = nn.Dropout(dropout)
        self.node_in = nn.Linear(NODE_DIM, hidden)
        self.edge_in = nn.Linear(EDGE_DIM, hidden // 2)
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden + hidden // 2, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)

        # Geometric prior heads (per body node 0..6 -> 6 scale mods + g_rank low-rank factors)
        self.g_scale_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 6),
        )
        self.g_factor_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 6 * g_rank),
        )

        # Elastic prior heads (per joint node 1..6 -> positive mean mod, std mod, e_rank shared coupling)
        self.e_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2 + e_rank),
        )
        # No-load average flange-load elastic prior head (per joint node 1..6 -> mean mod, std mod, row load std)
        self.noload_e_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )

        # Global morphology heads: R amplitude refinement (trans, rot), ARD length mod (6), nuisance floors (4)
        self.global_head = nn.Sequential(
            nn.Linear(4 * hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 6),
        )
        self.ard_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

        # Online Empirical Bayes Inverse-Gamma prior strength (trans, rot) & GN damping
        self.log_kappa = nn.Parameter(torch.tensor([math.log(30.0), math.log(30.0)], dtype=torch.float64))
        self.eb_gate = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float64))
        self.gn_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float64))

        # Global scalar calibration for base prior scale (starts at 0 => identity)
        self.g_global_logscale = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.e_global_logscale = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.noload_row_logscale = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        for mod in (self.g_scale_head[-1], self.g_factor_head[-1], self.e_head[-1],
                    self.noload_e_head[-1], self.global_head[-1], self.ard_head[-1]):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def encode_graph(self, nodes: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """nodes: [..., 8, NODE_DIM], edges: [..., 14, EDGE_DIM] -> h: [..., 8, hidden] (float32)."""
        nodes = nodes.to(torch.float32)
        edges = edges.to(torch.float32)
        squeeze = nodes.ndim == 2
        if squeeze:
            nodes = nodes.unsqueeze(0)
            edges = edges.unsqueeze(0)
        x = self.drop((nodes - self.node_center) / self.node_scale)
        e = self.drop((edges - self.edge_center) / self.edge_scale)
        h = self.node_in(x)
        ef = self.edge_in(e)
        zero = torch.zeros_like(h[:, :1])
        for _ in range(self.steps):
            src = torch.cat((h[:, :-1], h[:, 1:]), dim=1)
            dst = torch.cat((h[:, 1:], h[:, :-1]), dim=1)
            msg = self.msg_mlp(torch.cat((dst, src, ef), dim=-1))
            fwd, rev = msg.chunk(2, dim=1)
            agg = torch.cat((zero, fwd), dim=1) + torch.cat((rev, zero), dim=1)
            h = self.norm(h + self.upd_mlp(torch.cat((h, agg), dim=-1)))
        return h.squeeze(0) if squeeze else h

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        a2_sd: torch.Tensor,
        k1_length: torch.Tensor,
        *,
        no_load: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Return robot-conditioned physics prior and GP kernel parameters (float64)."""
        disable_graph = (self.ablation == "H_ab1_no_hyperprior")
        device = a2_sd.device
        if disable_graph:
            g_body_delta = torch.zeros((7, 6), dtype=torch.float64, device=device)
            g_fac = torch.zeros((42, self.g_rank), dtype=torch.float64, device=device)
            e_raw = torch.zeros((6, 2 + self.e_rank), dtype=torch.float64, device=device)
            nl_raw = torch.zeros((6, 3), dtype=torch.float64, device=device)
            glob = torch.zeros(6, dtype=torch.float64, device=device)
            ard_delta = torch.zeros(6, dtype=torch.float64, device=device)
        else:
            h = self.encode_graph(nodes, edges)  # [8, H] float32
            g_pool = torch.cat((h[0], h[1:7].mean(0), h[1:7].amax(0), h[7]), dim=-1)
            g_body_delta = self.g_scale_head(h[:7]).to(torch.float64)
            g_fac = (0.25 * torch.tanh(self.g_factor_head(h[:7]))).to(torch.float64).reshape(42, self.g_rank)
            e_raw = self.e_head(h[1:7]).to(torch.float64)
            nl_raw = self.noload_e_head(h[1:7]).to(torch.float64)
            glob = self.global_head(g_pool).to(torch.float64)
            ard_delta = self.ard_head(h[1:7]).squeeze(-1).to(torch.float64)

        # 1. Geometric prior covariance Sigma_G [42, 42]
        g_glob = self.g_global_logscale.repeat_interleave(3)[None, :]
        g_mult = torch.exp(torch.clamp(g_body_delta + g_glob, -2.5, 2.5)).reshape(42)
        cov_g = (g_mult[:, None] * self.cov_g_base * g_mult[None, :]) + (g_fac @ g_fac.T)
        cov_g = 0.5 * (cov_g + cov_g.T) + 1e-8 * torch.eye(42, dtype=torch.float64, device=device)
        chol_g = torch.linalg.cholesky(cov_g)

        # 2. Elastic prior mean & covariance [6], [6, 6]
        mu_e = self.mu_e_base * torch.exp(torch.clamp(e_raw[:, 0], -3.5, 3.5))
        sd_e = self.sd_e_base * torch.exp(torch.clamp(e_raw[:, 1] + self.e_global_logscale, -3.5, 3.5))
        v_e = sd_e[:, None] * (0.6 * torch.tanh(e_raw[:, 2:]))
        cov_e = torch.diag(sd_e * sd_e) + (v_e @ v_e.T) + 1e-6 * torch.eye(6, dtype=torch.float64, device=device)
        chol_e = torch.linalg.cholesky(cov_e)

        if not no_load:
            mu_z = torch.cat((torch.zeros(42, dtype=torch.float64, device=device), mu_e), dim=0)
            chol_z = torch.zeros((48, 48), dtype=torch.float64, device=device)
            chol_z[:42, :42] = chol_g
            chol_z[42:, 42:] = chol_e
            noload_row_sd = None
        else:
            mu_flange = (0.35 * mu_e) * torch.exp(torch.clamp(nl_raw[:, 0], -3.0, 3.0))
            sd_flange = (0.35 * sd_e) * torch.exp(torch.clamp(nl_raw[:, 1], -3.0, 3.0))
            chol_flange = torch.diag(sd_flange)
            mu_z = torch.cat((torch.zeros(42, dtype=torch.float64, device=device), mu_e, mu_flange), dim=0)
            chol_z = torch.zeros((54, 54), dtype=torch.float64, device=device)
            chol_z[:42, :42] = chol_g
            chol_z[42:48, 42:48] = chol_e
            chol_z[48:54, 48:54] = chol_flange
            noload_row_sd = (0.35 * mu_e) * torch.exp(torch.clamp(nl_raw[:, 2], -3.0, 3.0))

        # 3. GP kernel parameters (anchored on GP v4 A2 + K1!)
        r_mult = torch.exp(torch.clamp(glob[:2], -0.7, 0.7)).repeat_interleave(3)
        r_scale = a2_sd * r_mult
        r_length = k1_length * torch.exp(torch.clamp(ard_delta, -0.45, 0.45))

        sh_mult = torch.exp(torch.clamp(glob[2:4], -4.0, 2.0)).repeat_interleave(3)
        rw_mult = torch.exp(torch.clamp(glob[4:6], -5.0, 2.0)).repeat_interleave(3)
        shared_var = (0.15 * self.shared_base) * sh_mult + (1e-4 * r_scale) ** 2
        row_var = (0.15 * self.row_base) * rw_mult + (1e-4 * r_scale) ** 2

        if no_load:
            nl_floor = (torch.exp(torch.clamp(self.noload_row_logscale, -3.0, 2.0)).repeat_interleave(3)
                        * (0.15 * r_scale)) ** 2
            row_var = row_var + nl_floor

        kappa = torch.exp(torch.clamp(self.log_kappa, math.log(2.0), math.log(500.0)))
        eb_strength = (
            torch.zeros(2, dtype=torch.float64, device=device)
            if self.ablation == "H_ab3_no_eb"
            else torch.sigmoid(self.eb_gate)
        )
        gn_damping = 0.25 + 0.75 * torch.sigmoid(self.gn_logit)

        return {
            "mu_z": mu_z,
            "chol_z": chol_z,
            "r_scale": r_scale,
            "r_length": r_length,
            "shared_var": shared_var,
            "row_var": row_var,
            "kappa": kappa,
            "eb_strength": eb_strength,
            "gn_damping": gn_damping,
            "noload_row_sd": noload_row_sd,
            "g_dim": 42,
        }
