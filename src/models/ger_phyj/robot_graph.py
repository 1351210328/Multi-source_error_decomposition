"""模块 1：形态条件化运动学图超先验网络（KG-HyperPrior）。"""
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
    """从 Robot.features 中提取仅依赖公开信息的静态 8 节点、14 有向边运动学图。

    严格使用白名单公开字段；绝不访问任何资产缓存或隐藏标识符。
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
    lengths = f[174:181]                     # [7]：基座->关节1 .. 关节6->法兰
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

    # 各关节下游累积质量与力矩代理量（表征关节固有承载力矩尺度）
    downstream_mass = np.zeros(6)
    downstream_moment = np.zeros(6)
    if has_mass:
        for j in range(6):
            reach_from_j = np.cumsum(lengths[j + 1:])  # 关节 j->j+1 .. 关节 j->法兰
            dm = masses[j:].sum()
            mom = float(np.sum(masses[j:] * reach_from_j[:6 - j]))
            if has_rating:
                dm += rating
                mom += rating * float(lengths[j + 1:].sum())
            downstream_mass[j] = math.log1p(max(dm, 0.0))
            downstream_moment[j] = math.log1p(max(mom, 0.0))

    nodes = np.zeros((8, NODE_DIM), dtype=np.float64)
    # 0:3 节点类型独热编码：基座、关节、法兰
    nodes[0, 0] = 1.0
    nodes[1:7, 1] = 1.0
    nodes[7, 2] = 1.0

    # 3:15 关节前置变换 pre[:3]（节点 7 处为 flange[:3]）
    nodes[1:7, 3:15] = pre[:, :3, :].reshape(6, 12)
    nodes[7, 3:15] = flange[:3, :].reshape(12)
    # 15:27 关节后置变换 post[:3]
    nodes[1:7, 15:27] = post[:, :3, :].reshape(6, 12)
    # 27:30 局部关节轴向
    nodes[1:7, 27:30] = axes
    # 30:34 关节限位 [下界, 上界, 跨度, 掩码]
    if has_limits:
        nodes[1:7, 30] = limits[:, 0]
        nodes[1:7, 31] = limits[:, 1]
        nodes[1:7, 32] = limits[:, 1] - limits[:, 0]
        nodes[1:7, 33] = 1.0
    # 34:37 连杆段长度、相对长度、对数总臂展
    nodes[0, 34] = lengths[0]
    nodes[0, 35] = rel_lengths[0]
    nodes[1:7, 34] = lengths[1:7]
    nodes[1:7, 35] = rel_lengths[1:7]
    nodes[7, 34] = float(np.linalg.norm(flange[:3, 3]))
    nodes[7, 35] = nodes[7, 34] / total_len
    nodes[:, 36] = log_len
    # 37:42 连杆质量/质心 + 掩码
    if has_mass:
        nodes[1:7, 37] = np.log1p(np.maximum(masses, 0.0))
        nodes[0, 37] = math.log1p(max(float(masses.sum()), 0.0))
        nodes[:, 41] = 1.0
    if has_com:
        nodes[1:7, 38:41] = coms
    # 42:48 工作空间尺度、额定负载、下游累积质量/力矩
    nodes[:, 42] = ws_rad
    nodes[:, 43] = ws_ext
    nodes[:, 44] = 1.0 if has_ws else 0.0
    nodes[:, 45] = math.log1p(max(rating, 0.0)) if has_rating else 0.0
    nodes[1:7, 46] = downstream_mass
    nodes[1:7, 47] = downstream_moment
    nodes[7, 46] = 1.0 if has_rating else 0.0
    nodes[7, 47] = math.log1p(max(rating * total_len, 0.0)) if has_rating else 0.0

    # 14 条有向边：0..6 为前向边 (k -> k+1)，7..13 为反向边 (k+1 -> k)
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
    """严格仅在训练集机器人上拟合图特征标准化统计矩。"""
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
    """预测机器人形态条件化的物理先验 (mu_z, Sigma_z) 与高斯过程（GP）核超参数。"""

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

        # 源自纯训练集全局物理先验的锚定缓冲区（采用 float64 以保证精确 Cholesky 分解）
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

        # 采用 float32 的图编码器以实现高效 GPU 计算（适配 Ampere FP32 Tensor/CUDA 核心）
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

        # 几何先验预测头（对应刚体节点 0..6 -> 6 个尺度调制项 + g_rank 个低秩因子）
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

        # 弹性先验预测头（对应关节节点 1..6 -> 正均值调制、标准差调制、e_rank 维共享耦合项）
        self.e_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 2 + e_rank),
        )
        # 无负载视图平均法兰负载弹性先验预测头（对应关节节点 1..6 -> 均值调制、标准差调制、逐行负载标准差）
        self.noload_e_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 3),
        )

        # 全局形态预测头：残差场 R 幅度修正（平移、旋转）、6 轴 ARD 长度尺度调制与 4 项冗余噪声下界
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

        # 在线经验贝叶斯逆伽马先验强度（平移、旋转）与高斯-牛顿（GN）阻尼参数
        self.log_kappa = nn.Parameter(torch.tensor([math.log(30.0), math.log(30.0)], dtype=torch.float64))
        self.eb_gate = nn.Parameter(torch.tensor([0.0, 0.0], dtype=torch.float64))
        self.gn_logit = nn.Parameter(torch.tensor(1.5, dtype=torch.float64))

        # 基础先验尺度的全局标量校准参数（初始为 0，对应恒等缩放）
        self.g_global_logscale = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.e_global_logscale = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.noload_row_logscale = nn.Parameter(torch.zeros(2, dtype=torch.float64))

        for mod in (self.g_scale_head[-1], self.g_factor_head[-1], self.e_head[-1],
                    self.noload_e_head[-1], self.global_head[-1], self.ard_head[-1]):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)

    def encode_graph(self, nodes: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        """输入节点特征 nodes: [..., 8, NODE_DIM] 与边特征 edges: [..., 14, EDGE_DIM] -> 输出节点隐表示 h: [..., 8, hidden] (float32)。"""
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
        """返回机器人形态条件化的物理先验与 GP 核超参数字典（float64）。"""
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

        # 1. 几何先验协方差矩阵 Sigma_G [42, 42]
        g_glob = self.g_global_logscale.repeat_interleave(3)[None, :]
        g_mult = torch.exp(torch.clamp(g_body_delta + g_glob, -2.5, 2.5)).reshape(42)
        cov_g = (g_mult[:, None] * self.cov_g_base * g_mult[None, :]) + (g_fac @ g_fac.T)
        cov_g = 0.5 * (cov_g + cov_g.T) + 1e-8 * torch.eye(42, dtype=torch.float64, device=device)
        chol_g = torch.linalg.cholesky(cov_g)

        # 2. 弹性先验均值与协方差矩阵 [6], [6, 6]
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

        # 3. GP 核参数（锚定于 GP v4 的 A2 幅度与 K1 核长度尺度）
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
