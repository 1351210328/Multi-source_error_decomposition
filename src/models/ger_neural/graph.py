"""Nominal graph features from the public Robot schema, in production FK frames."""
import numpy as np
import torch
from torch import nn

from docs.geu_v5.geu_v5.physics import chain_frames, gravity_torques, pose
from src.models.ger_v0.model import FeatureMoments
from src.models.ger_v0.public import Robot
from src.models.ger_physics.response import basis

GRAVITY = np.array([0., 0., -9.81])
NODE_WIDTH = 58
EDGE_WIDTH = 52
MASS = slice(49, 53)
TORQUE = 48


def transform(block):
    rows = block.reshape(-1, 3, 4)
    return pose(rows[..., 3], rows[..., :3])


def inverse(t):
    rotation = t[..., :3, :3].swapaxes(-1, -2)
    return pose(-(rotation @ t[..., :3, 3:4])[..., 0], rotation)


def chain(robot):
    # Robot.from_public packs only visible features; never consult an asset cache.
    f = robot.features
    if f.shape != (230,):
        raise ValueError("Unknown public robot layout")
    if not f[188]:
        return None
    return dict(joint_pre_m=transform(f[:72]), joint_post_m=transform(f[72:144]),
                joint_axis_local=f[144:162].reshape(6, 3),
                link6_to_flange_m=transform(f[162:174])[0])


def available(robot, mass, com, partial=False):
    f = robot.features
    return (bool(f[188]) and (partial or bool(f[208] and f[227]))
            and np.isfinite(mass).all() and np.isfinite(com).all())


def graph_rows(robot, q, mass, com, *, with_design=True):
    """Return raw features [rows,8,58], [rows,14,52] and the unchanged C basis."""
    f = robot.features
    spec = chain(robot)
    if spec is None or not available(robot, mass, com, partial=True):
        raise ValueError("Incomplete graph request")
    pre, post, axes, flange = spec.values()
    weights, centers = f[202:208], f[209:227].reshape(6, 3)
    bodies, directions, origins = chain_frames(q, pre, axes, post)
    tip = bodies[:, -1] @ flange
    count = len(q)
    nodes = np.full((count, 8, NODE_WIDTH), np.nan)
    nodes[:, 0, 53:56] = GRAVITY
    joints = nodes[:, 1:7]
    joints[..., :3] = axes
    joints[..., 3:6] = np.stack((q, np.sin(q), np.cos(q)), -1)
    if robot.limits is not None:
        joints[..., 6:8] = robot.limits
    joints[..., 8:20] = pre[:, :3].reshape(6, 12)
    joints[..., 20:32] = post[:, :3].reshape(6, 12)
    joints[..., 32:35] = origins
    joints[..., 35:38] = directions
    arm = tip[:, None, :3, 3] - origins
    joints[..., 38:41] = arm
    joints[..., 41:44] = 1000 * np.cross(origins, directions)
    joints[..., 44:47] = directions
    joints[..., 47] = f[175:181]
    design = None
    if f[208] and f[227]:
        joints[..., TORQUE] = gravity_torques(
            bodies, directions, origins, weights, centers, tip, mass, com, GRAVITY)
        joints[..., 49] = weights
        joints[..., 50:53] = centers
        if with_design:
            raw = {k: {"mask": True, "value": value} for k, value in
                   (("nominal_chain", spec), ("link_mass_kg", weights), ("link_com_body_m", centers))}
            design = basis(raw, q, mass, com)
    joints[..., 53:56] = bodies[..., :3, :3].swapaxes(-1, -2) @ GRAVITY
    nodes[:, 0, 47] = f[174]
    nodes[:, 7, 8:20] = flange[:3].ravel()
    nodes[:, 7, 49] = mass
    nodes[:, 7, 50:53] = com
    nodes[:, 7, 53:56] = tip[..., :3, :3].swapaxes(-1, -2) @ GRAVITY
    nodes[:, 7, 56] = f[228]
    nodes[:, :, 57] = np.array([0] + [1] * 6 + [0])  # revolute
    parent = np.concatenate((np.broadcast_to(np.eye(4), (count, 1, 4, 4)), bodies), 1)
    child = np.concatenate((bodies, tip[:, None]), 1)
    before = np.concatenate((pre, flange[None]))
    after = np.concatenate((post, np.eye(4)[None]))
    zero, current = before @ after, inverse(parent) @ child
    edges = np.empty((count, 14, EDGE_WIDTH))
    for offset, transforms in ((0, (before, after, zero, current)),
                               (7, (inverse(after), inverse(before), inverse(zero), inverse(current)))):
        side = edges[:, offset:offset+7]
        for i, matrix in enumerate(transforms):
            side[..., 12*i:12*(i+1)] = matrix[..., :3, :].reshape(-1, 7, 12)
        side[..., 48] = 1 if offset == 0 else -1
        side[..., 49] = f[174:181]
        side[..., 50] = f[181:188]
        side[..., 51] = np.linalg.norm(current[..., :3, 3], axis=-1)
    return nodes, edges, design


def fit_graph_stats(grids):
    """Streaming moments. Caller supplies only the fitting fold's nominal grids."""
    node, edge = FeatureMoments(), FeatureMoments()
    for grid in grids:
        robot = Robot.from_public(grid.robot_view("full"))
        if not available(robot, grid.loads, grid.com):
            continue
        nodes, edges, _ = graph_rows(robot, np.repeat(grid.q, len(grid.loads), axis=0),
                                     np.tile(grid.loads, len(grid.q)), np.tile(grid.com, (len(grid.q), 1)),
                                     with_design=False)
        node.add(nodes.reshape(-1, NODE_WIDTH))
        edge.add(edges.reshape(-1, EDGE_WIDTH))
    if node.totals is None:
        raise ValueError("No complete training graphs")
    return {name: [s.center.tolist(), s.scale.tolist()]
            for name, s in (("nodes", node.freeze()), ("edges", edge.freeze()))}


class ChainGraph(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        self.variant = config.get("ablation")
        self.steps = config.get("steps", 3)
        stats = config.get("graph_stats", {})
        for key, size in (("nodes", NODE_WIDTH), ("edges", EDGE_WIDTH)):
            values = stats.get(key, [np.zeros(size), np.ones(size)])
            self.register_buffer(key, torch.tensor(np.asarray(values), dtype=torch.float32))
        self.register_buffer("types", torch.eye(3)[[0]+[1]*6+[2]])
        edge_width = config.get("edge_width", 32)
        node_width = 2 * NODE_WIDTH + 3
        if self.variant == "G1":
            # Match the message passing parameter count with a narrow hidden layer.
            self.flat = nn.Sequential(nn.Linear(8*node_width + 14*EDGE_WIDTH, 52), nn.SiLU(),
                                      nn.Linear(52, width))
        else:
            self.node = nn.Linear(node_width, width)
            self.pool = nn.Linear(2*width, width)
            if self.variant != "G4":
                self.edge = nn.Linear(EDGE_WIDTH, edge_width)
                self.message = nn.Sequential(nn.Linear(2*width+edge_width, width), nn.SiLU(),
                                             nn.Linear(width, width))
                self.update = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(), nn.Linear(width, width))
                self.norm = nn.LayerNorm(width)
        self.fuse = nn.Linear(2*width, width)

    def forward(self, public, nodes, edges):
        visible = torch.isfinite(nodes)
        x = torch.where(visible, (nodes - self.nodes[0]) / self.nodes[1], 0.)
        if self.variant in ("G2", "G10"):
            channels = MASS if self.variant == "G2" else TORQUE
            x[..., channels] = 0
            visible[..., channels] = False
        x = torch.cat((x, visible, self.types.expand(len(nodes), -1, -1)), -1)
        e = (edges - self.edges[0]) / self.edges[1]
        if self.variant == "G3":
            e[..., :48] = 0
            e[..., 49:] = 0
        if self.variant == "G1":
            graph = self.flat(torch.cat((x.flatten(1), e.flatten(1)), -1))
        else:
            h = self.node(x)
            if self.variant != "G4":
                edge = self.edge(e)
                for _ in range(self.steps):
                    source = torch.cat((h[:, :-1], h[:, 1:]), 1)
                    target = torch.cat((h[:, 1:], h[:, :-1]), 1)
                    message = self.message(torch.cat((target, source, edge), -1))
                    forward, reverse = message.chunk(2, dim=1)
                    zero = torch.zeros_like(h[:, :1])
                    summed = torch.cat((zero, forward), 1) + torch.cat((reverse, zero), 1)
                    h = self.norm(h + self.update(torch.cat((h, summed), -1)))
            graph = self.pool(torch.cat((h[:, 1:7].mean(1), h[:, 7]), -1))
        return self.fuse(torch.cat((public, graph), -1))
