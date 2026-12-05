"""Eight frozen physical acceptance checks on analytical public chains."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import torch

from docs.geu_v5.geu_v5.mass import MovingMass, aggregate_mass, explicit_torques, flange_point
from docs.geu_v5.geu_v5.physics import chain_frames, chart_log, gravity_torques
from src.models.ger_neural import NeuralCenter, fit_graph_stats
from src.models.ger_neural.graph import GRAVITY, graph_rows, inverse, transform
from src.models.ger_physics.response import basis
from src.models.ger_v0.data import VIEWS, visible
from src.models.ger_v0.public import Request, Robot
from tests.test_neural import fixture

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "docs/geu_v5"), *sys.path]):
    from docs.geu_v5.geu_v5.installation import rigid


def matrices(edges, start):
    return transform(edges[..., start:start+12]).reshape(len(edges), 14, 4, 4)


class GraphPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.episode, cls.base, cls.physics, cls.scales = fixture()
        cls.grid = cls.episode.grid
        cls.robot = Robot.from_public(cls.grid.robot)
        cls.pre, cls.post, cls.axes, cls.flange = cls.grid.robot["nominal_chain"]["value"].values()
        cls.chain = dict(axes=cls.axes, after=cls.post, flange=cls.flange)
        cls.q = np.vstack((np.zeros(6), cls.grid.q[:3], np.full(6, 2.999999)))
        cls.mass = np.arange(len(cls.q), dtype=float)
        cls.com = np.tile([.025, -.025, .07], (len(cls.q), 1))
        cls.nodes, cls.edges, cls.design = graph_rows(cls.robot, cls.q, cls.mass, cls.com)
        cls.backup = NeuralCenter("B", cls.base, cls.scales, {}).eval()
        cls.model = NeuralCenter("G", cls.base, cls.scales,
                                 {"graph_stats": fit_graph_stats([cls.grid])}, cls.physics, cls.backup).eval()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_single_axis(self):
        robot = Robot.from_public(fixture(single=True)[0].grid.robot)
        q = np.zeros((2, 6))
        q[1, 0] = np.pi/2
        nodes, _, _ = graph_rows(robot, q, np.ones(2), np.zeros((2, 3)))
        assert_allclose(nodes[1, 1, 38:41], [0, 0, -1], atol=1e-10, rtol=0)
        assert_allclose(nodes[0, 1, 48], 9.81, atol=1e-9, rtol=0)
        assert_allclose(nodes[:, 1, 41:44], 0., atol=1e-8, rtol=0)

    def test_rigid_and_chain(self):
        bodies, axes, origins = chain_frames(self.q, self.pre, self.axes, self.post)
        assert_allclose(self.nodes[:, 1:7, 32:35], origins, atol=1e-10, rtol=0)
        assert_allclose(self.nodes[:, 1:7, 35:38], axes, atol=1e-10, rtol=0)
        frame = np.eye(4)
        for i, move in enumerate(matrices(self.edges, 36).transpose(1, 0, 2, 3)[:7]):
            frame = frame @ move
            reference = bodies[:, i] if i < 6 else rigid(self.q, self.chain, self.pre)
            assert_allclose(frame, reference, atol=1e-10, rtol=0)
        assert_allclose(frame[1:4], self.grid.nominal[:3, 0], atol=1e-10, rtol=0)

    def test_left_chart_and_cartesian_jacobians(self):
        h = 1e-6
        for i, perturb in enumerate(np.eye(6)*h):
            plus = rigid(self.q[:-1]+perturb, self.chain, self.pre)
            minus = rigid(self.q[:-1]-perturb, self.chain, self.pre)
            numerical = chart_log(plus @ inverse(minus)) / (2*h)
            joint = self.nodes[:-1, i+1]
            cartesian = np.cross(joint[:, 35:38], joint[:, 38:41])
            assert_allclose((plus[:, :3, 3]-minus[:, :3, 3])/(2*h), cartesian, atol=1e-7, rtol=0)
            assert_allclose(joint[:, 41:44], numerical[:, :3], atol=1e-4, rtol=0)
            assert_allclose(joint[:, 44:47], numerical[:, 3:], atol=1e-7, rtol=0)

    def test_joint_torques_and_response(self):
        bodies, axes, origins = chain_frames(self.q, self.pre, self.axes, self.post)
        tau = gravity_torques(bodies, axes, origins, np.arange(1., 7.), np.zeros((6, 3)),
                              bodies[:, -1] @ self.flange, self.mass, self.com, GRAVITY)
        assert_allclose(self.nodes[:, 1:7, 48], tau, atol=1e-9, rtol=1e-10)
        assert_allclose(self.design, basis(self.grid.robot, self.q, self.mass, self.com),
                        atol=1e-10, rtol=1e-10)

    def test_load_direction_and_tool_once(self):
        robot = Robot.from_public(fixture(single=True)[0].grid.robot)
        q = np.zeros((5, 6))
        com = np.zeros((5, 3))
        com[3:, 0] = [-2., -1.]
        nodes, _, _ = graph_rows(robot, q, np.array([0., 1., 2., 1., 1.]), com)
        assert_allclose(nodes[:, 1, 48], [0, 9.81, 19.62, -9.81, 0.], rtol=0, atol=1e-9)
        terms = [MovingMass(str(i), i, float(i+1), np.zeros(3)) for i in range(6)]
        terms.append(flange_point("tool", .25, np.array([.01, -.01, .035]), self.flange))
        weights, centers = aggregate_mass(terms)
        raw = dict(self.grid.robot, link_mass_kg=visible(weights), link_com_body_m=visible(centers))
        nodes, _, _ = graph_rows(Robot.from_public(raw), self.q, np.zeros(len(self.q)), self.com)
        frames = chain_frames(self.q, self.pre, self.axes, self.post)
        assert_allclose(nodes[:, 1:7, 48], explicit_torques(*frames, terms, GRAVITY), rtol=0, atol=1e-9)

    def test_reverse_edges(self):
        for start, reverse_start in ((0, 12), (12, 0), (24, 24), (36, 36)):
            product = matrices(self.edges, start)[:, :7] @ matrices(self.edges, reverse_start)[:, 7:]
            assert_allclose(product, np.broadcast_to(np.eye(4), product.shape), atol=1e-11, rtol=0)
        assert_array_equal(self.edges[:, :7, 48], -self.edges[:, 7:, 48])
        assert_allclose(self.edges[:, :7, 49:], self.edges[:, 7:, 49:], atol=1e-11, rtol=0)

    def test_zero_head_exact_map(self):
        for view in ("full", "no_orientation"):
            request = self.episode.request(8, "A", view)
            reference = self.physics.condition(request).system
            assert_array_equal(self.model.centers(request)[1], reference)

    def test_mask_routing_and_held_group(self):
        for view in VIEWS:
            req = Request.parse(self.episode.request(8, "A", view))
            if view not in ("full", "no_orientation"):
                assert_array_equal(self.model.centers(req)[1], self.backup.centers(req)[1])
            held = replace(req, support=req.support[2:], observations=req.observations[2:],
                           query=req.support[:2])
            center = self.model.centers(held)[1]
            req.observations[0].position[:] = 1e6
            assert_array_equal(center, self.model.centers(held)[1])
        req = Request.parse(self.episode.request(8, "A", "full"))
        for field in ("nominal_chain", "link_mass_kg", "link_com_body_m"):
            raw = dict(self.grid.robot)
            raw.pop(field)
            hidden = replace(req, robot=Robot.from_public(raw))
            assert_array_equal(self.model.centers(hidden)[1], self.backup.centers(hidden)[1])
