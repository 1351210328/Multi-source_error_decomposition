"""Packed and serial paths must agree on centers, diagnostics and parameter gradients."""
from copy import deepcopy
import unittest

import numpy as np
from numpy.testing import assert_allclose
import torch

from src.models.ger_neural import NeuralCenter
from src.models.ger_neural.batched import packed_loss, packed_prefixes
from src.models.ger_neural.inputs import Inputs
from src.models.ger_v0.public import BUDGETS
from tests.test_neural import fixture


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.episode, cls.base, _, cls.scales = fixture()
        cls.data = Inputs.fold(cls.episode, cls.episode.support, "full", cls.scales["Y"])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    def setUp(self):
        torch.manual_seed(43)
        self.labels = torch.randn(len(self.episode.query), 12)

    def network(self, kind, **kwargs):
        return NeuralCenter(kind, self.base, self.scales, kwargs)

    def test_uneven_buckets_gradients_and_latent_moments(self):
        for kind, variant in (("B", None), ("B", "B2"), ("B", "B7"),
                              ("E", None), ("E", "E4"), ("F", None), ("F", "F2"), ("F", "F4")):
            with self.subTest(kind=kind, variant=variant):
                serial = self.network(kind, ablation=variant, packed=False)
                grouped = deepcopy(serial)
                grouped.config["packed"] = True
                args = (self.episode, self.episode.support, "full", self.labels.numpy()*serial.ge_scale, 3)
                expected = serial.loss_fold(*args)
                expected["loss"].backward()
                actual = grouped.loss_fold(*args)
                actual["loss"].backward()
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                for a, b in zip(serial.parameters(), grouped.parameters(), strict=True):
                    torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=2e-5)

    def test_eval_prefixes_and_masked_suffix(self):
        for kind in "BEF":
            model = self.network(kind, packed=True).eval()
            serial = deepcopy(model)
            serial.config["packed"] = False
            with torch.inference_mode():
                encoded = model._encode(self.data)
                args = (self.episode, self.episode.support, "full")
                packed = model.prefix_centers(*args, with_factor=True)
                expected = serial.prefix_centers(*args, with_factor=True)
                for n in BUDGETS:
                    s, q, factor = packed[n]
                    assert_allclose(s, expected[n][0], atol=2e-6)
                    assert_allclose(q, expected[n][1], atol=2e-6)
                    if kind == "F":
                        assert_allclose(factor, expected[n][2], atol=2e-6)
                encoded[1][8:] += 1.e3
                changed = packed_prefixes(model, encoded)
                for x, y in zip(changed[8], packed[8][:2], strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_dropout_recomputation_preserves_rng(self):
        for kind in "EF":
            regular = self.network(kind, dropout=.1)
            checkpointed = deepcopy(regular)
            checkpointed.config["prefix_checkpoint"] = True
            states = []
            for model in (regular, checkpointed):
                torch.manual_seed(17)
                output = packed_loss(model, model._encode(self.data), self.labels, 3)
                output["loss"].backward()
                states.append(torch.get_rng_state())
            torch.testing.assert_close(*states, atol=0, rtol=0)
            for a, b in zip(regular.parameters(), checkpointed.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)
