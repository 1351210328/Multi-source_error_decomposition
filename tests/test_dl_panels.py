import unittest
from types import SimpleNamespace
import numpy as np

from src.model_competition.panels import FitScope, panels, partition
from src.model_competition.prepare_neural import fit_inputs
from src.models.ger_v0.data import ROOT, Record, ROLE, json_read


class Panels(unittest.TestCase):
    def test_frozen_membership(self):
        catalog = {"Train": [], "Validation": []}
        for model in json_read(ROOT / "configs/split_manifest_v531.json")["models"]:
            signature = model["signature"]
            for name, slots in model["installations_by_role"].items():
                if name not in ROLE:
                    continue
                for number in slots:
                    role = ROLE[name]
                    catalog[role].append(Record(f"{signature}.{number}", model["model"],
                                                role, signature, {}))
        data = SimpleNamespace(records=catalog.__getitem__)
        train, monitor = panels(data)
        self.assertEqual((len(train), len(monitor)), (848, 424))
        reduced, same_monitor = panels(data, pilot=True)
        self.assertEqual(reduced, [r for i, r in enumerate(train) if i % 16 < 4])
        self.assertEqual(monitor, same_monitor)
        self.assertEqual([len(partition(reduced, i)[1]) for i in range(3)], [71, 71, 70])
        held = []
        for i in range(3):
            fit, test = partition(train, i)
            held.extend(test)
            with self.assertRaises(ValueError):
                FitScope(data, fit).grid(test[0])
        self.assertCountEqual(held, train)
        with self.assertRaises(ValueError):
            partition(monitor, 0)
        catalog["Train"].reverse()
        self.assertEqual(panels(data), (train, monitor))

    def test_true_field_fit(self):
        rng = np.random.default_rng(1)
        grid = SimpleNamespace(q=rng.normal(size=(80, 6)),
                               robot={"joint_limits_rad":{"value":[[-3, 3]]*6}},
                               feature_rows=lambda view: rng.normal(size=(80, 10)))
        scope = SimpleNamespace(train=range(3), grid=lambda _:grid,
                                train_labels=lambda _: (rng.normal(size=(80, 2, 12)),
                                                        rng.normal(size=(80, 3, 6))))
        bundle, scales, kernels, cuts = fit_inputs(scope)
        self.assertEqual(bundle.visible_kernel.eta, .3)
        self.assertTrue(all(k["eta_fixed"] and k["eta"] == .3 for k in kernels.values()))
        self.assertEqual(kernels["hidden"]["installations"], 3)
        self.assertTrue(np.all(scales["G"] > 0))
        self.assertLess(*cuts["visible"])
