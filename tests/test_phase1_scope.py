import unittest
from unittest.mock import patch

import numpy as np

from src.model_competition.selection import Candidate, Monitor, retain
from src.model_competition.metrics import COORDINATES
from src.model_competition.validation import public_request
from test_neural import fixture


class PhaseOneTests(unittest.TestCase):
    def test_only_one_public_request(self):
        ep, *_ = fixture()
        req, = public_request(ep, "full", "fixture", (512,))
        self.assertEqual(len(req.support), 512)
        self.assertEqual(len(req.observations), 512)

    def test_single_budget_selection_and_patience(self):
        def panel(n):
            return dict(ids=np.arange(n), models=np.repeat(np.arange(53), n//53),
                        core=np.ones((n,1,len(COORDINATES))))
        m = Monitor(phase1=True)
        small, full = panel(424), panel(2120)
        for epoch in range(1, 21):
            if m.observe(epoch, [small]):
                m.complete(Candidate(str(epoch), epoch, [full]))
        self.assertTrue(m.stopped)
        self.assertEqual(m.decision["keep"], ["5"])
        self.assertEqual(m.review(), [4, 6])
        self.assertEqual(len(m.decision["scores"]["5"]), 14)
        with self.assertRaises(ValueError):
            retain(m.history)
        with self.assertRaises(ValueError):
            Monitor().observe(1, [small])
