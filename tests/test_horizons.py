import unittest

import numpy as np
import pandas as pd
import torch

from experiments.horizons import trial as t


class Horizons(unittest.TestCase):
    def test_confirm(self):
        for step in (1, 6):
            a = np.r_[np.ones(step), 0, np.ones(step + 1)]
            for event in [True, False]:
                hits = t.first(a if event else 1 - a, np.array([0.5]), step + 1, event)
                self.assertEqual(hits[0], len(a) - 1)
        f = pd.DataFrame({"bearing": ["a", "b"], "raw_rul": [0, 0], "rul": [0, 0]})
        for _, leads in t.replay(f, np.array([10]), 2):
            self.assertEqual(leads[0], -1)

    def test_threshold(self):
        f = pd.DataFrame(
            {
                "bearing": ["a"] * 3 + ["b"] * 3,
                "raw_rul": [30, 20, 0] * 2,
                "p20": [0.2, 0.75, 0.9] * 2,
            }
        )
        self.assertEqual(t.choose(f, 1), 0.75)
        self.assertEqual(t.choose(f, 2), 0.2)

    def test_consistency(self):
        np.testing.assert_array_equal(
            t.lag(np.array(list("aaaabbb")), 2), [0, 1, 0, 1, 4, 5, 4]
        )
        z = torch.randn(12, 4, requires_grad=True)
        p = t.logits(z).sigmoid()
        self.assertTrue((p.diff(dim=1) >= 0).all())
        valid = torch.tensor([True, False])
        loss = t.penalty(p[:2] * 0, p[:2], valid)
        self.assertAlmostEqual(loss.item(), p[0].square().mean().item())
        loss.backward()
        self.assertGreater(z.grad[0].abs().sum().item(), 0)
        self.assertEqual(z.grad[1].abs().sum().item(), 0)

    def test_baseline(self):
        t.verify()
        torch.set_num_threads(1)
        rng = np.random.default_rng(2)
        data = {u: rng.normal(size=(60, 14)) for u in t.st.LENGTHS}
        views = t.rerun.prepare(data, 1)
        c = t.config(501, "cpu", 2)
        pred, _, _ = t.rerun.train(c, views, "relative_balance")
        train, val, test = t.parts(data, 1, 1)
        net, _ = t.fit(c, train, val, "cnn", 1)
        np.testing.assert_array_equal(
            t.forecast(net, test, c).rul, pred["relative_balance"]
        )
