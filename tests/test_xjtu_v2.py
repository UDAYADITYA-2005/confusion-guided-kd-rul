import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.xjtu import rerun as r
from experiments.xjtu import study as v


class RerunTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(23)
        self.data = {u: rng.normal(size=(50, 14)) for u in v.LENGTHS}

    def test_causal(self):
        r.verify()
        before = r.prepare(self.data, 1)[1]
        self.data["Bearing1_1"][30:] += 100
        after = r.prepare(self.data, 1)[1]
        torch.testing.assert_close(before[0][0], after[0][0])
        torch.testing.assert_close(before[2][0][0], after[2][0][0])
        self.assertFalse(torch.equal(before[2][0][1], after[2][0][1]))

    def test_target_and_stage(self):
        y = np.array([0, 10, 11, 130, 2500])
        for mode in ["log", "linear", "capped_log"]:
            np.testing.assert_allclose(
                r.decode(r.encode(y, mode), mode),
                y if mode == "log" else y.clip(max=130),
            )
        for i in (1, 2, 3):
            ys = np.concatenate([np.arange(v.LENGTHS[k] - 29) for k in v.split(i)[0]])
            w = r.weights(ys)
            self.assertEqual((ys <= 10).sum(), 88)
            self.assertAlmostEqual(w.mean(), 1)
            self.assertAlmostEqual(w[ys <= 10].sum() / w.sum(), 0.2)
        p = np.array([15, 15, 200])
        row = r.scores(p, (None, np.array([5, 4, 200]), np.array(["x"] * 3)))[0]
        self.assertAlmostEqual(row[0], 50)
        self.assertAlmostEqual(row[1], 221 / 3)
        self.assertAlmostEqual(row[-1], 221 / 3)

    def test_validation_only(self):
        hist = [[90, 40, 8], [45, 41, 7], [0, 42, 1]]
        self.assertEqual(r.choose(hist), 0)
        self.assertEqual(r.choose(hist, True), 1)
        parts = r.prepare(self.data, 1)
        cfg = json.loads((v.HERE / "config.json").read_text())
        c = v.Config(**{**cfg, "epochs": 2, "seed": 501})
        net, h, _ = v.fit(c, "candidate", *parts[0][:2], None)
        pred, logs, _ = r.train(c, parts, "original")
        np.testing.assert_allclose(
            pred["original"], v.predict(net, parts[0][2][0], c), atol=1e-4
        )
        np.testing.assert_allclose(h, np.array(logs)[:, 1], atol=1e-4)

    def test_bootstrap(self):
        g = np.ones((5, 15, len(r.ARMS), 5)) * 5
        g[:, :, 1:8:2, 0] = 3
        with tempfile.TemporaryDirectory() as d:
            _, effects, passed = r.summarize(g, Path(d))
            self.assertTrue(passed)
            e = effects[effects.comparison == "relative average effect"].iloc[0]
            self.assertAlmostEqual(e.change, -2)
            self.assertAlmostEqual(e.high95, -2)
            with self.assertRaises(ValueError):
                r.summarize(g[:3], Path(d))
