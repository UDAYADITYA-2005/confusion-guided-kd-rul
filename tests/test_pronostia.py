import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.pronostia import validation as p


class Protocol(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(3)
        self.data = {u: rng.normal(size=(250, 14)) for u in p.UNITS}
        self.data["Bearing2_7"] = self.data["Bearing2_7"][:230]

    def test_causality(self):
        p.verify()
        self.assertEqual(sum(b["count"] for b in p.REF["bearings"].values()), 24889)
        for f in (1, 2, 3):
            tr, va, te = p.split(f)
            self.assertEqual(len(set(tr + va + te)), len(tr + va + te))
            self.assertEqual(len(va), 2)
            self.assertEqual(len(te), 7 if f != 3 else 3)
        a = p.parts(self.data, 2, True)
        self.data["Bearing2_7"][180:] += 100
        b = p.parts(self.data, 2, True)
        torch.testing.assert_close(a[0][0], b[0][0])
        torch.testing.assert_close(a[2][0][-51], b[2][0][-51])
        self.assertFalse(torch.equal(a[2][0][-50], b[2][0][-50]))
        np.testing.assert_array_equal(a[2][1][-51:], np.arange(50, -1, -1) / 6)
        self.assertEqual(a[2][0].shape[1:], (30, 14))
        m = p.minutes(np.arange(180)[:, None], False)
        np.testing.assert_allclose(m[::6, 0], np.arange(30) * 6 + 2.5)

    def test_ablated_term(self):
        net = p.v.model(p.v.Config(), "candidate").eval()
        x = torch.randn(4, 30, 14)
        y = torch.tensor([0.0, 10 / 130, 11 / 130, 1.0])
        w = torch.tensor(p.weight(y.numpy() * 130), dtype=torch.float32)
        net.regressor[-1].bias.data.fill_(1)
        pred = net(x)[0]
        delta = p.loss(net, x, y, w, True) - p.loss(net, x, y, w, False)
        torch.testing.assert_close(
            delta, ((pred - y).relu().square() * (y <= 10 / 130) * w).mean()
        )
        self.assertAlmostEqual(float(w[:2].sum() / 4), 0.2)

    def test_delimiters(self):
        for sep in [b",", b";"]:
            raw = (sep.join([b"1"] * 4 + [b"2", b"3"]) + b"\n") * 2560
            self.assertEqual(p.features(raw)[[0, 7]].tolist(), [2, 3])
            with self.assertRaises(ValueError):
                p.features(raw[:30])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "Test_set" / "Bearing1_3").mkdir(parents=True)
            with self.assertRaises(ValueError):
                p.discover(Path(d))

    def test_decisions(self):
        with tempfile.TemporaryDirectory() as d:
            g = np.ones((5, 17, 8, 8)) * 4
            self.assertIsNone(p.summarize(g, Path(d))[2]["penalty_pass"])
            g[:, :, 1, 0] = 1
            self.assertTrue(p.summarize(g, Path(d))[2]["penalty_pass"])
            g[:, :, 2, 0] = 1
            self.assertFalse(p.summarize(g, Path(d))[2]["penalty_pass"])
        a = p.metrics(np.array([10.0, 11.0]), np.array([10.0, 0.0]))
        self.assertEqual(a[0], 50)
        self.assertEqual(a[-2:], [0, 0])

    @patch.dict("os.environ", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)

            def mock(root, folder):
                p.v.save(folder / "inputs.json", {})
                return self.data

            config = p.v.Config
            with (
                patch.object(p, "extract", mock),
                patch.object(p.v, "Config", lambda **kw: config(**{**kw, "epochs": 1})),
            ):
                table, _, _ = p.run(out, out, "cpu")
                self.assertEqual(len(table), 8)
                with patch.object(p, "cell", side_effect=AssertionError):
                    self.assertTrue(table.equals(p.run(out, out, "cpu")[0]))
                rec = json.loads((out / "1-601.json").read_text())
                self.assertEqual(len(rec["validation"]), 11)
