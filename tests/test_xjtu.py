import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.xjtu import study as x
from rul.config import Config


class TransferStudy(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(811)
        self.data = {u: rng.normal(size=(46, 14)) for u in x.LENGTHS}

    def test_split_and_causal_windows(self):
        x.verify()
        test = []
        for fold in range(1, 4):
            a, b, c = x.split(fold)
            self.assertEqual(
                [len(a), len(b), len(c), len(set(a + b + c))], [8, 2, 5, 15]
            )
            test.extend(c)
        self.assertEqual(sorted(test), sorted(x.LENGTHS))
        before = x.windows(self.data, 1)
        self.data["Bearing1_1"][-1] += 100
        after = x.windows(self.data, 1)
        self.assertTrue(torch.equal(before[0][0], after[0][0]))
        self.assertTrue(torch.equal(before[2][0][0], after[2][0][0]))
        self.assertEqual(after[2][1][:17].tolist(), list(range(16, -1, -1)))

    def test_scores_and_decision(self):
        self.assertEqual(
            x.metrics(np.array([10, 21, 90]), np.array([0, 10, 11]))[0], 50
        )
        grid = np.ones((5, 15, len(x.ARMS), 5)) * 4
        grid[:, :, 1, 0] = 2
        self.assertTrue(x.summarize(grid)["passed"])
        grid[:, :, 1, 1] = 12
        self.assertFalse(x.summarize(grid)["passed"])
        with self.assertRaises(ValueError):
            x.summarize(grid[:-1])

    def test_one_sided(self):
        c = Config(**json.loads((x.HERE / "config.json").read_text()))
        y = torch.tensor([0.0, 10 / 130, 11 / 130])
        z = y + torch.tensor([-0.1, 0.2, 0.2])
        self.assertAlmostEqual(x.terminal_loss(c, z, y).item(), 0.04 / 3)
        net = x.model(c, "risk")
        self.assertEqual(sum(p.numel() for p in net.parameters()), 5765)
        t = torch.randn(5, 30, 14)
        net.eval()
        original = x.Student(c).eval()
        original.load_state_dict(net.state_dict())
        torch.testing.assert_close(net(t)[0], original(t)[0])

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            x.discover(Path(d))

    @patch.dict("os.environ", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    def test_all_folds_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)

            def fake(root, rawdir):
                x.save(rawdir / "inputs.json", {"synthetic": True})
                return self.data

            def quick(**kw):
                return Config(**{**kw, "epochs": 1, "teacher_epochs": 1})

            with patch.object(x, "extract", fake), patch.object(x, "Config", quick):
                r = x.run(out, out, "cpu")
                self.assertEqual(set(r["means"]), set(x.ARMS))
                self.assertEqual(
                    len((out / "predictions.csv").read_text().splitlines()), 1276
                )
                with patch.object(x, "cell", side_effect=AssertionError):
                    self.assertEqual(x.run(out, out, "cpu"), r)
                row = json.loads((out / "1-501.json").read_text())
                self.assertEqual(
                    row["selected"]["tuned"],
                    min(["risk", "a1", "a2"], key=lambda m: min(row["validation"][m])),
                )
                row["key"][1] = 3
                x.save(out / "1-501.json", row)
                with self.assertRaises(ValueError):
                    x.run(out, out, "cpu")

    def test_kaggle_mount_and_download(self):
        import sys
        from unittest.mock import Mock

        handle = "mohitshrama/xjtu-sy-bearing-dataset-22"
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(sys.modules, {"kagglehub": Mock()}) as modules,
        ):
            inputs = Path(d)
            download = modules["kagglehub"].dataset_download
            download.return_value = str(inputs)
            self.assertEqual(x.kaggle_root(inputs), inputs)
            download.assert_called_once_with(handle)
            download.side_effect = OSError("offline")
            with self.assertRaisesRegex(RuntimeError, "Add Input"):
                x.kaggle_root(inputs)
            for mount in [inputs / handle.split("/")[1], inputs / "datasets" / handle]:
                mount.mkdir(parents=True)
                self.assertEqual(x.kaggle_root(inputs), mount)
            self.assertEqual(download.call_count, 2)

    def test_reference(self):
        ref = json.loads((x.HERE / "mirror.json").read_text())["bearings"]
        self.assertEqual({k: v["records"] for k, v in ref.items()}, x.LENGTHS)
        self.assertEqual(sum(x.LENGTHS.values()), 9216)
        tokens = [x.digest(b"first"), x.digest(b"second")]
        expected = {"records": 2, "sha256": x.digest("".join(tokens).encode())}
        x.verify_bearing("example", tokens, expected)
        for bad in [tokens[:1], tokens[::-1], [tokens[0], x.digest(b"changed")]]:
            with self.assertRaisesRegex(ValueError, "reference"):
                x.verify_bearing("example", bad, expected)
