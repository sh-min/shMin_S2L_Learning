"""Unit checks for update-boundary restarts and seeded row replay. No optimizer updates."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest
import torch
from .fit_restart import save_restart, restart, append_epoch, write_atomic
from .pinch_fit import TrainRows
from .pinch import ROOT
from .pinch_teacher import RUN


class TestRestart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "restart.pt"
        self.opts = dict(size=15, source="mock", run=dict(epochs=4))
        self.net = torch.nn.Linear(2, 1)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=0.003)
        self.row = dict(epoch=1, score=0.2)

    def save(self, at_end=False):
        save_restart(
            self.path,
            self.opts,
            self.net,
            self.opt,
            1,
            15 if at_end else 9,
            Counter(samples=8),
            1,
            2.25,
            at_end,
        )

    def restore(self):
        return restart(self.path, self.opts, self.net, self.opt)

    def test_rng_optimizer_and_weights(self):
        weights = self.net.weight.detach().clone()
        self.opt.state[self.net.weight] = dict(
            step=torch.tensor(5.0),
            exp_avg=torch.ones_like(weights),
            exp_avg_sq=torch.ones_like(weights),
        )
        self.save()
        next_draw = torch.rand(4)
        self.net.reset_parameters()
        self.opt.state.clear()
        epoch, offset, state, step, seconds, best = self.restore()
        self.assertEqual(
            (epoch, offset, state["samples"], step, seconds, best),
            (1, 9, 8, 1, 2.25, -float("inf")),
        )
        torch.testing.assert_close(next_draw, torch.rand(4))
        torch.testing.assert_close(self.net.weight, weights)
        self.assertEqual(self.opt.state[self.net.weight]["step"].item(), 5.0)

    def test_refuse_new_hyperparameters_or_bad_log(self):
        self.save()
        with self.assertRaises(ValueError):
            restart(self.path, dict(self.opts, size=17), self.net, self.opt)
        append_epoch(self.path.with_name("mixed.jsonl"), self.row)
        with self.assertRaises(ValueError):
            self.restore()

    def test_epoch_commit(self):
        self.save(True)
        self.assertEqual(self.restore()[0], 1)
        append_epoch(self.path.with_name("mixed.jsonl"), self.row)
        for name in ("mixed.pt", "mixed.best.pt"):
            obj = dict(metrics=self.row, options=self.opts["run"], source=self.opts["source"])
            write_atomic(self.path.with_name(name), lambda stream: torch.save(obj, stream))
        self.assertEqual(self.restore(), (2, 0, Counter(), 0, 0.0, 0.2))

    def test_training_row_cursor(self):
        src = ROOT / "runs/arctic_study/transfer/fit.best.pt"
        if not src.is_file() or not (RUN / "enriched/arctic_train.jsonl").exists():
            self.skipTest("Prepared mixed training data unavailable")
        ck = torch.load(src, weights_only=True, map_location="cpu")
        splits = {"hot3d": ck["options"]["source_hot3d"]["config"]["split"], "arctic": ck["split"]}
        train = TrainRows(RUN / "enriched", ["hot3d", "arctic"], splits, False, True)
        g = train.items(4)
        for _ in range(8):
            next(g)
        cursor = train.offset

        def identity(v):
            q, labels = v
            return q["meta"], q["profile"], q["gripper"]["sum_cap_n"], labels

        expected = [identity(next(g)) for _ in range(3)]
        g.close()
        replay = train.items(4, cursor)
        self.assertEqual(expected, [identity(next(replay)) for _ in range(3)])
        replay.close()

    def test_point_history_and_resume(self):
        self.save(True)
        point = dict(epoch=1, metrics=dict(score=0.42), options=self.opts["run"])
        append_epoch(self.path.with_name("fit.jsonl"), point)
        for suffix in ("fit.pt", "fit.best.pt"):
            ck = dict(point, source=self.opts["source"])
            write_atomic(self.path.with_name(suffix), lambda f: torch.save(ck, f))
        self.assertEqual(
            restart(self.path, self.opts, self.net, self.opt, kind="fit"),
            (2, 0, Counter(), 0, 0.0, 0.42),
        )
        with self.assertRaises(ValueError):
            restart(self.path, self.opts, self.net, self.opt, kind="wrong")

    def test_point_cursor_and_labels(self):
        from .experiment import labeled
        from .one_hand import STUDY, header
        from types import SimpleNamespace

        path = STUDY / "single_labels"
        if not (path / "val.jsonl").exists():
            self.skipTest("No prepared labels")
        opts = SimpleNamespace(labels=path, data=ROOT / "processed/hot3d", **header(path)["split"])
        it = labeled(opts, "val", 3)
        for _ in range(4):
            next(it)
        query, groups = next(it)
        it.close()
        saved = labeled(opts, "val", 3, offset=4)
        q, t = next(saved)
        saved.close()
        self.assertEqual(q["meta"], query["meta"])
        self.assertEqual(q["profile"], query["profile"])
        self.assertEqual(t, groups)
        with self.assertRaises(ValueError):
            next(labeled(opts, "val", 3, offset=-1))


if __name__ == "__main__":
    unittest.main()
