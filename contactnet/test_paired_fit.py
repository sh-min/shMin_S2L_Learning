import io, random
from unittest import TestCase
import numpy as np
import torch
from .paired_fit import alternate, options, snapshot_state, load_state


class PairedFitChecks(TestCase):
    def test_private_streams_and_logs(self):
        def frames(n):
            print("arm", n)
            for _ in range(n):
                yield random.random(), float(np.random.rand()), float(torch.rand(()))

        d = torch.device("cpu")
        initial = snapshot_state(d)
        expected = list(frames(5))
        load_state(initial, d)
        a, b = io.StringIO(), io.StringIO()
        actual = list(alternate({"short": (frames(3), a), "long": (frames(5), b)}, d))
        self.assertEqual([z for name, z in actual if name == "short"], expected[:3])
        self.assertEqual([z for name, z in actual if name == "long"], expected)
        self.assertEqual([k for k, _ in actual], ["short", "long"] * 3 + ["long", "long"])
        self.assertEqual(a.getvalue(), "arm 3\n")
        self.assertEqual(b.getvalue(), "arm 5\n")
        self.assertEqual(list(frames(5)), expected)
        load_state(initial, d)

    def test_shared_options(self):
        cases = options(
            [
                "--case",
                "a",
                "x",
                "--case",
                "b",
                "y",
                "--",
                "--init",
                "initial.pt",
                "--epochs",
                "3",
                "--seed",
                "37",
                "--round-axes",
                "--closure",
                "--relational",
                "--lookahead",
                "--save-every",
                "100",
                "--device",
                "cpu",
                "--val-people",
                "P0009",
            ]
        )
        self.assertEqual(len(cases), 2)
        self.assertEqual([str(c.labels) for c in cases], ["a", "b"])
        self.assertEqual([str(c.out) for c in cases], ["x", "y"])
        self.assertEqual([c.seed for c in cases], [37, 37])
        self.assertTrue(all(c.round_axes and c.epochs == 3 for c in cases))
