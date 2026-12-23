"""Safety checks on the training-only replacement and the fixed selection protocol."""

from copy import deepcopy
import unittest
import numpy as np
from . import refine_teacher as rt
from .conditional_model import Population
from .sample_rescore import shortlist


class ControlledSearch(unittest.TestCase):
    def test_distinct_allowed_replacements(self):
        rng = np.random.default_rng(3)
        p = rng.normal(size=(64, 3)) * 0.05
        ids = [1, 3, 5, 7]
        dist = rng.random((4, len(p)))
        allowed = [np.arange(i, len(p), 3) for i in range(4)]
        for j in range(4):
            for step in range(2):
                z = rt.candidates(rng, allowed, p, ids, j, dist, step)
                self.assertEqual(len(z), 7)
                self.assertEqual(len(set(z)), len(z))
                self.assertTrue(set(z) <= set(allowed[j]) - set(ids))
        self.assertEqual(rt.candidates(rng, [np.array([1, 3, 5, 7])], p, ids, 0, dist, 0), [])

    def test_provenance(self):
        with self.assertRaises(ValueError):
            rt.load_targets(type("Bad", (), {"ds": "val"})())

    def test_near_slots_use_no_truth(self):
        paths = [
            dict(
                draw=i,
                anchors=[40, 41, i],
                max_distance_mm=50 if i < 10 else 10,
                predicted_utility=-i,
                distance=0.0,
                rho=1e6 * i,
            )
            for i in range(12)
        ]
        self.assertEqual(shortlist(paths, 0), list(range(8)))
        self.assertEqual(shortlist(paths, 2), [10, 11, 0, 1, 2, 3, 4, 5])
        for c in paths:
            c.pop("rho")
        self.assertEqual(shortlist(paths, 2), [10, 11, 0, 1, 2, 3, 4, 5])

    @unittest.skipUnless(
        (rt.OUT / "train/manifest.json").is_file(), "Local conditional dataset required"
    )
    def test_replacement(self):
        training = Population("train")
        for p in ("PPP", "PPPP"):
            i = next(i for i, (_, name) in enumerate(training.index) if p == name)
            case, x, old = training.item(i)
            original = deepcopy(old)
            candidate = rt.solve(x, training.task, old)
            self.assertEqual(old, original)
            self.assertEqual(candidate, rt.solve(x, training.task, old))
            row = dict(i=i, case=case, part=x["part"], baseline=old, **candidate)
            rt.validate(row, i, case, x, old, training.task, True)
            corrupt = deepcopy(row)
            corrupt["target"][0]["rho"] += 1
            with self.assertRaises(ValueError):
                rt.validate(corrupt, i, case, x, old, training.task, True)
            corrupt = deepcopy(row)
            corrupt["target"][0]["anchors"][0] = corrupt["target"][0]["anchors"][1]
            with self.assertRaises(ValueError):
                rt.validate(corrupt, i, case, x, old, training.task, False)


if __name__ == "__main__":
    unittest.main()
