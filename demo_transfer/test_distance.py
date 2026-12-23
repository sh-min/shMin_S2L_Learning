"""Check the contact mask and prevent implicit extra LP queries."""

import itertools
import unittest
import numpy as np
from .distance_beam import pick, available, choices, regions


class Distance(unittest.TestCase):
    def test_completions_exhaustive(self):
        rng = np.random.default_rng(13)
        for k in (3, 4):
            for _ in range(100):
                sites = [set(np.where(rng.random(6) < 0.33)[0]) for _ in range(k)]
                paths = [p for p in itertools.product(*sites) if len(set(p)) == k]
                for j in range(k):
                    prefixes = {p[:j] for p in itertools.product(*sites[:j]) if len(set(p)) == j}
                    for prefix in prefixes:
                        self.assertEqual(
                            available(sites, prefix), {p[j] for p in paths if p[:j] == prefix}
                        )

    def test_budget_and_trade(self):
        free = [
            dict(anchors=[0, 1, i], max_distance_mm=12, rho=s)
            for i, s in enumerate((2, 0.4, 1.0, None), 2)
        ]
        near = [
            dict(anchors=[1, 2, i], max_distance_mm=10, rho=s)
            for i, s in enumerate((0.3, 1.6, 4.0), 3)
        ]
        c = choices(free, near, 2)
        self.assertEqual(len(c), 4)
        self.assertEqual(pick(c, 1.0)["rho"], 2.0)
        self.assertEqual(pick(c, 0.8)["rho"], 1.6)
        self.assertEqual(pick(c, 0.9)["rho"], 2.0)
        self.assertNotIn(near[-1], c)
        self.assertEqual(choices(free, [free[0]], 2), free)
        self.assertEqual(pick([free[-1]], 0.0)["rho"], None)
        with self.assertRaises(ValueError):
            choices(free, [], 5)

    def test_nearest_contact_per_group(self):
        q = dict(
            surf=dict(
                points=np.array([[0.0, 0, 0], [0.05, 0, 0], [0.09, 0, 0], [0.16, 0, 0]]), radius=0.2
            ),
            slot=[0, 0, 1],
            x=np.array([[0.0, 0, 0], [0.09, 0, 0], [0.17, 0, 0]]),
        )
        self.assertEqual(
            regions(q, [0, 1], np.array([[1, 0, 1, 1], [0, 1, 1, 1]], bool)), [{0, 2}, {3}]
        )


if __name__ == "__main__":
    unittest.main()
