"""Verify constrained training data operations on toy and real HOT3D examples."""

from copy import deepcopy
import json
import unittest
import numpy as np
from .region_teacher import (
    SOURCE,
    LIMITS,
    nearest_unique,
    euclidean,
    distances,
    solve,
    replace,
    verify_job,
    read_case,
)
from .decoding import geometry


class RegionTeacherTests(unittest.TestCase):
    def test_overlap(self):
        d = np.array([[0, 1, 2, 3], [0, 4, 6, 2], [3, 2, 4, 0]])
        self.assertEqual(nearest_unique([np.array(c) for c in [[0, 1], [0], [0, 3]]], d), [1, 0, 3])
        self.assertIsNone(nearest_unique([np.array(c) for c in [[0], [1], [0, 1]]], d))

    def test_unmodified_source(self):
        source = dict(
            candidates=[
                dict(
                    part=[0, 1, 2],
                    tuples=[
                        dict(anchors=[0, 1, 2], rho=None, feasible=False),
                        dict(anchors=[3, 4, 5], rho=1.0, feasible=True),
                    ],
                )
            ]
        )
        old = deepcopy(source)
        change = dict(group=0, k=1, anchors=[3, 9, 5], rho=1.4)
        edited = replace(source, [change])
        self.assertEqual(source, old)
        self.assertEqual(edited["candidates"][0]["tuples"][1]["rho"], 1.4)
        for bad in [dict(change, k=0), dict(change, rho=0.8), dict(change, anchors=[0, 1, 2])]:
            with self.assertRaises(ValueError):
                replace(source, [bad])

    @unittest.skipUnless((SOURCE / "train.jsonl").is_file(), "Local mixture unavailable")
    def test_geometry_and_replay(self):
        with (SOURCE / "train.jsonl").open() as f:
            cfg = json.loads(next(f))
            rows = [json.loads(next(f)) for _ in range(2)]
        for i, row in enumerate(rows):
            q = read_case(row, cfg)
            mm = euclidean(q)
            for g in row["candidates"][:2]:
                d = distances(mm, g["part"], row["profile"])
                paths = [dict(anchors=r["anchors"], part=g["part"]) for r in g["tuples"]]
                geometry(q, paths)
                for z in paths:
                    m = d[np.arange(len(z["anchors"])), z["anchors"]].max()
                    self.assertAlmostEqual(m, z["max_distance_mm"], delta=1e-4)
            changes = solve((i, row, cfg))
            self.assertEqual(solve((i, row, cfg)), changes)
            stats = verify_job((i, row, changes, cfg))
            for limit in LIMITS:
                self.assertGreaterEqual(stats[f"{limit}_new_best"], stats[f"{limit}_old_best"])
                self.assertGreaterEqual(
                    stats[f"{limit}_new_near_best"], stats[f"{limit}_old_near_best"]
                )
            copy = deepcopy(changes)
            copy["meta"]["participant"] = "changed"
            with self.assertRaises(ValueError):
                verify_job((i, row, copy, cfg))
            if changes["changes"]["10"]:
                corrupt = deepcopy(changes)
                corrupt["changes"]["10"][0]["rho"] += 0.01
                with self.assertRaises(ValueError):
                    verify_job((i, row, corrupt, cfg))


if __name__ == "__main__":
    unittest.main()
