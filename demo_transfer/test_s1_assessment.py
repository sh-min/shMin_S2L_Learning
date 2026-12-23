"""Checks for the S1 evaluation archive. Run the static tests without MuJoCo."""

import unittest
from collections import defaultdict
from itertools import product

from .s1_assessment import (
    AXES,
    METHODS,
    MODES,
    POLS,
    RADII,
    ROOTS,
    SEEDS,
    SURFACES,
    aggregate_forces,
    build,
    loadcsv,
    read,
    read_trials,
    verify_path,
)
from .s1_near_force import (
    METHODS2,
    OUT,
    audit,
    fingerprint,
    pool_choice,
    repeats,
)


@unittest.skipUnless(
    any((folder / "metrics.csv").is_file() for folder in ROOTS),
    "Requires saved S1 evaluation metrics",
)
class StaticArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = build(force=False)

    def test_starting_points(self):
        self.assertEqual(
            self.d["teachers"], {"base": 22899, "total": 48989, "beam": 5054, "extra": 21036}
        )
        self.assertEqual(
            {k: v["selected"] for k, v in self.d["validation"].items()},
            {"10": "margin", "30": "margin"},
        )
        for r, m in product(RADII, METHODS):
            part = [v for v in self.d["epochs"] if v["radius"] == r and v["method"] == m]
            self.assertEqual(sorted(v["seed"] for v in part), list(SEEDS))
            self.assertTrue(
                all((v["epoch"] == 0 if m == "before" else 1 <= v["epoch"] <= 6) for v in part)
            )

    def test_rating_partitions(self):
        for r, m, s, rule in product(RADII, METHODS, SURFACES, MODES):
            st = self.d["static"]
            a = st[r, m, s, rule, "all", "all"]
            rows = [st[r, m, s, rule, k, p] for k, p in product(("top", "leg"), ("PPP", "PPPP"))]
            self.assertEqual([x["n"] for x in rows], [33, 31, 21, 21])
            for f in ("n", "up", "down", "tie"):
                self.assertEqual(sum(x[f] for x in rows), a[f])
            for f in (
                "rho",
                "max_mm",
                "support",
                "near",
                "joint_rho",
                "gravity_rho",
                "gravity_support",
            ):
                self.assertAlmostEqual(sum(x[f] * x["n"] for x in rows) / 106, a[f], places=8)
            self.assertLessEqual(a["joint_rho"], a["rho"] + 1e-9)
            self.assertLessEqual(a["near"], a["support"] + 1e-9)

    def test_selection_bounded_by_oracle(self):
        g = defaultdict(list)
        for q in self.d["distances"]:
            g[q["surface"], q["radius"], q["method"]].append(q)
            self.assertLessEqual(q["rho_zero_if_missing"], q["rho_allow_fallback"] + 1e-8)
            self.assertLessEqual(q["rho_allow_fallback"], q["rho_unconstrained"] + 1e-8)
            self.assertEqual(q["denominator"], 318)
        for v in g.values():
            for k in ("max_distance_mm", "eligible", "rho_zero_if_missing"):
                self.assertEqual([z[k] for z in v], sorted(z[k] for z in v))

    def test_two_model_split_uses_probabilities_only(self):
        for k in (4, 8):
            streams = {
                "rho10_s3_lp": {"checked": list(range(k))},
                "margin10_s3_lp": {"checked": list(range(20, 20 + k))},
            }
            self.assertEqual(
                pool_choice(streams, "half", 10, 3, k),
                list(range(k // 2)) + list(range(20, 20 + k // 2)),
            )
            with self.assertRaises(ValueError):
                pool_choice(streams, "half", 10, 3, 6)


@unittest.skipUnless(
    all((f / "force/summary.json").exists() for f in ROOTS), "Waiting for force trials"
)
class DynamicArchive(unittest.TestCase):
    def test_trials(self):
        records = aggregate_forces(*(read_trials(root) for root in ROOTS))
        for r, m, pol in product(RADII, METHODS, POLS):

            def group(k, p="all", r=r, m=m, pol=pol):
                return records[r, m, k, p, pol]

            self.assertEqual(group("leg")["trials"], 756)
            self.assertEqual(group("top")["trials"], 1152)
            fields = ["passed", "near_passed", "all_six", "gained", "lost", *AXES]
            for f in fields:
                self.assertEqual(group("all")[f], group("leg")[f] + group("top")[f])
                self.assertEqual(group("all")[f], group("all", "PPP")[f] + group("all", "PPPP")[f])
            self.assertLessEqual(group("all")["near_passed"], group("all")["passed"])


@unittest.skipUnless((OUT / "summary.json").exists(), "Local-first replay pending")
class LocalFirst(unittest.TestCase):
    def test_pack(self):
        cfg, items, links = audit()
        expected = len(RADII) * len(SEEDS) * len(METHODS2) * 106
        self.assertEqual(len(links), expected)
        self.assertEqual(len(repeats(items)), 4)
        self.assertEqual(cfg["new"], sum(not v["from_models"] for v in items.values()))
        one = next(iter(items.values()))
        obs = one["obs"]
        selected = obs["results"]["near_lp"]["selected"]
        self.assertNotEqual(
            fingerprint(obs, dict(selected, groups=list(reversed(selected["groups"])))), one["uid"]
        )

    def test_replay(self):
        specs = read(OUT / "summary.json")
        index = read(OUT / "trials.json")
        verify_path(OUT / "trials.jsonl", index["sha256"])
        rows = list(loadcsv(OUT / "observations.csv", specs["detail"]))
        self.assertEqual(len(rows), len(RADII) * len(SEEDS) * len(METHODS2) * 106 * len(POLS))
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in AXES), int(r["passed"]))
            self.assertEqual(int(r["passed_near"]), int(r["passed"]) if r["eligible"] == "True" else 0)


if __name__ == "__main__":
    unittest.main()
