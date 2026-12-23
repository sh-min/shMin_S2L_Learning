"""Read-only dataset, objective and target tests, never runs optimization."""

import unittest
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from .s1_data import (
    DATA,
    OUT,
    SPLITS,
    check_target,
    checked_training,
    fingerprint,
    ordered_map,
    rows,
    split_audit,
    training_job,
)
from .s1_fit import Case, evaluate, metrics, require_headroom, select, supervised_groups


class S1Tests(TestCase):
    def test_serial_and_guard(self):
        with patch("demo_transfer.s1_data.mp.get_context", side_effect=AssertionError):
            self.assertEqual(list(ordered_map(abs, [-1, 2, 0], 1)), [1, 2, 0])
        with self.assertRaises(ValueError):
            list(ordered_map(abs, [], 0))
        with patch("demo_transfer.s1_fit.Path.read_text", return_value="MemAvailable: 4194304 kB"):
            require_headroom(4096)
            with self.assertRaises(MemoryError):
                require_headroom(4097)

    def test_gpu_reserve(self):
        from types import SimpleNamespace

        from .s1_fit import require_cuda_reserve

        fake = SimpleNamespace(type="cuda")
        backend = "demo_transfer.s1_fit.torch.cuda"
        with patch(backend + ".mem_get_info", return_value=(4096 * 2**20, 8192 * 2**20)) as mem:
            require_cuda_reserve(fake, 0)
            require_cuda_reserve(SimpleNamespace(type="cpu"), 1024)
            mem.assert_not_called()
            require_cuda_reserve(fake, 1024)
            mem.assert_called_once()
        for free in (512, 1800):
            with (
                patch(backend + ".mem_get_info", side_effect=[(600 * 2**20, 0), (free * 2**20, 0)]),
                patch(backend + ".empty_cache") as clear,
            ):
                if free < 1024:
                    with self.assertRaises(MemoryError):
                        require_cuda_reserve(fake, 1024)
                else:
                    require_cuda_reserve(fake, 1024)
                clear.assert_called_once()

    def test_split_gate(self):
        for which in ("held", "val"):
            with self.assertRaisesRegex(ValueError, "training"):
                training_job(({"split": which, "session": SPLITS[which][0], "unique": True}, "fixed"))
        with self.assertRaisesRegex(ValueError, "training"):
            training_job(({"split": "train", "session": SPLITS["held"][0], "unique": True}, "fixed"))
        with self.assertRaisesRegex(ValueError, "training"):
            training_job(({"split": "train", "session": SPLITS["train"][0], "unique": False}, "fixed"))
        with self.assertRaisesRegex(ValueError, "validation"):
            from unittest.mock import Mock

            evaluate(Mock(), [("fixed", "PPP", {"meta": {"clip": SPLITS["held"][0] + ".npz"}})])

    def test_fingerprint(self):
        a = {
            "shape": "leg",
            "slot_ids": [1, 2],
            "surface_mesh_m": [[0.1, 0.06, 0.081], [0.21, 0, 0.14]],
        }
        b = {
            "shape": "leg",
            "slot_ids": a["slot_ids"][::-1],
            "surface_mesh_m": a["surface_mesh_m"][::-1],
        }
        self.assertEqual(fingerprint(a), fingerprint(b))
        b["shape"] = "top"
        self.assertNotEqual(fingerprint(a), fingerprint(b))

    def test_scoring(self):
        path = [{"rho": v, "max_distance_mm": d} for v, d in [(None, 9.0), (0.0, 10.0), (3.0, 11.0)]]
        self.assertEqual(select(path), 2)
        self.assertEqual(select(path, True), 1)
        self.assertEqual(select(path[:1]), 0)
        self.assertEqual(metrics(path[0])["support"], 0)
        self.assertEqual(metrics(path[1])["support"], 1)
        self.assertEqual(metrics(path[2])["joint_rho"], 0.0)
        self.assertEqual(select([path[0], path[2]], True), 1)

    def test_target_limit(self):
        g = {
            "part": [0, 1, 2],
            "tuples": [{"anchors": [i, 22, 23], "rho": i, "feasible": True} for i in range(10)]
            + [{"anchors": [19, 22, 23], "rho": None, "feasible": False}],
        }
        original = deepcopy(g)

        def synthetic(q, options):
            for t in options:
                t["max_distance_mm"] = 8 if t["rho"] < 4 else 15

        with patch("demo_transfer.s1_fit.geometry", synthetic):
            r = supervised_groups(None, [g])[0]["tuples"]
        self.assertEqual(g, original)
        self.assertEqual({t["rho"] for t in r}, {1, 2, 3, 7, 8, 9, None})

    def test_mining_boundary(self):
        from .s1_mine import check_split, retain

        r = {
            "split": "train",
            "unique": True,
            "id": "261127_S1A2_K11_leg2",
            "profile": "PPP",
            "session": "261127_S1A2",
        }
        rec = {"id": r["id"], "surface": "fixed", "profile": r["profile"]}
        check_split(r, rec)
        for variant in (
            dict(r, session="261209_S1A2"),
            dict(r, unique=False),
            dict(r, split="val"),
        ):
            with self.assertRaises(ValueError):
                check_split(variant, rec)
        with self.assertRaises(ValueError):
            check_split(r, dict(rec, profile="PPPP"))
        options = [
            {"anchors": [i, 18, 30], "predicted_utility": float(i), "max_distance_mm": 9 * i}
            for i in range(10)
        ]
        picked = retain(options + options)
        self.assertEqual(len({tuple(a) for a in picked}), 6)
        self.assertEqual({a[0] for a in picked}, {1, 2, 3, 7, 8, 9})
        self.assertEqual(Case(30, 3, "mined").label_dir, OUT / "revised")
        self.assertEqual(Case(30, 3, "margin").source, Case(30, 3, "rho").source)
        self.assertNotEqual(Case(30, 3, "mined").directory, Case(30, 3, "rho").directory)

    def test_choose_on_validation(self):
        from .s1_choice import CELL, METHODS, SEEDS, decision, verify_score

        entries = []
        for radius in (10, 30):
            for method in METHODS:
                for seed in SEEDS:
                    score = 1 + int(radius == 30 and method == "mined" and seed == 17)
                    val = {"mean": {"rho": score}, "cells": {k: {"rho": score} for k in CELL}}
                    checked = verify_score({"epoch": 1, "score": score, "validation": val})
                    entries.append(dict(method=method, seed=seed, radius=radius, **checked))
        selected = decision(entries)
        self.assertEqual(selected["10"]["selected"], "before")
        self.assertEqual(selected["30"]["selected"], "mined")
        with self.assertRaises(ValueError):
            decision(entries[:-1])
        with self.assertRaises(ValueError):
            verify_score({"epoch": 1, "score": -1, "validation": val})

    def test_case(self):
        self.assertEqual(Case(10, 3, "rho").source, "one_region10")
        self.assertEqual(Case(30, 17, "rho").source, "one_region30_s17")
        self.assertEqual(Case(30, 37, "local").name, "local30_s37")
        with self.assertRaises(ValueError):
            _ = Case(90, 3, "local").name

    @unittest.skipUnless((DATA / "261127_S1A2.json").exists(), "External session data unavailable")
    def test_unique(self):
        manifest = split_audit()
        self.assertEqual(manifest["contact_overlap"], 0)
        self.assertEqual([len(rows(k)) for k in SPLITS], [196, 95, 106])
        self.assertEqual(len(rows("held", False)), 108)
        self.assertEqual(len([r for r in rows("held") if r["kind"] == "leg"]), 42)

    @unittest.skipUnless((OUT / "targets.jsonl").exists(), "No training labels")
    def test_targets(self):
        data = list(checked_training(OUT / "targets.jsonl"))
        self.assertEqual(len(data), 392)
        self.assertEqual({a["session"] for a, _ in data}, set(SPLITS["train"]))
        r, rec = data[0]
        q, _cand = check_target(r, rec, True)
        self.assertEqual(q["profile"], r["profile"])
        with self.assertRaises(ValueError):
            check_target(r, dict(rec, id="unrelated"))
        bad = deepcopy(rec)
        first = bad["candidates"][0]["tuples"][0]
        first["anchors"][1] = first["anchors"][0]
        with self.assertRaisesRegex(ValueError, "anchors"):
            check_target(r, bad)


if __name__ == "__main__":
    unittest.main()
