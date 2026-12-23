"""Test supervision and validation boundaries for the HOT3D mixture."""

import json
import unittest
from .one_hand import STUDY, check_record, header, sha
from .evaluate import cohort_config


class TestLabels(unittest.TestCase):
    def setUp(self):
        self.spec = dict(val_people=["P2"], test_people=["P3"], val_objects=[2], test_objects=[3])
        self.cfg = dict(split=self.spec, task={}, partitions=8, seed=3, stride=5)
        self.sample = dict(
            meta=dict(clip="a.npz", row=1, participant="P1", object_id=1),
            profile="PPP",
            candidates=[
                dict(
                    part=[0, 1, 2] + [-1] * 9,
                    tuples=[dict(anchors=[13, 15, 22], feasible=True, rho=0.3)],
                )
            ],
        )

    def test_strict_intersection(self):
        for person in (1, 2, 3):
            for obj in (1, 2, 3):
                self.sample["meta"].update(participant="P" + str(person), object_id=obj)
                for split, want in [("train", 1), ("val", 2), ("test", 0)]:
                    if person == obj == want:
                        seen = set()
                        check_record(self.sample, split, self.cfg, seen)
                        with self.assertRaises(ValueError):
                            check_record(self.sample, split, self.cfg, seen)
                    else:
                        with self.assertRaises(ValueError):
                            check_record(self.sample, split, self.cfg, set())

    def test_invalid_labels(self):
        for opt in [
            dict(anchors=[1, 1, 3]),
            dict(anchors=[1, 2, 3, 3]),
            dict(anchors=[1, 2, 2048]),
            dict(rho=None),
            dict(feasible=False),
            dict(rho=-0.3),
            dict(rho=float("nan")),
        ]:
            data = json.loads(json.dumps(self.sample))
            data["candidates"][0]["tuples"][0].update(opt)
            seen = set()
            with self.assertRaises(ValueError):
                check_record(data, "train", self.cfg, seen)
            self.assertFalse(seen)

    def test_two_validation_protocols(self):
        single = dict(self.cfg, mode="single-per-object")
        combined = dict(self.cfg, mode="both-and-single", single=single)
        self.assertEqual(cohort_config(combined, "single-per-object"), single)
        self.assertEqual(cohort_config(combined, "both"), dict(self.cfg, mode="both"))
        baseline = cohort_config(
            dict(self.cfg, mode="both", min_units=4, per_clip=4), "single-per-object"
        )
        self.assertEqual((baseline["min_units"], baseline["per_clip"]), (3, 1))
        with self.assertRaises(ValueError):
            cohort_config(combined)
        with self.assertRaises(ValueError):
            cohort_config(dict(combined, seed=2), "single-per-object")
        with self.assertRaises(ValueError):
            cohort_config(dict(combined, dataset="arctic_p1"), "both")

    @unittest.skipUnless((STUDY / "single_mix/summary.json").is_file(), "Mixture not finished")
    def test_real_mixture(self):
        path = STUDY / "single_mix"
        cfg = header(path)
        details = json.loads((path / "summary.json").read_text())
        self.assertEqual(cfg, details["config"])
        self.assertEqual(cohort_config(cfg, "both"), header(STUDY / "mined"))
        self.assertEqual(cohort_config(cfg, "single-per-object"), header(STUDY / "single_labels"))

        def data(folder, split):
            with (folder / (split + ".jsonl")).open() as f:
                next(f)
                yield from f

        seen = set()
        for split in ("train", "val"):
            self.assertEqual(details["sha256"][split], sha(path / (split + ".jsonl")))
            lines = data(path, split)
            for folder in ("mined", "single_labels"):
                for orig in data(STUDY / folder, split):
                    new = next(lines)
                    if split == "val" or folder == "mined":
                        self.assertEqual(orig, new)
                    row = json.loads(new)
                    if split == "train" and folder == "single_labels":
                        old = json.loads(orig)
                        self.assertEqual(old["meta"], row["meta"])
                        self.assertEqual(old["profile"], row["profile"])
                    check_record(row, split, cfg, seen)
            self.assertIsNone(next(lines, None))


if __name__ == "__main__":
    unittest.main()
