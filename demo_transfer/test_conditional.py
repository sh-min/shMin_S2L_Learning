"""Check train/validation isolation and common prediction masks."""

from copy import deepcopy
import unittest
import numpy as np
import torch
from .conditional_data import check_train
from .conditional_model import Population
from .conditional_teacher import OUT, validate_record, sample


class SharedSupervision(unittest.TestCase):
    def test_no_holdout(self):
        split = dict(val_people=["v"], test_people=["t"], val_objects=[7], test_objects=[11])
        for person, obj in [("v", 1), ("t", 1), ("v", 11), ("x", 7), ("x", 11)]:
            with self.assertRaises(ValueError):
                check_train(dict(participant=person, object_id=obj), split)
        check_train(dict(participant="x", object_id=3), split)

    def test_answer_rejected(self):
        good = dict(mask=torch.ones(3, 2048, dtype=torch.bool), part=[0, 1, 2])
        rec = dict(meta={}, conditions={"PPP": good})
        validate_record(rec, {}, "val")
        for k in ("target", "rho"):
            bad = deepcopy(rec)
            bad["conditions"]["PPP"][k] = None
            with self.assertRaises(ValueError):
                validate_record(bad, {}, "val")

    @unittest.skipUnless((OUT / "train/manifest.json").is_file(), "No local HOT3D teacher")
    def test_triplets_and_quartets(self):
        training = Population("train")
        validation = Population("val")
        self.assertEqual(len(training.index), 1879)
        self.assertEqual(len(validation.index), 321)
        self.assertTrue(
            {r["id"] for r in training.rows}.isdisjoint(r["id"] for r in validation.rows)
        )
        for p in ("PPP", "PPPP"):
            for dataset in [training, validation]:
                idx = next(i for i, (_, name) in enumerate(dataset.index) if name == p)
                case, x, labels = dataset.item(idx)
                self.assertFalse(np.any(x["q"]["inputs"]["history"]))
                if dataset is validation:
                    self.assertIsNone(labels)
                    continue
                self.assertGreater(len(labels), 0)
                ids = sample(x["q"], x["part"], x["mask"].numpy())
                self.assertEqual(len(set(ids)), len(ids))
                self.assertTrue(all(tuple(z["anchors"]) in ids for z in labels))
                self.assertTrue(all(len(set(z)) == len(p) for z in ids))
                self.assertTrue(all(bool(x["mask"][i, q]) for z in ids for i, q in enumerate(z)))


if __name__ == "__main__":
    unittest.main()
