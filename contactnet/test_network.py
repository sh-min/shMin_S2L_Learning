import json
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .data import examples, select_rows, shuffled, surface_features
from .model import ContactNet, batch_inputs, MODEL_VERSION, tuple_loss
from .experiment import create_model, evaluate_query, summarize_decoded
from .teacher import condition, eligible, label, proposals, rho, validate, network_wrench

ROOT = Path(__file__).resolve().parents[1]
PILOT = json.loads((ROOT / "contactnet/pilot.json").read_text())


class TestSelection(unittest.TestCase):
    def test_single_before_object_filter(self):
        mask = np.zeros((7, 12), bool)
        mask[[0, 1, 2, 4, 5, 6], :2] = True
        mask[3, 0] = True
        mask[5, 6] = True
        d = dict(
            frame_id=np.arange(5),
            frame_index=np.array([0, 0, 1, 2, 3, 4, 4]),
            object_id=np.array([1, 4, 1, 1, 1, 1, 4]),
            active_mask=mask,
        )
        np.testing.assert_array_equal(select_rows(d, False, [4], "single", 1, 2), [2, 4])
        np.testing.assert_array_equal(select_rows(d, False, [4], "single-per-object", 1, 2), [0, 2, 4])
        np.testing.assert_array_equal(select_rows(d, False, [4], "both", 1, 2), [5])

    def test_shuffle_deterministic_no_omissions(self):
        x = list(shuffled(range(300), 40, 4))
        self.assertEqual(sorted(x), list(range(300)))
        self.assertEqual(x, list(shuffled(range(300), 40, 4)))

    def test_nearby_opposite_face(self):
        # The Euclidean nearest point is on the other side of a thin plate.
        z = surface_features(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.01], [0.05, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
        )
        self.assertLess(np.linalg.norm(z[2] - z[0]), np.linalg.norm(z[1] - z[0]))

    def test_no_random_head_prediction(self):
        args = SimpleNamespace(init="pretrain.pt", device="cpu", command="predict")
        with patch(
            "torch.load",
            return_value={"model_version": MODEL_VERSION, "options": {"command": "pretrain"}},
        ):
            with self.assertRaisesRegex(ValueError, "fit.pt"):
                create_model(args)

    def test_tuple_margin_priority_and_legacy_mode(self):
        logp = torch.tensor([0.75, 0.15]).log()
        margins = torch.tensor([3.225, 0.113])
        self.assertAlmostEqual(
            tuple_loss(logp, margins, 0).item(), tuple_loss(logp, margins.flip(0), 0).item()
        )
        self.assertLess(tuple_loss(logp, margins, 0.5), tuple_loss(logp, margins.flip(0), 0.5))
        self.assertTrue(torch.isfinite(tuple_loss(logp, torch.zeros_like(margins), 0.5)))

    def test_weighted_targets(self):
        logp = torch.tensor([0.8, 0.2]).log().requires_grad_()
        q = torch.tensor([0.0, 1.0])
        d = torch.tensor([0.0, np.log(2.0)], dtype=q.dtype)
        loss = tuple_loss(logp, q, 1.0, power=4.0, distance=d, penalty=3.0)
        loss.backward()
        torch.testing.assert_close(logp.grad, -torch.tensor([1 / 3, 2 / 3]))
        with self.assertRaises(ValueError):
            tuple_loss(logp, q, 0.5, penalty=5.0)
        self.assertTrue(tuple_loss(logp, q, 0.8, power=300.0).isfinite())


class TestPhysics(unittest.TestCase):
    def test_network_and_lp_moment_reference(self):
        p = np.array([0.1, 0.4, -0.02])
        center = np.array([0.01, 0.156, -0.01])
        radius = 0.2
        forces = np.eye(3)
        w = np.vstack((np.cross(p, forces.T).T, forces))
        shifted = network_wrench(w, center, radius)
        np.testing.assert_allclose(shifted[:3], np.cross((p - center) / radius, forces.T).T)
        np.testing.assert_allclose(shifted[:, 1], network_wrench(w[:, 1], center, radius))
        np.testing.assert_allclose(shifted[3:], forces)

    def test_unilateral_and_zero(self):
        # One normal along +z, cap 10. The interval [w-rho,w+rho] must fit in [0,10].
        for load, expected in [(2, 2), (8, 2), (10, 0), (0, 0), (-1, None), (11, None)]:
            task = dict(PILOT, w_ext=[0, 0, 0, 0, 0, load], ED=[[0], [0], [0], [0], [0], [1]])
            self.assertAlmostEqual(rho([[0, 0, 0]], [[0, 0, 1]], "P", [None], task), expected)

    def test_object_frame_moment(self):
        task = dict(PILOT, w_ext=[0, -2, 0, 0, 0, 2], ED=[[0], [-1], [0], [0], [0], [1]])
        self.assertAlmostEqual(rho([[1.0, 0, 0]], [[0, 0, 1]], "P", [None], task), 2)
        self.assertIsNone(rho([[0.0, 0, 0]], [[0, 0, 1]], "P", [None], task))

    def test_bilateral_box(self):
        site = dict(rotation=np.eye(3), force_limits_n=[1, 2, 3])
        self.assertAlmostEqual(rho([[0, 0, 0]], [[0, 0, 1]], "G", [site], PILOT), 1.0)
        with self.assertRaises(ValueError):
            validate(dict(PILOT, profiles=["PGP"]))


class TestNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        root = ROOT / "processed/hot3d"
        rel = "train_aria/clip-001849.npz"
        if not (root / rel).exists():
            raise unittest.SkipTest("Missing HOT3D integration fixture")
        cls.obs = next(examples(root, [rel], False, {4}, "both", 1, min_units=5))
        cls.net = ContactNet().eval()

    def test_no_target_or_padding_leak(self):
        batch = batch_inputs([self.obs], "cpu")
        hide = torch.zeros_like(batch["active"])
        hide[0, batch["active"][0].nonzero()[0, 0]] = True
        with torch.no_grad():
            ref = self.net.encode(batch, hide)
            mask = hide | ~batch["active"]
            batch["units"][mask] = 123
            batch["incidence"][mask] = 99
            new = self.net.encode(batch, hide)
            for x, y in zip(ref, new):
                torch.testing.assert_close(x, y)

    def test_multiple_targets_and_decoding(self):
        for profile in ("PPP", "PPPP"):
            q = condition(self.obs, PILOT, profile)
            parts = proposals(q, 4, 3)
            data = label(q, PILOT, 4, 5, 3)
            self.assertEqual(parts, [c["part"] for c in data["candidates"]])
            self.assertTrue(
                any(sum(t["feasible"] for t in c["tuples"]) >= 2 for c in data["candidates"])
            )
            for part in parts:
                self.assertEqual(
                    list(dict.fromkeys(i for i in part if i >= 0)), list(range(len(profile)))
                )
                np.testing.assert_array_equal(np.asarray(part) >= 0, q["inputs"]["active"])
            loss, metrics = self.net.supervised(q, data["candidates"])
            self.assertEqual(metrics["valid"], 1)
            self.net.zero_grad(set_to_none=True)
            loss.backward()
            for layer in [self.net.anchor[-1], self.net.rank[-1], self.net.unit]:
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            for candidate in self.net.predict(q, parts, beam=2):
                ids = candidate["anchors"]
                self.assertEqual(len(set(ids)), len(profile))

    def test_reserved_holding_site(self):
        site = dict(
            point=5,
            surface=self.obs["surf"]["fingerprint"],
            rotation=np.eye(3).tolist(),
            force_limits_n=[1, 2, 3],
            aperture_m=0.04,
        )
        task = dict(PILOT, profiles=["PGP"], sites={str(self.obs["meta"]["object_id"]): [site]})
        validate(task)
        q = condition(self.obs, task, "PGP")
        parts = proposals(q, 2, 3)
        swapped = [1 - i if i in (0, 1) else i for i in parts[0]]
        z = self.net.prepare(q, [parts[0], swapped])
        self.assertGreater(abs((z["rank"][0] - z["rank"][1]).item()), 1e-6)
        other = json.loads(json.dumps(task))
        other["sites"][str(self.obs["meta"]["object_id"])][0]["force_limits_n"] = [10, 20, 30]
        changed = self.net.prepare(condition(self.obs, other, "PGP"), [parts[0], swapped])
        self.assertFalse(torch.allclose(changed["rank"], z["rank"]))
        self.assertFalse(eligible(q, 0, [])[5])
        result = self.net.predict(q, proposals(q, 2, 3))
        self.assertTrue(result)
        for c in result:
            self.assertEqual(c["anchors"][1], 5)
            self.assertEqual(len(set(c["anchors"])), 3)

    def test_search_preserves_earlier_trials(self):
        q = condition(self.obs, PILOT, "PPP")

        def labels(n, t):
            result = label(q, PILOT, n, t, 3)
            return {tuple(r["part"]): r["tuples"] for r in result["candidates"]}

        small, large = labels(3, 2), labels(7, 4)
        for part, tuples in small.items():
            self.assertEqual(tuples, large[part][: len(tuples)])

    def test_physical_eval_counts_unreachable_and_zero(self):
        q = condition(self.obs, PILOT, "PPP")
        with (
            patch.object(
                self.net, "predict", return_value=[dict(anchors=[1, 2, 3]), dict(anchors=[4, 5, 6])]
            ),
            patch("contactnet.experiment.score", side_effect=[None, 0.0]),
        ):
            r = evaluate_query(self.net, q, dict(partitions=2, seed=3, task=PILOT), 2, 2)
        metrics = summarize_decoded(r)
        self.assertEqual(metrics["top1_feasible_rate"], 0)
        self.assertEqual(metrics["beam_feasible_rate"], 1)
        self.assertEqual(metrics["beam_positive_rate"], 0)
        self.assertEqual(metrics["mean_best_rho_if_feasible"], 0.0)
