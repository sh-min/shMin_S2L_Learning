"""ARCTIC I/O, group separation, wrench balance and prediction regression tests."""

from pathlib import Path
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from .data import examples, observation, key
from .model import ContactNet, batch_inputs
from .teacher import generalized, rho, condition, proposals, eligible, label, score, validate
from .articulated import group_links
from .quality import physics, hinge_input, describe, TupleScorer
from .decoding import estimate
from .experiment import create_model
from .local_teacher import affine, screen, pool
from .decoding import draw
from .test_network import PILOT, ROOT

TASK = json.loads((ROOT / "contactnet/arctic_pilot.json").read_text())


class HingeBalance(unittest.TestCase):
    def test_force_screen_preserves_seven_equations(self):
        p = np.array(
            [[0.08, 0.05, 0.03], [-0.08, -0.03, 0.05], [0.04, 0.08, -0.02], [-0.02, -0.065, -0.085]]
        )
        axis = np.array([0.0, 0.0, -1.0])
        pivot = np.array([0.02, 0.02, 0.0])
        center = np.array([-0.04, 0.025, 0.01])
        joint = dict(axis=axis, pivot=pivot, centers=np.array([-center, center]))
        q = dict(
            joint=joint,
            point_link=np.array([0, 0, 1, 1]),
            surf=dict(xyz=p, radius=0.12, normal=p / np.linalg.norm(p, axis=1, keepdims=True)),
        )
        ids = np.array([[0, 1, 2, 3], [2, 3, 0, 1]])
        responses, projector = affine(q, ids, TASK)
        loads = np.column_stack((TASK["w_ext"], TASK["ED"]))
        for row, order in enumerate(ids):

            def wrench(x):
                f = x.T.reshape(-1, 4, 3)
                tau = np.cross(p[order], f).sum(1)
                top = q["point_link"][order] == 1
                torque = np.cross(p[order][top] - pivot, f[:, top]).sum(1) @ axis
                return np.column_stack((tau, f.sum(1), torque)).T

            # Compute the moment of the external half load directly on the top part.
            target = np.cross(center - pivot, loads[3:].T / 2) @ axis
            np.testing.assert_allclose(wrench(responses[row]), np.vstack((loads, target)), atol=1.0e-6)
            np.testing.assert_allclose(wrench(projector[row]), 0.0, atol=1.0e-6)
        values = screen(q, ids, TASK)
        np.testing.assert_allclose(values[0], values[1], rtol=1.0e-7)

    def test_hinge_normalized_closure(self):
        generator = torch.Generator().manual_seed(9)
        p = torch.randn(9, 4, 3, generator=generator, dtype=torch.float64) * 0.08
        n = torch.nn.functional.normalize(p, dim=-1)
        axis = p.new_tensor([0.0, 0.0, -1.0])
        pivot = p.new_tensor([0.03, -0.02, 0.07])
        top = p.new_tensor([0.01, -0.03, -0.01])
        link = p.new_tensor([0.0, 1.0, 0.0, 1.0])
        force = p.new_tensor([1.35, -0.21, -0.84])
        shift = p.new_tensor([-0.1, -0.15, 0.06])

        def features(offset, r):
            row = torch.cross(axis.expand_as(p), p - pivot, dim=-1) * link[None, :, None] / r
            lever = 0.5 * torch.cross(axis, top - pivot, dim=0) / r
            load = torch.cat((-torch.cross(offset, force, dim=0) / r, force))
            task = dict(mu=0.6, normal_cap_n=10.0, w_ext=load, hinge_row=row, top_lever=lever)
            return describe((p - offset) / r, n, task, "closure")

        torch.testing.assert_close(features(shift * 0.0, 1.0), features(shift, 0.22))

    def test_free_hinge(self):
        # Two vertical forces can support the nominal load at the appropriate
        # centers. Swap the links, preserving the net wrench but violating the
        # separate hinge-axis constraint.
        t = dict(TASK, w_ext=[0, 0, 0, 0, 0, 2], ED=[[0], [0], [0], [0], [0], [1]])
        validate(t)
        p = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        axis = np.array([0.0, 1.0, 0.0])
        joint = dict(axis=axis, pivot=np.zeros(3), centers=p)
        n = [[0, 0, 1]] * 2
        args = (p, n, "PP", [None, None])
        self.assertAlmostEqual(rho(*args, t), 2.0)
        self.assertAlmostEqual(rho(*args, t, joint=joint, links=[0, 1]), 2.0)
        self.assertIsNone(rho(*args, t, joint=joint, links=[1, 0]))
        friction = dict(t, joint=dict(t["joint"], friction_nm=3.0))
        self.assertAlmostEqual(rho(*args, friction, joint=joint, links=[1, 0]), 1.0)
        np.testing.assert_allclose(generalized(t["w_ext"], joint), [0, 0, 0, 0, 0, 2, -1])
        self.assertAlmostEqual(generalized(t["ED"], joint)[-1, 0], -0.5)

    def test_rigid_scorer_rejected(self):
        with self.assertRaises(ValueError):
            physics(TASK)
        with self.assertRaises(ValueError):
            validate(dict(TASK, w_ext=[1, 0, 0, 0, 0, -1]))
        with self.assertRaises(ValueError):
            validate(dict(TASK, joint=dict(TASK["joint"], friction_nm=-1.0)))

    def test_cross_domain_guard(self):
        args = SimpleNamespace(
            init="test.pt",
            device="cpu",
            command="fit",
            val_people=["s05"],
            val_objects=[],
            test_people=[],
            test_objects=[],
            articulated=True,
            from_hot3d=True,
        )
        checkpoint = dict(split=dict(val_people=["s10"], val_objects=[]), model_version=2)
        with patch("torch.load", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "same participant"):
                create_model(args)


class ArcticExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = ROOT / "processed/arctic"
        rel = "train_arctic/clip-s01--laptop_use_01.npz"
        if not (cls.root / rel).exists():
            raise unittest.SkipTest("ARCTIC not converted")
        cls.data = {
            mode: next(examples(cls.root, [rel], False, [], mode, 5, 3, 4, 4))
            for mode in ("arctic-single", "arctic-hinge")
        }

    def test_frame_and_link_identity(self):
        b = self.data["arctic-hinge"]
        self.assertEqual(b["inputs"]["incidence"].shape, (24, 256))
        self.assertEqual(b["surf"]["points"].shape, (4096, 6))
        self.assertEqual(b["meta"], observation(self.root, key(b["meta"]))["meta"])
        self.assertEqual(self.data["arctic-single"]["inputs"]["incidence"].shape, (12, 128))
        with self.assertRaisesRegex(ValueError, "hinge"):
            condition(b, PILOT, "PPP")
        x = b["x"] * b["surf"]["radius"] + b["surf"]["origin"]
        T = b["pose"]
        for j in (0, 1):
            local = observation(self.root, (b["meta"]["clip"], b["meta"]["row"] + j))
            points = local["x"] * local["surf"]["radius"] + local["surf"]["origin"]
            V = local["pose"]
            np.testing.assert_allclose(T @ b["joint"]["transforms"][j], V, atol=1.0e-7)
            a = x[b["slot"] // 12 == j] @ T[:3, :3].T + T[:3, 3]
            np.testing.assert_allclose(a, points @ V[:3, :3].T + V[:3, 3], atol=2.0e-7)
            inc = b["inputs"]["incidence"][12 * j : 12 * j + 12]
            self.assertEqual(inc[:, 128 * (1 - j) : 128 * (2 - j)].sum(), 0.0)

    @torch.no_grad()
    def test_local_teacher_and_samples_respect_links(self):
        net = ContactNet(articulated=True, relational=True, lookahead=True).eval()
        for profile in ("PPP", "PPPP"):
            q = condition(self.data["arctic-hinge"], TASK, profile)
            parts = proposals(q, 4, 3)
            for part in parts:
                ids, cost = pool(q, part, 32, 32)
                self.assertGreater(len(ids), 0)
                self.assertTrue(np.all(q["point_link"][ids] == group_links(q, part)))
                self.assertTrue(np.isfinite(screen(q, ids, TASK) - cost).all())
            for candidate in draw(net, q, parts, 12, 3, 4, temperature=1.15, extra_prior=20):
                np.testing.assert_array_equal(
                    q["point_link"][candidate["anchors"]], group_links(q, candidate["part"])
                )

    @torch.no_grad()
    def test_hinge_features(self):
        physics(TASK, "hinge")
        for scene, b in self.data.items():
            ids = np.array([[1, 231, 2243, 3202], [400, 800, 2504, 2317]]) % len(b["surf"]["xyz"])
            p = torch.tensor(b["surf"]["xyz"][ids])
            n = torch.tensor(b["surf"]["normal"][ids])
            h = torch.tensor(hinge_input(b, ids))
            if scene == "arctic-single":
                self.assertTrue((h[..., 6] == -1).all())
            else:
                self.assertTrue((h[:, :2, 6] == 0).all() and (h[:, 2:, 6] == 1).all())
            x, e = describe(p, n, TASK, "hinge", h)
            self.assertEqual(x.shape, (2, 4, 52))
            self.assertTrue(x.isfinite().all())
            perm = [3, 0, 2, 1]
            y, _ = describe(p[:, perm], n[:, perm], TASK, "hinge", h[:, perm])
            torch.testing.assert_close(y, x[:, perm], atol=2.0e-4, rtol=2.0e-4)
            scorer = TupleScorer(52).eval()
            items = [dict(anchors=a.tolist()) for a in ids]
            estimate(b, items, TASK, (scorer, "hinge"))
            score = scorer.utility(*scorer(x, e)).tolist()
            np.testing.assert_allclose(score, [a["predicted_utility"] for a in items])

    @torch.no_grad()
    def test_hinge_eligibility_and_loss(self):
        torch.manual_seed(4)
        net = ContactNet(
            articulated=True, relational=True, lookahead=True, partition_mechanics=True
        ).eval()
        b = self.data["arctic-hinge"]
        target = np.flatnonzero(b["inputs"]["active"])[-1]
        masked, _ = net.masked_loss(batch_inputs([b], "cpu"), torch.tensor([target]))
        self.assertTrue(masked.isfinite())
        for profile in ("PPP", "PPPP"):
            q = condition(b, TASK, profile)
            parts = proposals(q, 4, 3)
            channels = [group_links(q, p) for p in parts]
            for links in channels:
                self.assertEqual(set(links), {0, 1})
            data = label(q, TASK, 4, 3, 3)
            loss, _ = net.supervised(q, data["candidates"], 1.0, 4.0, 8.0)
            self.assertTrue(loss.isfinite())
            for c in net.predict(q, parts, beam=2):
                anchors = c["anchors"]
                self.assertEqual(len(set(anchors)), len(profile))
                np.testing.assert_array_equal(q["point_link"][anchors], group_links(q, c["part"]))
                for i, j in enumerate(anchors):
                    self.assertTrue(eligible(q, i, anchors[:i], c["part"])[j])
                with self.assertRaises(ValueError):
                    score(q, [(anchors[0] + 2048) % 4096] + anchors[1:], TASK, c["part"])
