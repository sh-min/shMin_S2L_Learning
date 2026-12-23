from pathlib import Path
import json
import unittest
import numpy as np
import torch
from .quality import describe, TupleScorer
from .moment import round_tip_axes
from .decoding import select, estimate, draw, geometry
from .teacher import condition, proposals, eligible
from .model import ContactNet
from .data import examples
from .test_network import PILOT, ROOT


class QualityTests(unittest.TestCase):
    def test_distance_reservation_keeps_budget_and_order(self):
        def option(i, d, u):
            return {"anchors": i, "max_distance_mm": d, "predicted_utility": u, "distance": 0.0}

        far = option([1, 2, 3], 30, 4)
        alt = option([4, 5, 6], 28, 3)
        near = option([1, 3, 2], 10, 2)
        last = option([7, 8, 9], 3, 1)
        pool = [far, alt, near, last]
        self.assertEqual(select(pool, 2, deduplicate=True), [far, alt])
        self.assertEqual(select(pool, 2, deduplicate=True, reserve_near=1), [near, alt])
        self.assertEqual(select(pool, 2, deduplicate=True, reserve_near=2), [near, last])
        self.assertEqual(select(pool, 3, deduplicate=True, reserve_near=3), [near, last, alt])
        self.assertEqual(
            select(pool, 2, deduplicate=True, reserve_near=2, distance_limit_mm=1), [far, alt]
        )
        self.assertEqual(select(pool, 2, reserve_near=1), [near, far])
        for item in pool:
            item["rho"] = 1000.0 - item["predicted_utility"]
        self.assertEqual(select(pool, 2, deduplicate=True, reserve_near=2), [near, last])
        with self.assertRaises(ValueError):
            select(pool, 1, reserve_near=2)
        with self.assertRaises(ValueError):
            select(pool, 1, distance_limit_mm=float("nan"))
        self.assertEqual(select(pool, 0, deduplicate=True), [])

    @torch.no_grad()
    def test_permutation_and_degenerate(self):
        torch.manual_seed(2)
        for m in (3, 4):
            p = torch.randn(7, m, 3) * 0.1
            n = torch.nn.functional.normalize(torch.randn_like(p), dim=-1)
            p[0] = 0
            p[1, :, 1:] = 0
            perm = torch.randperm(m)
            for mode in ["geometry", "mechanics", "pair_axes"]:
                x, e = describe(p, n, PILOT, mode)
                net = TupleScorer(x.shape[-1], edge_dim=e.shape[-1]).eval()
                self.assertTrue(torch.isfinite(x).all())
                self.assertTrue(torch.isfinite(e).all())
                a, b = net(x, e)
                a2, b2 = net(*describe(p[:, perm], n[:, perm], PILOT, mode))
                torch.testing.assert_close(a, a2, atol=1.0e-5, rtol=1.0e-4)
                torch.testing.assert_close(b, b2, atol=1.0e-5, rtol=1.0e-4)

    def test_pair_projection_matches_physical_bounds(self):
        from .teacher import rho

        torch.manual_seed(23)
        for m in (3, 4):
            p = 0.04 * torch.randn(24, m, 3)
            n = torch.nn.functional.normalize(p, dim=-1)
            f, upper = round_tip_axes(p, n, PILOT)
            self.assertEqual(f.shape, (24, m, m, 8))
            torch.testing.assert_close(f, f.transpose(1, 2))
            self.assertFalse(f.diagonal(dim1=1, dim2=2).any())
            positive = 0
            for x, norm, u in zip(p, n, upper):
                y = rho(x.numpy(), norm.numpy(), "P" * m, [None] * m, PILOT)
                self.assertLessEqual(y or 0.0, float(u) + 1.0e-4)
                positive += int(bool(y))
            self.assertGreater(positive, 0)

    def test_label_blindness(self):
        a = dict(
            anchors=[0, 1, 2],
            predicted_utility=2.0,
            distance=0.1,
            distance_mm=1.0,
            max_distance_mm=2.0,
        )
        b = dict(a, anchors=[1, 2, 3], predicted_utility=4.0, distance_mm=3.0)
        c = dict(b, anchors=[3, 1, 2])
        self.assertEqual(select([a, b, c], 2, deduplicate=True), [b, a])
        a.update(rho=60.0)
        b.update(rho=None)
        self.assertEqual(select([a, b, c], 2, deduplicate=True), [b, a])
        self.assertEqual(select([a, b], 2, guarded=True), [a])

    @torch.no_grad()
    def test_ancestral(self):
        root = ROOT / "processed/hot3d"
        rel = "train_aria/clip-001849.npz"
        if not (root / rel).exists():
            raise unittest.SkipTest("Missing HOT3D integration fixture")
        obs = next(examples(root, [rel], False, {4}, "both", 1, min_units=5))
        torch.manual_seed(1)
        net = ContactNet().eval()
        for p in PILOT["profiles"]:
            q = condition(obs, PILOT, p)
            parts = proposals(q, 4, 3)
            pool = draw(net, q, parts, 10, 3, 4, extra_prior=30)
            self.assertEqual(pool, draw(net, q, parts, 10, 3, 4, extra_prior=30))
            for c in pool:
                for i, j in enumerate(c["anchors"]):
                    self.assertTrue(eligible(q, i, c["anchors"][:i])[j])
            geometry(q, pool)
            estimate(q, pool, PILOT, (TupleScorer(41).eval(), "mechanics"))
            self.assertTrue(all(np.isfinite(c["predicted_utility"]) for c in pool))

    @torch.no_grad()
    def test_conditional_probability(self):
        root = ROOT / "processed/hot3d"
        rel = "train_aria/clip-001849.npz"
        if not (root / rel).exists():
            raise unittest.SkipTest("Missing HOT3D integration fixture")
        obs = next(examples(root, [rel], False, {4}, "both", 1, min_units=5))
        torch.manual_seed(9)
        net = ContactNet(relational=True, lookahead=True).eval()
        for profile in PILOT["profiles"]:
            q = condition(obs, PILOT, profile)
            parts = proposals(q, 4, 3)
            z = net.prepare(q, parts)
            candidates = net.predict(q, parts) + draw(
                net, q, parts, 6, 3, 4, temperature=1.1, extra_prior=8
            )
            for proposal in candidates:
                p = parts.index(proposal["part"])
                ids = torch.tensor([proposal["anchors"]])
                total = float(z["rank"].log_softmax(0)[p])
                state = None
                for i, j in enumerate(proposal["anchors"]):
                    log_p, state = net.step(z, torch.tensor([p]), i, ids[:, :i], state)
                    total += float(log_p[0, j])
                self.assertAlmostEqual(total, proposal["log_probability"], places=4)

    def test_verify_no_predicted_margin(self):
        from unittest.mock import patch
        from .mine import verify

        seen = [{"part": [0, 1, 2], "tuples": [dict(anchors=[3, 4, 5], rho=2.1, feasible=True)]}]
        with (
            patch("contactnet.mine.surface", return_value={"fingerprint": "abc"}),
            patch("contactnet.mine.score", side_effect=[0.0, None]) as solver,
        ):
            record = verify(
                Path("."),
                dict(object_id=1, surface="abc"),
                "PPP",
                seen,
                [[[0, 2, 3], [5, 4, 1]]],
                PILOT,
            )
        self.assertEqual(solver.call_count, 2)
        values = record["candidates"][0]["tuples"]
        self.assertEqual(
            [(v["rho"], v["feasible"]) for v in values], [(2.1, True), (0.0, True), (None, False)]
        )

    def test_completion_frame_invariance(self):
        torch.manual_seed(2)
        n = torch.nn.functional.normalize(torch.randn(7, 4, 3), dim=-1).double()
        p = torch.randn_like(n) * 0.07
        task = dict(
            mu=0.6,
            normal_cap_n=10.0,
            w_ext=torch.tensor([0.01, 0.03, 0.0, 1.0, 2.0, -0.3], dtype=p.dtype),
        )
        shift = p.new_tensor([0.3, 0.4, -0.9])
        tau, f = task["w_ext"].chunk(2)
        w = torch.cat(((tau - torch.cross(shift, f, dim=0)) / 0.16, f))
        z = describe(p, n, task, "closure")
        t = describe((p - shift) / 0.16, n, dict(task, w_ext=w), "closure")
        self.assertEqual(z.shape, (7, 36))
        torch.testing.assert_close(z, t)
        perm = [1, 2, 0, 3]
        torch.testing.assert_close(z, describe(p[:, perm], n[:, perm], task, "closure"))
        self.assertTrue(torch.isfinite(describe(p * 0, n, task, "closure")).all())

    @torch.no_grad()
    def test_partition_symmetry(self):
        torch.manual_seed(5)
        net = ContactNet(partition_mechanics=True).eval().double()
        task = dict(
            mu=0.6, normal_cap_n=10.0, w_ext=torch.tensor(PILOT["w_ext"], dtype=torch.float64)
        )
        points = torch.randn(80, 6).double()
        points[:, 3:] = torch.nn.functional.normalize(points[:, 3:], dim=1)
        for m in (3, 4):
            d = torch.rand(6, m, 80).double()
            a = net.partition_features(d, points, task)
            b = net.partition_features(d.flip(1), points, task)
            self.assertEqual(a.shape, (6, 192))
            self.assertGreater(float(a.std(0).mean()), 0.0)
            torch.testing.assert_close(a, b)
