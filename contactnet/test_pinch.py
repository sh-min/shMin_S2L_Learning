"""Independent mechanics and end-to-end interface checks without optimizer steps."""

import unittest
import numpy as np
import torch
from .pinch import (
    GEOM,
    ROOT,
    VERSION,
    attach,
    canonical_profile,
    export_grasp,
    native,
    query,
    registry,
    task_for,
)
from .data import observation
from .teacher import rho, proposals, eligible, label, score
from .decoding import draw, geometry
from .pinch_model import MixedNet
from .pinch_axis import AxisSupport, projected_band
from .pinch_quality import TwoBudgets, components, features, estimate
from .pinch_metrics import summarize_candidates
from .pinch_search import sample_regions
from .pinch_rerank import physical_id, shortlist
from .pinch_refine import children, refine, plans
from .pinch_predict import selected_pose
from .test_network import PILOT


class ForceEnvelope(unittest.TestCase):
    def test_projected_moment_cone(self):
        arm = torch.tensor([[0.0, 0.0, 2.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        normal = torch.tensor([[0.0, 0.0, 1.0]])
        limits = projected_band(arm, normal, 0.6)
        torch.testing.assert_close(limits, torch.tensor([[2.0, 0.0], [1.2, 1.2], [0.0, 0.0]]))
        torch.testing.assert_close(projected_band(-arm, normal, 0.6), limits.flip(-1))

    def test_ideal_axis_support(self):
        # The gripper lies on a y-parallel line through x=1. A unit z force
        # acting at the origin requires one unit of opposing torque per newton.
        points = torch.tensor([[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
        normals = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
        ed = np.zeros((6, 6))
        ed[5, 0] = 1
        ctx = np.r_[np.zeros(5), -1.0, ed.ravel(), 0.6, 10.0]
        pair = torch.tensor([0, 1])
        axis = AxisSupport(
            {"inputs": {"context": ctx}}, points, normals, pair, points[pair.flip(0)]
        )
        # Maximal tangential force is 6 N. The 1 N nominal load consumes 1 N.
        v = axis.upper(pair, torch.tensor([[2], [2]]))
        torch.testing.assert_close(v, torch.tensor([5.0, 5.0]))
        features = axis.initial(torch.tensor([[[2], [2]]]))
        torch.testing.assert_close(features[:, 0], features[:, 1])
        self.assertTrue(features.isfinite().all())

    def setUp(self):
        self.normals = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        self.p = self.normals * 0.02
        self.spec = dict(
            schema=VERSION,
            normal_cap_n=60.0,
            min_normal_n=1.0,
            sum_cap_n=80.0,
            moment_limits_nm=[5.0, 5.0, 3.0],
            force_limit_n=50.0,
        )

    def margin(self, idx, spec=None):
        task = dict(PILOT, w_ext=[0.0] * 6, ED=np.eye(6)[:, idx : idx + 1].tolist())
        return rho(
            self.p, self.normals, "PP", [None, None], task, pinch=(spec or self.spec, np.eye(3))
        )

    def test_coupled_and_equal_capacity(self):
        # A centered point pair has no torque capacity about its pinch axis.
        self.assertAlmostEqual(self.margin(1), 0.0)
        self.assertAlmostEqual(self.margin(3), 0.6 * 80.0)
        self.assertAlmostEqual(self.margin(4), 50.0)
        self.assertAlmostEqual(self.margin(0), 0.02 * 0.6 * 80.0)
        equal = dict(self.spec, normal_cap_n=5.0, sum_cap_n=10.0)
        self.assertAlmostEqual(self.margin(3, equal), 6.0)
        self.assertAlmostEqual(self.margin(4, equal), 4.0)
        self.assertAlmostEqual(self.margin(0, dict(self.spec, moment_limits_nm=[0.1, 5, 3])), 0.1)

    def test_no_phantom_hold(self):
        with self.assertRaises(ValueError):
            rho(self.p, self.normals[::-1], "PP", [None, None], PILOT, pinch=(self.spec, np.eye(3)))
        with self.assertRaises(ValueError):
            rho(
                self.p,
                self.normals,
                "PP",
                [None, None],
                PILOT,
                pinch=(self.spec, np.eye(3)),
                links=[0, 1],
            )
        with self.assertRaises(ValueError):
            self.margin(2, dict(self.spec, min_normal_n=0.0))


class MixedScenes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (GEOM / "frames/arctic_train.jsonl").exists():
            raise unittest.SkipTest("No local 2F-85 frame catalog")
        cls.scenes = []
        for data in ("hot3d", "arctic"):
            h, rr = registry(data, "train")
            seen = set()
            for k, record in rr.items():
                if len(k) in seen or not all(record["poses"]):
                    continue
                seen.add(len(k))
                obs = observation(ROOT / "processed" / data, k)
                cls.scenes.append((data, obs, attach(obs, h, record)))

    def test_tcp_in_native_linkage(self):
        for data, obs, pair in self.scenes:
            q = query(obs, task_for(data), "GPP", pair)
            for a in pair["anchor"][::10]:
                pose = export_grasp(q, a)
                T = np.array(pose["T_object_from_tcp"])
                j = q["sites"][a]
                k = pair["index"][j]
                m = np.array(pose["T_object_from_native"]) @ native()["native_from_tcp"][k]
                np.testing.assert_allclose(T, m, atol=1.0e-8)
                local = (np.array(pose["pair_xyz_m"]) - T[:3, 3]) @ T[:3, :3]
                np.testing.assert_allclose(local[:, [0, 2]], 0.0, atol=1.0e-7)
                self.assertLess(
                    abs(local[0, 1] - local[1, 1] - pose["width_at_contact_m"]), 0.00028
                )
                self.assertLess(pose["nominal_pad_center_width_m"], 0.085)

    @torch.no_grad()
    def test_link_and_tip_clearance(self):
        torch.manual_seed(7)
        model = MixedNet().eval()
        for data, obs, pair in self.scenes:
            for p in ("GPP", "GPPP"):
                task = task_for(data)
                q = query(obs, task, p, pair)
                parts = proposals(q, 8, 3)
                self.assertEqual(len(set(canonical_profile(r) for r in parts)), len(p))
                z = model.prepare(q, parts)
                candidate = model.predict(q, parts, beam=2) + draw(model, q, parts, 5, 3, 4)
                for c in candidate:
                    g = parts.index(c["part"])
                    f = c["anchors"]
                    self.assertIn(f[0], q["sites"])
                    state = None
                    for i, idx in enumerate(f):
                        lp, state = model.step(
                            z, torch.tensor([g]), i, torch.tensor([f[:i]], dtype=torch.long), state
                        )
                        allowed = eligible(q, i, f[:i], c["part"])
                        np.testing.assert_array_equal(allowed, torch.isfinite(lp[0]).numpy())
                        self.assertTrue(allowed[idx])
                    gain = score(q, f, task, c["part"])
                    tight = score(q, f, task_for(data, True), c["part"])
                    if tight is not None:
                        self.assertIsNotNone(gain)
                        self.assertLessEqual(tight, gain + 1.0e-5)
                geometry(q, candidate)
                summary = summarize_candidates(q, candidate, task)
                self.assertEqual(summary["cost"], len(candidate))
                r = label(q, task, 4, 2, 3)
                loss, _ = model.supervised(q, r["candidates"], 1, 4, 8)
                self.assertTrue(torch.isfinite(loss))

    def test_dual_force_condition_and_two_pad_response(self):
        torch.manual_seed(7)
        model = MixedNet(conditional=True).eval()
        for data, obs, pair in self.scenes:
            tasks = (task_for(data), task_for(data, True))
            q, low = [query(obs, t, "GPP", pair) for t in tasks]
            parts = proposals(q, 8, 3)
            self.assertEqual(parts, proposals(low, 8, 3))
            self.assertEqual(q["gripper"]["sum_cap_n"], 80.0)
            self.assertEqual(low["gripper"]["sum_cap_n"], 10.0)
            # The extra weights start at zero and must allow finite gradients
            # even when some partitions have no feasible completion.
            rows = label(low, tasks[1], 4, 2, 3)["candidates"]
            loss, info = model.supervised(low, rows, 1.0, 4.0, 20.0)
            self.assertTrue(torch.isfinite(loss))
            grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
            self.assertTrue(all(g.isfinite().all() for g in grads if g is not None))
            choices = model.predict(q, parts, beam=2)
            ids = np.array([c["anchors"] for c in choices])
            vals = components(q, pair, ids)
            p, n, h, R = map(torch.from_numpy, vals)
            for i, anchor in enumerate(ids[:, 0]):
                j = q["sites"][anchor]
                np.testing.assert_allclose(p[i, :2], pair["xyz"][j], atol=1.0e-6)
                if "joint" in q:
                    axis, pivot = q["joint"]["axis"], q["joint"]["pivot"]
                    expected = np.cross(axis, vals[0][i, 1] - pivot) * q["point_link"][anchor]
                    np.testing.assert_allclose(h[i, 1, :3], expected, atol=1.0e-6)
            x, e = features(p, n, h, R, task_for("arctic"))
            scorer = TwoBudgets(x.shape[-1]).eval()
            estimate(scorer, q, choices)
            expected = scorer.utility(*scorer(x, e)).detach()
            torch.testing.assert_close(
                expected, torch.tensor([[c["full"], c["low"]] for c in choices])
            )
            # Reordering round tips does not change the LP.
            perm = [0, 1, 3, 2]
            swapped = features(p[:, perm], n[:, perm], h[:, perm], R, task_for("arctic"))
            torch.testing.assert_close(
                expected, scorer.utility(*scorer(*swapped)), atol=2.0e-5, rtol=2.0e-5
            )
            loss = scorer.objective(x, e, -torch.ones((len(x), 2)))
            self.assertTrue(torch.isfinite(loss))

    def test_local_proposals_and_blind_ranking(self):
        for data, obs, pair in self.scenes:
            q = query(obs, task_for(data), "GPPP", pair)
            parts = proposals(q, 8, 3)
            samples = sample_regions(q, parts, 32, 3)
            self.assertEqual(samples, sample_regions(q, parts, 32, 3))
            self.assertEqual(len(samples), 32)
            for i, c in enumerate(samples):
                ids = c["anchors"]
                for j, k in enumerate(ids):
                    self.assertTrue(eligible(q, j, ids[:j], c["part"])[k])
                c.update(full=i, low=32 - i, rho=1.0e5 - i)
            for key in ("full", "low"):
                plans = shortlist(samples[:8], samples[8:], [], key, controls=True)
                frozen = {k: [physical_id(c) for c in v] for k, v in plans.items()}
                for c in samples:
                    c["rho"] = None
                repeat = shortlist(samples[:8], samples[8:], [], key, controls=True)
                self.assertEqual(
                    frozen, {k: [physical_id(c) for c in v] for k, v in repeat.items()}
                )
                self.assertTrue(all(len(v) <= 8 for v in frozen.values()))
                self.assertEqual(sorted(frozen["base"]), sorted(frozen["rank"]))
                self.assertEqual(len(frozen["combined"]), len(set(frozen["combined"])))
                self.assertEqual(plans["combined"][0][key], max(c[key] for c in samples))
                if any(c["max_distance_mm"] <= 10.0 for c in samples):
                    self.assertTrue(all(c["max_distance_mm"] <= 10.0 for c in plans["local"]))
        self.assertEqual(physical_id({"anchors": [2, 5, 1]}), physical_id({"anchors": [2, 1, 5]}))
        self.assertNotEqual(
            physical_id({"anchors": [2, 5, 1]}), physical_id({"anchors": [1, 5, 2]})
        )

    def test_axis_branch_predictions_and_bounds(self):
        torch.manual_seed(17)
        original = MixedNet(conditional=True).eval()
        torch.manual_seed(17)
        net = MixedNet(conditional=True, axis_support=True).eval()
        for data, obs, pair in self.scenes:
            for prof, flag in (("GPP", False), ("GPPP", True)):
                task = task_for(data, flag)
                q = query(obs, task, prof, pair)
                parts = proposals(q, 8, 3)
                with torch.no_grad():
                    z = net.prepare(q, parts)
                    self.assertTrue(z["axis_proxy"].isfinite().all())
                    self.assertEqual(net.predict(q, parts), original.predict(q, parts))
                    samples = sample_regions(q, parts, 12)
                    ids = torch.tensor([c["anchors"] for c in samples])
                    k = z["pinch"]["lookup"][ids[:, 0]]
                    upper = z["axes"].upper(k, ids[:, 1:])
                    for c, bound in zip(samples, upper):
                        rho_value = score(q, c["anchors"], task, c["part"])
                        self.assertLessEqual(rho_value or 0.0, float(bound) + 2.0e-4)
                    future = z["pinch"]["future"]
                    j = torch.arange(future.shape[1])
                    features = z["axes"].candidates(j, future[0, :, 1:])
                    torch.testing.assert_close(features[j, future[0, :, 0]], z["axis_proxy"][0])
                rows = label(q, task, 3, 2, 3)["candidates"]
                net.zero_grad(set_to_none=True)
                loss, _ = net.supervised(q, rows, 1.0, 8.0, 20.0)
                loss.backward()
                self.assertTrue(loss.isfinite())
                self.assertTrue(
                    all(v.grad.isfinite().all() for v in net.parameters() if v.grad is not None)
                )
        with self.assertRaises(ValueError):
            MixedNet(mechanics=False, axis_support=True)

    def test_search_rounds_share_one_proposal_budget(self):
        torch.manual_seed(93)
        model = MixedNet(conditional=True).eval()
        scorer = TwoBudgets(62).eval()
        for data, obs, pair in self.scenes:
            q = query(obs, task_for(data), "GPP", pair)
            parts = proposals(q, 8, 3)
            args = (model, q, parts, 16, 3, 4, 1.15, 20.0, 8)
            self.assertEqual(draw(*args)[:8], draw(*args, keep=8))
            self.assertEqual(draw(*args, keep=0), [])
            with self.assertRaises(ValueError):
                draw(*args, keep=17)
            raw = sample_regions(q, parts, 16)
            estimate(scorer, q, raw)
            for key in ("full", "low"):
                self.assertEqual(refine(scorer, q, raw, key, count=0), plans(raw, key))
                out = refine(scorer, q, raw, key, count=19, rounds=3)
                pool = list(raw)
                for i, n in enumerate((7, 6, 6)):
                    proposals_i = children(q, pool, key, n, 73 + i)
                    self.assertEqual(len(proposals_i), n)
                    self.assertFalse(
                        set(map(physical_id, pool)) & set(map(physical_id, proposals_i))
                    )
                    estimate(scorer, q, proposals_i)
                    pool.extend(proposals_i)
                self.assertEqual(out, plans(pool, key))
                self.assertEqual(len(raw), 16)
                self.assertTrue(all(len(choices) <= 8 for choices in out.values()))
                with self.assertRaises(ValueError):
                    refine(scorer, q, raw, key, count=2, rounds=3)

    def test_ineligible_does_not_disappear(self):
        row = summarize_candidates(None, [], {})
        self.assertEqual((row["support"], row["beam"], row["cost"]), (0, 0.0, 0))
        self.assertIsNone(row["dbest"])
        self.assertIsNone(selected_pose(None, row))

    def test_neighbor_checks_unchanged_tips_and_transform(self):
        for data, obs, pair in self.scenes:
            task = task_for(data)
            q = query(obs, task, "GPPP", pair)
            parts = proposals(q, 8, 3)
            raw = sample_regions(q, parts, 32)
            for j, r in enumerate(raw):
                r.update(full=float(j), low=float(32 - j))
            for name in ("full", "low"):
                trials = children(q, raw, name, 64, 73)
                self.assertEqual(len(trials), 64)
                self.assertEqual(len(set(map(physical_id, trials))), 64)
                self.assertFalse(set(map(physical_id, trials)) & set(map(physical_id, raw)))
                for c in trials:
                    ids = c["anchors"]
                    self.assertTrue(
                        any(
                            old["part"] == c["part"]
                            and [i for i, (a, b) in enumerate(zip(ids, old["anchors"])) if a != b]
                            == [c["changed"]]
                            for old in raw
                        )
                    )
                    for j, k in enumerate(ids):
                        self.assertTrue(eligible(q, j, ids[:j], c["part"])[k])
                m = summarize_candidates(q, trials[:8], task)
                pose = selected_pose(q, m)
                if pose:
                    grip = pose["gripper"]
                    center = np.array(grip["T_world_from_tcp"])
                    np.testing.assert_allclose(
                        center[:3, 3], np.mean(grip["world_pair_xyz_m"], axis=0), atol=1.0e-7
                    )
                    top = np.asarray(pose["tips"]["world_outward_normal"])
                    np.testing.assert_allclose(np.linalg.norm(top, axis=1), 1.0, atol=1.0e-5)
