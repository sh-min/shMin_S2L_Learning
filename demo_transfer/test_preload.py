"""Force balance, replay and numerical checks under the MuJoCo environment."""

import json
import unittest
import numpy as np
from .preload import solve, bias, LIMIT, MU, FIXED, POLICIES
from .preload_report import ROOT, load, verify
from .direction_report import compare_step
from .preload_testbed import integrate, load_inputs


class StaticEquilibrium(unittest.TestCase):
    def test_tetrahedral_balance(self):
        outward = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0)
        z = -outward
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        R = np.stack((x, np.cross(z, x), z), axis=2)
        arms = outward * 0.032
        required = np.array([0.0, 0.0, 2.0])
        value = solve(arms, R, required)
        self.assertIsNotNone(value)
        self.assertGreater(value["margin_n"], 1.0)
        f = np.array(value["guide_n"])
        w = np.einsum("ijk,ik->ij", R, f)
        np.testing.assert_allclose(w.sum(axis=0), required, atol=1e-7)
        np.testing.assert_allclose(np.cross(arms, w).sum(axis=0), 0, atol=1e-7)
        self.assertTrue(np.all(np.linalg.norm(f[:, :2], axis=1) <= MU * f[:, 2] + 1e-8))
        self.assertLessEqual(f[:, 2].max() + value["margin_n"], LIMIT + 1e-8)
        plan = dict(arms_m=arms, R=R, support_n=required, solution=value)
        verify(plan)
        np.testing.assert_allclose(bias(plan, "mean")[:, 2], f[:, 2].mean())
        np.testing.assert_allclose(bias(plan, "balanced"), f)
        self.assertIsNone(bias(plan, "base"))
        self.assertIsNone(solve(arms, R, required * 100))
        with self.assertRaises(ValueError):
            solve(arms, R[:, :, [1, 0, 2]], required)

    def test_impossible_torque_and_fallback(self):
        arms = np.array([[0.01, 0, 0], [0.01, 0.02, 0], [0.01, -0.02, 0]])
        force = solve(arms, np.repeat(np.eye(3)[None], 3, axis=0), [0, 0, 1])
        self.assertIsNone(force)
        plan = dict(arms_m=arms, solution=force)
        for policy in ("balanced", "mean", "base"):
            self.assertIsNone(bias(plan, policy))
        np.testing.assert_allclose(bias(plan, "five"), [[0, 0, FIXED]] * 3)
        with self.assertRaises(ValueError):
            bias(plan, "missing")


@unittest.skipUnless(
    (ROOT / "paired_frozen/px_5N_250us/summary.json").is_file(), "No private simulations"
)
class SimulationChecks(unittest.TestCase):
    def test_half_step(self):
        rows, diff = compare_step("paired_frozen")
        self.assertEqual(sum(r["n"] for r in rows), 108 * 3 * len(POLICIES))
        self.assertEqual(len(diff), 1)
        self.assertEqual(diff[0]["policy"], "mean")
        self.assertEqual(diff[0]["network"], "original_lp")

    def test_integrate_and_reverse(self):
        _, inputs = load_inputs("paired_frozen")
        plans = [
            json.loads(s) for s in (ROOT / "paired_frozen/bias.jsonl").read_text().splitlines()
        ]
        a = next(
            r
            for r in plans
            if r["method"] == "prn_stats_lp" and r["solution"] and r["solution"]["margin_n"] > 0
        )
        key = (a["id"], a["profile"], a["method"])
        for direction in ("px", "nx"):
            table, _ = load("paired_frozen", direction + "_5N_500us")
            for policy in POLICIES:
                saved = table[key][policy]
                result = integrate(inputs[key[:2]], key[2], a, policy, 5.0, direction, 0.0005)
                for k in ("strict", "prepush", "near", "max_tip_n", "rho"):
                    self.assertEqual(saved[k], result[k])


if __name__ == "__main__":
    unittest.main()
