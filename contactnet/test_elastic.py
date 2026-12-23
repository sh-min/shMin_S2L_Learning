import unittest
import numpy as np
from .elastic import response, stability


class TestElastic(unittest.TestCase):
    def setUp(self):
        self.n = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], float)
        self.r = self.n * 0.04

    def test_nominal_and_weight(self):
        w = np.zeros((2, 6))
        w[1, 5] = -4.0
        q = response(self.r, self.n, w)
        self.assertEqual(q["rank"], 6)
        np.testing.assert_allclose(q["normal"], 5.0)
        np.testing.assert_allclose(q["tangent"][1], 1.0)
        np.testing.assert_allclose(q["displacement"][1, -1], -1 / 6000)
        np.testing.assert_allclose(q["reactions"].sum(1), -w[:, 3:], atol=1e-7)
        np.testing.assert_allclose(np.cross(self.r, q["reactions"]).sum(1), -w[:, :3], atol=1e-7)
        self.assertTrue(stability(self.r, self.n, 4.0)["held"])
        self.assertFalse(stability(self.r, self.n, 25.0)["held"])

    def test_frame_and_site_permutation(self):
        rng = np.random.default_rng(552)
        w = rng.normal(size=(9, 6))
        w[:, :3] *= 0.04
        n = self.n + 0.03 * rng.normal(size=self.n.shape)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        r = self.r + rng.normal(size=self.r.shape) * 0.003
        q = response(r, n, w)
        U, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        s = [2, 0, 3, 1]
        y = response(r[s] @ U, n[s] @ U, (w.reshape(-1, 2, 3) @ U).reshape(-1, 6))
        np.testing.assert_allclose(y["reactions"], q["reactions"][:, s] @ U, atol=1e-9)
        np.testing.assert_allclose(np.cross(r, q["reactions"]).sum(1), -w[:, :3], atol=1e-8)
        np.testing.assert_allclose(q["reactions"].sum(1), -w[:, 3:], atol=1e-8)

    def test_rank_deficient(self):
        d = stability(np.zeros_like(self.r), self.n, 1.0)
        self.assertEqual(d["directions"], 0)
        self.assertFalse(d["held"])
        with self.assertRaises(ValueError):
            stability(self.r, -self.n * 2, 2.0)
