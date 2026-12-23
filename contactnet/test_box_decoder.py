"""Physics, initialization and masking tests for the affine-response descriptor."""

import unittest
import numpy as np
import torch
from .test_network import PILOT, ROOT
from .teacher import network_wrench
from .model import ContactNet
from .axis_decoder import AxisDecoder
from .box_decoder import BoxDecoder
from .box_features import slack_features
from .quality import describe


def task(x, d=PILOT):
    return dict(d, w_ext=x.new_tensor(d["w_ext"]), ED=x.new_tensor(d["ED"]))


class BoxFeatures(unittest.TestCase):
    def test_linear_rate(self):
        # At normal preload 0.60, a two-sided unit tangent perturbation of
        # radius r eats r of friction slack. Normal disturbances add 0.5 r.
        n = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float64)
        f = torch.zeros_like(n)
        r = n.new_tensor([[[[0.0, 1.0, 0.0]], [[0.5, 0.0, 0.0]]]])
        feat = slack_features(n, f, n, r, 0.6)
        mu = 0.6 * np.cos(np.pi / 8.0)
        expected = n.new_tensor([0.6 * mu, 0.4, 0.6 * mu / (1.0 + 0.5 * mu), 0.8])
        torch.testing.assert_close(feat[0, 0, 4:8], expected)
        torch.testing.assert_close(feat, slack_features(n, f, n, -r.flip(1), 0.6))
        with self.assertRaises(ValueError):
            slack_features(n, f, n, r[:, 0], 0.6)

    def test_physical_frame_and_boxes(self):
        torch.manual_seed(5)
        for k in (3, 4):
            p = torch.randn(20, k, 3, dtype=torch.float64) * 0.05
            n = torch.nn.functional.normalize(p, dim=-1)
            t = task(p)
            base, box = describe(p, n, t, "closure_box")
            self.assertEqual(tuple(box.shape), (20, 48))
            torch.testing.assert_close(base, describe(p, n, t, "closure"), atol=0, rtol=0)
            d = np.array([0.001, 0.002, -0.021])
            radius = 0.114
            cfg = dict(
                PILOT,
                w_ext=network_wrench(PILOT["w_ext"], d, radius),
                ED=network_wrench(PILOT["ED"], d, radius),
            )
            a, b = describe((p - p.new_tensor(d)) / radius, n, task(p, cfg), "closure_box")
            torch.testing.assert_close(base, a, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(box, b, rtol=1e-6, atol=1e-7)
            perm = list(range(k - 1))[::-1] + [k - 1]
            permuted = describe(p[:, perm], n[:, perm], t, "closure_box")[1]
            torch.testing.assert_close(box, permuted, rtol=1e-6, atol=1e-7)
            padded = dict(t, ED=torch.cat([t["ED"], torch.zeros_like(t["ED"])], 1))
            torch.testing.assert_close(box, describe(p, n, padded, "closure_box")[1])
            a2, b2 = describe(p, n, dict(t, ED=2 * t["ED"]), "closure_box")
            torch.testing.assert_close(a2, base)
            self.assertFalse(torch.equal(box, b2))
            p[:] = 0
            zeros = describe(p, n, t, "closure_box")[1]
            self.assertTrue(torch.isfinite(zeros).all())

    @unittest.skipUnless(
        (ROOT / "runs/hot3d_study/conditional/train/manifest.json").exists(), "Local labels needed"
    )
    def test_initial_logits_and_gradients(self):
        from demo_transfer.conditional_model import Population

        data = Population("train")
        for use_axes in (False, True):
            torch.manual_seed(17)
            base = (
                AxisDecoder()
                if use_axes
                else ContactNet(relational=True, closure=True, lookahead=True)
            )
            torch.manual_seed(17)
            net = BoxDecoder(axes=use_axes)
            for p in ("PPP", "PPPP"):
                idx = next(i for i, (_, name) in enumerate(data.index) if name == p)
                case, item, targets = data.item(idx)
                q = item["q"]
                groups = [item["part"]]
                net.zero_grad(set_to_none=True)
                state = [m.prepare(q, groups) for m in (base, net)]
                ids = torch.tensor([targets[0]["anchors"]])
                loss = 0.0
                caches = [None, None]
                for j in range(len(p)):
                    logps = []
                    for index, m in enumerate([base, net]):
                        lp, caches[index] = m.step(
                            state[index],
                            torch.zeros(1, dtype=torch.long),
                            j,
                            ids[:, :j],
                            caches[index],
                        )
                        logps.append(lp)
                    torch.testing.assert_close(*logps, atol=1e-6, rtol=1e-6)
                    loss = loss - logps[1][0, ids[0, j]]
                loss.backward()
                for branch in [net.preview.load, net.complete.load]:
                    grad = branch[-1].weight.grad
                    self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)


if __name__ == "__main__":
    unittest.main()
