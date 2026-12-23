"""Paired initial conditions and coordinate conventions of the axis branch."""

import unittest
import torch
import numpy as np
from .axis_decoder import AxisDecoder, PreviewOnly, edge_statistics
from .test_network import PILOT, ROOT
from .teacher import network_wrench
from .model import ContactNet
from .moment import round_tip_axes


class AxisDecoderTests(unittest.TestCase):
    def test_normalized_center_and_radius(self):
        torch.manual_seed(4)
        p = 0.05 * torch.randn(16, 4, 3, dtype=torch.float64)
        n = torch.nn.functional.normalize(p, dim=-1)
        o = np.array([0.013, 0.032, -0.05])
        r = 0.14
        base = round_tip_axes(p, n, PILOT)
        task = dict(
            PILOT, w_ext=network_wrench(PILOT["w_ext"], o, r), ED=network_wrench(PILOT["ED"], o, r)
        )
        alt = round_tip_axes((p - torch.tensor(o)) / r, n, task)
        torch.testing.assert_close(base[0], alt[0], rtol=1e-7, atol=1e-7)
        torch.testing.assert_close(base[1], alt[1], rtol=1e-7, atol=1e-7)

    def test_duplicates_and_context_symmetry(self):
        torch.manual_seed(4)
        for k in (3, 4):
            p = torch.randn(20, k, 3)
            p[0] = 0
            p[1, 1] = p[1, 0]
            n = torch.nn.functional.normalize(torch.randn_like(p), dim=-1)
            a = edge_statistics(p, n, PILOT)
            self.assertEqual(a.shape, (20, 50))
            self.assertTrue(torch.isfinite(a).all())
            self.assertEqual(a[0, -1], 0.0)
            perm = list(reversed(range(k - 1))) + [k - 1]
            torch.testing.assert_close(
                a, edge_statistics(p[:, perm], n[:, perm], PILOT), atol=1e-6, rtol=1e-5
            )

    @unittest.skipUnless(
        (ROOT / "runs/hot3d_study/conditional/train/manifest.json").exists(), "No matched teacher"
    )
    def test_initial_model_and_gradient(self):
        from demo_transfer.conditional_model import Population

        data = Population("train")

        def fresh(cls):
            torch.manual_seed(17)
            return cls().eval()

        ahead = fresh(lambda: ContactNet(relational=True, closure=True, lookahead=True))
        preview = fresh(PreviewOnly)
        axis = fresh(AxisDecoder)
        for name, tensor in ahead.state_dict().items():
            if not name.startswith("complete."):
                torch.testing.assert_close(preview.state_dict()[name], tensor)
        for p in ("PPP", "PPPP"):
            idx = next(i for i, (_, q) in enumerate(data.index) if q == p)
            _, sample, targets = data.item(idx)
            m = [ahead, preview, axis]
            states = [net.prepare(sample["q"], [sample["part"]]) for net in m]
            labels = torch.tensor([targets[0]["anchors"]])
            prev = [None] * 3
            loss = 0.0
            for j in range(len(p)):
                prob = []
                for k, net in enumerate(m):
                    lp, prev[k] = net.step(
                        states[k], torch.zeros(1, dtype=torch.long), j, labels[:, :j], prev[k]
                    )
                    prob.append(lp)
                torch.testing.assert_close(prob[0], prob[2], atol=2e-6, rtol=2e-6)
                if j < len(p) - 1:
                    torch.testing.assert_close(prob[0], prob[1])
                else:
                    # Masked sites have -inf log probability in both arms.
                    for v in prob:
                        self.assertFalse(torch.isnan(v).any())
                        self.assertFalse(torch.isposinf(v).any())
                    valid = torch.isfinite(prob[0])
                    self.assertTrue(torch.equal(valid, torch.isfinite(prob[1])))
                    self.assertGreater(
                        float((prob[0][valid] - prob[1][valid]).detach().abs().max()), 0.0
                    )
                loss = loss - prob[2][0, labels[0, j]]
            axis.zero_grad(set_to_none=True)
            loss.backward()
            for module in (axis.preview.axis, axis.complete.axis):
                self.assertGreater(float(module[-1].weight.grad.norm()), 0.0)
                self.assertTrue(torch.isfinite(module[-1].weight.grad).all())


if __name__ == "__main__":
    unittest.main()
