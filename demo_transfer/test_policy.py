from unittest import TestCase
from demo_transfer.beam_tradeoff import best
from demo_transfer.elastic_rank import choose


class TestBeamPriorities(TestCase):
    def test_right_at_threshold_and_zero(self):
        items = [
            dict(rho=3.0, max_distance_mm=10.00001),
            dict(rho=None, max_distance_mm=0.0),
            dict(rho=0.0, max_distance_mm=10.0),
            dict(rho=0.0, max_distance_mm=5.0),
        ]
        self.assertEqual(best(items, False), 0)
        self.assertEqual(best(items, True), 2)
        self.assertEqual(best(items[:2], True), 0)
        self.assertEqual(best(items[1:2], True), 0)

    def test_bounds(self):
        for x in [
            [],
            [dict(rho=1.0, max_distance_mm=1.0)] * 9,
            [dict(rho=-1.0, max_distance_mm=1.0)],
        ]:
            with self.assertRaises(ValueError):
                best(x, False)

    def test_stiffness_and_nominal(self):
        items = [
            dict(gravity=r, max_distance_mm=d, linear=dict(held=h, directions=k, mean=z))
            for r, d, h, k, z in [
                (4.0, 20.0, False, 0, -1.0),
                (2.0, 1.0, True, 3, 0.4),
                (1.0, 4.0, True, 4, 0.3),
                (None, 1.0, True, 6, 0.5),
            ]
        ]
        self.assertEqual(choose(items, "gravity", False), 0)
        self.assertEqual(choose(items, "gravity", True), 1)
        self.assertEqual(choose(items, "elastic", False), 2)
        self.assertEqual(choose(items, "elastic", True), 2)
        self.assertEqual(choose(items[3:], "elastic", True), 0)
