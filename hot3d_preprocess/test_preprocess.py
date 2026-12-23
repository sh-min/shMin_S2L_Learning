"""Unit tests plus an integration check using the first available clip of each device."""
from pathlib import Path
import unittest

import numpy as np

from .clips import annotations, modes, pack, process_clip
from .geometry import hands_world

ROOT = Path(__file__).resolve().parent.parent


class TestPreprocess(unittest.TestCase):
    def test_frame_modes(self):
        # 0 none, 1 left, 2 right, 3 both same, 4 both different, 5 mixed
        index = np.array([0, 1, 2, 3, 4, 4, 5, 5])
        active = np.zeros((len(index), 12), bool)
        active[[1, 3, 4, 6], 0] = True
        active[[2, 3, 5, 6, 7], 11] = True
        np.testing.assert_array_equal(modes(index, active, 6), np.arange(6))

    def test_empty(self):
        data = pack([], 3, np.empty(0, np.uint8))
        np.testing.assert_array_equal(data["offsets"], np.zeros(4))
        self.assertEqual(data["contact_xyz"].shape, (0, 3))
        self.assertFalse(data["active_mask"].any())
        self.assertFalse(modes(np.empty(0, int), np.zeros((0, 12), bool), 1).any())

    def test_real_clips(self):
        base = ROOT / "datasets/hot3d"
        for split in ("train_aria", "train_quest3"):
            with self.subTest(split=split):
                files = sorted((base / split).glob("*.tar"))
                if not files:
                    self.skipTest(f"{split} not downloaded")
                path = files[0]
                settings = dict(stride=1, distance_mm=5, max_dot=-0.3, min_vertices=3)
                d = process_clip(path, base / "object_models", settings)
                shape, _, _, hands, _ = annotations(path, settings["stride"])
                verts, normals, present, _ = hands_world(shape, hands)
                offsets = d["offsets"]
                self.assertEqual(len(offsets), len(d["object_id"]) + 1)
                self.assertEqual(offsets[-1], len(d["contact_xyz"]))
                self.assertTrue((np.diff(offsets) >= 0).all())
                row = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
                frame = d["frame_index"][row]
                side, vertex = d["hand_id"], d["vertex_id"]
                self.assertTrue(present[frame, side].all())
                counts = np.bincount(row * 2 + side)
                self.assertTrue((counts[counts > 0] >= 3).all())
                recon = np.zeros_like(d["active_mask"])
                recon[row, 6 * side + d["unit_id"]] = True
                np.testing.assert_array_equal(recon, d["active_mask"])
                t = d["T_world_from_object"][row]
                rot = t[:, :3, :3]
                world = np.einsum("nij,nj->ni", rot, d["hand_xyz"]) + t[:, :3, 3]
                world_n = np.einsum("nij,nj->ni", rot, d["hand_normal"])
                np.testing.assert_allclose(world, verts[frame, side, vertex], atol=1e-6)
                np.testing.assert_allclose(world_n, normals[frame, side, vertex], atol=1e-6)
                dist = np.linalg.norm(d["contact_xyz"] - d["hand_xyz"], axis=1)
                np.testing.assert_allclose(dist, d["distance_m"], atol=1e-7)
                self.assertTrue((dist <= 0.0050001).all())
                self.assertTrue((d["normal_dot"] <= -0.299999).all())
                np.testing.assert_allclose(np.linalg.norm(d["contact_normal"], axis=1), 1, atol=1e-6)
                _, _, missing, _ = hands_world(shape, [{}, {"left": None}])
                self.assertFalse(missing.any())
