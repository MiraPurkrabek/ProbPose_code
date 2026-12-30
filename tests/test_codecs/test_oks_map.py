from unittest import TestCase

import numpy as np

from mmpose.codecs.utils.oks_map import generate_probmaps


class TestOKSMap(TestCase):
    def test_fixed_sigma_with_additional_keypoints(self):
        points = np.tile([[[4., 3.]]], (1, 23, 1))
        visible = np.ones((1, 23), dtype=np.float32)
        visible[0, 21] = 0
        maps, weights = generate_probmaps((10, 8), points, visible, sigma=2.)
        reference, _ = generate_probmaps((10, 8), points[:, :17], visible[:, :17], sigma=2.)

        self.assertEqual(maps.shape, (23, 8, 10))
        np.testing.assert_array_equal(maps[:17], reference)
        np.testing.assert_array_equal(weights, visible)
        self.assertFalse(maps[21].any())
        self.assertAlmostEqual(maps[22, 3, 4], 1.)
        self.assertAlmostEqual(maps[22, 3, 5], np.exp(-0.25))

    def test_coco_fallback_uses_per_joint_spread(self):
        points = np.tile([[[4., 3.]]], (1, 17, 1))
        visible = np.ones((1, 17), dtype=np.float32)
        maps, _ = generate_probmaps((64, 64), points, visible, sigma=None)
        self.assertGreater(maps[16, 3, 5], maps[0, 3, 5])
