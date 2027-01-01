from unittest import TestCase

import numpy as np

from mmpose.codecs.probmap import ProbMap
from mmpose.codecs.utils.oks_map import generate_probmaps


class TestProbMapWeights(TestCase):
    def test_weights_after_float32_conversion(self):
        # The far point has a positive double-precision tail, but it
        # vanishes when stored in the float32 target.
        points = np.array([[[-12., 3.], [-2., 3.], [4., 3.], [4., 3.]]])
        visible = np.array([[1., 1., 1., 0.]], dtype=np.float32)
        maps, weights = generate_probmaps((10, 8), points, visible, sigma=0.55)

        self.assertEqual(maps.dtype, np.float32)
        self.assertEqual(weights.dtype, visible.dtype)
        np.testing.assert_array_equal(weights, [[0, 1, 1, 0]])
        np.testing.assert_array_equal(weights[0], maps.max(axis=(1, 2)) > 0)
        np.testing.assert_array_equal(visible, [[1, 1, 1, 0]])

    def test_crop_with_per_joint_sigmas(self):
        codec = ProbMap(input_size=(192, 256), heatmap_size=(48, 64), sigma=-1)
        points = np.array([[[-60., 120.], [-4., 120.], [96., 120.]]], dtype=np.float32)
        encoded = codec.encode(points)

        np.testing.assert_array_equal(encoded["in_image"], [[False, False, True]])
        np.testing.assert_array_equal(encoded["keypoint_weights"], [[0, 1, 1]])
        self.assertFalse(encoded["heatmaps"][0].any())
        self.assertTrue(encoded["heatmaps"][1].any())
