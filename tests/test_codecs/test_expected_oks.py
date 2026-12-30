from unittest import TestCase

import numpy as np

from mmpose.codecs.utils.post_processing import get_heatmap_expected_value


class TestExpectedOKS(TestCase):
    def test_batch_matches_individual_decoding(self):
        heatmaps = np.zeros((2, 3, 11, 13), dtype=np.float32)
        for b in range(2):
            for k in range(3):
                heatmaps[b, k, 3 + 3 * b, 3 + 2 * k] = (1 + b * 3 + k) / 8
        batched = get_heatmap_expected_value(heatmaps, return_heatmap=True)
        single = [get_heatmap_expected_value(h, return_heatmap=True) for h in heatmaps]
        for result, expected in zip(batched, zip(*single)):
            np.testing.assert_allclose(result, np.stack(expected))
        np.testing.assert_allclose(batched[1], heatmaps.max(axis=(-2, -1)))

    def test_singleton_batch_keeps_explicit_batch_axis(self):
        heatmaps = np.ones((1, 2, 9, 12), dtype=np.float32)
        locs, scores, maps = get_heatmap_expected_value(heatmaps, return_heatmap=True)
        self.assertEqual(locs.shape, (1, 2, 2))
        self.assertEqual(scores.shape, (1, 2))
        self.assertEqual(maps.shape, heatmaps.shape)

    def test_unbatched_peak_and_score(self):
        heatmaps = np.zeros((1, 8, 10), dtype=np.float32)
        heatmaps[0, 4, 6] = 0.75
        locs, scores = get_heatmap_expected_value(heatmaps)
        np.testing.assert_allclose(locs, [[6, 4]])
        np.testing.assert_allclose(scores, [0.75])
