from unittest import TestCase
from unittest.mock import patch

import numpy as np

from mmpose.evaluation.metrics import CocoMetric


class TestVisibilityBalance(TestCase):

    def test_all_labeled_points(self):
        metric = CocoMetric(visibility_balance="all")
        labels = np.array([1, 1, 1, 0, np.nan])
        scores = np.array([0.9, 0.8, 0.2, 0.5, 0.7])

        with patch.object(np.random, "shuffle", side_effect=AssertionError):
            for order in (slice(None), slice(None, None, -1)):
                acc, threshold = metric._do_classification_eval(
                    labels[order], scores[order], force_balance=True
                )
                # Two of three positives and the only negative are correct.
                self.assertAlmostEqual(acc, 5 / 6)
                self.assertEqual(threshold, 0.5)

        # Ordinary accuracy still uses the number of labeled points.
        acc, _ = metric._do_classification_eval(labels, scores, force_balance=False)
        self.assertEqual(acc, 3 / 4)

    def test_ties_and_missing_classes(self):
        metric = CocoMetric(visibility_balance="all")
        labels = np.array([0, 1, 1])
        scores = np.full(3, 0.5)
        self.assertEqual(metric._do_classification_eval(labels, scores, force_balance=True), (0.5, 0.0))
        for value in (0, 1, np.nan):
            labels = np.full(3, value)
            self.assertEqual(metric._do_classification_eval(labels, scores, force_balance=True), (-1, -1))

    def test_default_samples_both_classes(self):
        with patch.object(np.random, "shuffle") as shuffle:
            CocoMetric()._do_classification_eval(np.array([0, 0, 1]), np.array([0.1, 0.9, 0.7]), force_balance=True)
            self.assertEqual(shuffle.call_count, 2)

    def test_invalid_mode(self):
        with self.assertRaisesRegex(ValueError, "visibility_balance"):
            CocoMetric(visibility_balance="unknown")
