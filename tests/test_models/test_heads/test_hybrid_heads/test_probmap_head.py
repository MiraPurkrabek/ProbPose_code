from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from mmpose.models.heads.hybrid_heads.probmap_head import ProbMapHead


class TestProbMapHead(TestCase):
    def setUp(self):
        self.head = ProbMapHead(
            in_channels=8,
            out_channels=17,
            deconv_out_channels=(8, 8),
            deconv_kernel_sizes=(4, 4),
            keypoint_loss=dict(type="OKSHeatmapLoss", use_target_weight=True),
            decoder=dict(type="ProbMap", input_size=(192, 256), heatmap_size=(48, 64)),
        )

    def test_error_targets_are_tensors(self):
        maps = torch.zeros(1, 17, 64, 48)
        maps[:, :, 16, 16] = 1
        errors = self.head._error_from_heatmaps(maps, maps)
        self.assertIsInstance(errors, torch.Tensor)
        self.assertEqual(errors.shape, (1, 17))
        self.assertTrue(torch.all(errors == 0))

    def test_no_annotated_keypoints_in_crop(self):
        self.head.freeze_error = True
        annotated = np.zeros((1, 17))
        annotated[:, -2:] = 1
        sample = SimpleNamespace(
            gt_fields=SimpleNamespace(heatmaps=torch.zeros(17, 64, 48)),
            gt_instances=SimpleNamespace(
                keypoints_visible=annotated,
                keypoints_visibility=annotated,
                in_image=~annotated.astype(bool),
            ),
            gt_instance_labels=SimpleNamespace(keypoint_weights=torch.zeros(1, 17)),
        )
        metrics = self.head.loss((torch.randn(1, 8, 16, 12),), [sample])
        self.assertEqual(metrics["mae_oks"].item(), 0)
        self.assertEqual(metrics["mae_err"].item(), 0)
        self.assertEqual(metrics["mae_valid_keypoints"].item(), 0)

    def test_mae_excludes_masked_points(self):
        dt = torch.tensor([[0.5, 0.25], [0.75, 0.0]])
        gt = torch.tensor([[0.0, 0.75], [0.5, 1.0]])
        mask = torch.tensor([[True, False], [True, False]])
        self.assertEqual(self.head.get_mae(dt, gt, mask).item(), 0.375)
