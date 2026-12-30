from unittest import TestCase

import torch

from mmpose.models.losses.heatmap_loss import OKSHeatmapLoss


class TestOKSHeatmapPrecision(TestCase):
    def evaluate(self, dtype):
        # Use asymmetric heatmaps so that the gradient maximum is unique.
        values = torch.tensor([[0.01, 0.06, 0.11], [0.03, 0.40, 0.22], [0.04, 0.08, 0.05]], dtype=dtype)
        output = values.reshape(1, 1, 3, 3).requires_grad_()
        target = torch.zeros_like(output)
        target[0, 0, 1, 1] = 1
        loss = OKSHeatmapLoss(smoothing_weight=0.05)(output, target)
        loss.backward()
        self.assertEqual(loss.dtype, dtype)
        self.assertEqual(output.grad.dtype, dtype)
        self.assertTrue(torch.isfinite(output.grad).all())
        return loss.detach(), output.grad

    def test_double_matches_single_precision(self):
        reference = self.evaluate(torch.float32)
        result = self.evaluate(torch.float64)
        for single, double in zip(reference, result):
            torch.testing.assert_close(single, double.float(), rtol=1e-5, atol=1e-6)

    def test_double_precision_gradient(self):
        output = torch.tensor([[[[0.1, 0.2], [0.4, 0.3]]]], dtype=torch.float64, requires_grad=True)
        target = torch.zeros_like(output)
        criterion = OKSHeatmapLoss(smoothing_weight=0.05)
        self.assertTrue(torch.autograd.gradcheck(lambda x: criterion(x, target, per_pixel=True), (output,)))
