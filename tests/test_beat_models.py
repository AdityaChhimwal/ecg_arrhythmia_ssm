import unittest

import torch

from beat_models import build_model, selective_scan


class BeatModelChecks(unittest.TestCase):
    def test_scan_agrees_with_sequential_output_and_gradients(self):
        decay = torch.linspace(0.2, 0.8, 7, dtype=torch.float64).reshape(1, 7, 1).requires_grad_()
        update = torch.linspace(-2, 3, 7, dtype=torch.float64).reshape(1, 7, 1).requires_grad_()
        state = torch.zeros_like(update[:, 0])
        expected = []
        for a, b in zip(decay.unbind(dim=1), update.unbind(dim=1), strict=True):
            state = a * state + b
            expected.append(state)
        expected = torch.stack(expected, dim=1)
        actual = selective_scan(decay, update)
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(
            torch.autograd.grad(actual.square().sum(), (decay, update)),
            torch.autograd.grad(expected.square().sum(), (decay, update)),
            strict=True,
        ):
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_models_have_five_logits_and_finite_gradients(self):
        torch.set_num_threads(2)
        wave = torch.linspace(-1, 1, 4 * 2 * 216).reshape(4, 2, 216)
        for kind in ("cnn", "mamba", "transformer", "cnn_mamba"):
            with self.subTest(kind=kind):
                model = build_model(kind)
                scores = model(wave)
                self.assertEqual(tuple(scores.shape), (4, 5))
                scores.square().mean().backward()
                self.assertTrue(torch.isfinite(scores).all())
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
