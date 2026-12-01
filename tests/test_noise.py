"""Regression coverage for the validation perturbation and pairing."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluate_noise import evaluate_paired_noise, perturb, unit_noise


class Capture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, waves):
        self.inputs.append(waves.clone())
        return torch.zeros((len(waves), 5), dtype=waves.dtype)


class NoiseTests(unittest.TestCase):
    def test_noise_has_requested_snr_per_beat_and_lead(self):
        waves = torch.arange(1, 2 * 2 * 216 + 1, dtype=torch.float32).reshape(2, 2, 216)
        noise = unit_noise(waves.shape, np.random.default_rng(4))
        torch.testing.assert_close(noise.mean(dim=-1), torch.zeros((2, 2)), atol=1e-6, rtol=0)
        mixed = perturb(waves, noise, 6)
        snr = 10 * torch.log10(waves.square().mean(dim=-1) / (mixed - waves).square().mean(dim=-1))
        torch.testing.assert_close(snr, torch.full((2, 2), 6.0), atol=1e-5, rtol=0)

    def test_noisy_inputs_are_paired_across_models(self):
        a, b = Capture(), Capture()
        waves = torch.linspace(-1, 1, 216).repeat(5, 2, 1)
        labels = torch.arange(5)
        clean = np.zeros((5, 5), dtype=np.int64)
        clean[:, 0] = 1
        with patch("evaluate_noise.LEVELS_DB", (6, 0)), patch("evaluate_noise.SEEDS", (8, 9)):
            trials = evaluate_paired_noise({"a": a, "b": b}, waves, labels, {"a": clean, "b": clean}, 3)
        self.assertEqual(len(trials), 8)
        self.assertEqual(len(a.inputs), 8)
        for left, right in zip(a.inputs, b.inputs, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
