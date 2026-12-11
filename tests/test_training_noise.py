"""Check the optional training perturbations without changing cached inputs."""
import unittest
import numpy as np
import torch
from compare_models import augment_training_batch


class TrainingNoiseTests(unittest.TestCase):
    def test_mixture_has_the_declared_snr_and_leaves_original_data_intact(self):
        waves = torch.linspace(-1, 1, 216).repeat(32, 2, 1)
        before = waves.clone()
        mixed = augment_training_batch(waves, np.random.default_rng(20361127))
        torch.testing.assert_close(waves, before, atol=0, rtol=0)
        power = (mixed-waves).square().mean(dim=-1)
        clean = power.sum(dim=-1) == 0
        self.assertGreater(int(clean.sum()), 0)
        self.assertGreater(int((~clean).sum()), 0)
        levels = 10*torch.log10(waves[~clean].square().mean(dim=-1)/power[~clean])
        allowed = torch.tensor([0., 6., 12., 24.])
        self.assertLess(float((levels[..., None]-allowed).abs().min(dim=-1).values.max()), 1e-4)

    def test_separate_model_generators_replay_identical_training_inputs(self):
        waves = torch.linspace(-1, 1, 216).repeat(8, 2, 1)
        a,b=np.random.default_rng(20361127),np.random.default_rng(20361127)
        for _ in range(3):
            torch.testing.assert_close(augment_training_batch(waves,a),augment_training_batch(waves,b),atol=0,rtol=0)


if __name__ == "__main__":
    unittest.main()
