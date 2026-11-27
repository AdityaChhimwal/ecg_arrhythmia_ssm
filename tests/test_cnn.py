from importlib.util import find_spec
from pathlib import Path
import unittest


@unittest.skipUnless(find_spec("torch"), "Install requirements-cnn.txt to exercise PyTorch")
class BeatCNNTests(unittest.TestCase):
    def test_two_lead_batch_produces_trainable_logits(self):
        import torch

        from train_cnn import BeatCNN

        model = BeatCNN()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 8933)
        output = model(torch.randn(3, 2, 216))
        self.assertEqual(tuple(output.shape), (3, 5))
        torch.nn.functional.cross_entropy(output, torch.tensor([0, 2, 4])).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_development_loader_rejects_test_split(self):
        from train_cnn import load_development_fold

        with self.assertRaisesRegex(ValueError, "train and validation only"):
            load_development_fold(Path("."), [], "test")
