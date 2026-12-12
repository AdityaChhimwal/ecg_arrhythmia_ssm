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

    def test_panel_replay_matches_full_record_and_expected_scores(self):
        import json
        from unittest.mock import patch

        from panel_demo import presentation_result, replay_panel_beat

        root = Path(__file__).resolve().parents[1]
        args = (root / "outputs/cnn/beat_cnn.pt", root / "evidence/error-audit/replay.json")
        with patch("builtins.input", return_value="") as prompt, patch("builtins.print"):
            live = replay_panel_beat(root / "outputs/panel/record101.npz", *args, present=True)
        prompt.assert_called_once()
        full = replay_panel_beat(root / "outputs/beats/validation/101.npz", *args)
        expected = json.loads((root / "evidence/panel_demo.json").read_text())
        for result in (live, full):
            for field in ("reference_symbol", "target_class", "predicted_class", "model_input_shape"):
                self.assertEqual(result[field], expected[field])
            for label, score in expected["softmax_scores"].items():
                self.assertAlmostEqual(result["softmax_scores"][label], score, places=5)
        self.assertIn("Incorrect", presentation_result(live))
        self.assertIn("97.53%", presentation_result(live))

    def test_panel_rejects_modified_waveform(self):
        import tempfile
        import numpy as np
        from panel_demo import read_beat

        root = Path(__file__).resolve().parents[1]
        with np.load(root / "outputs/panel/record101.npz", allow_pickle=False) as source:
            data = dict(source)
        data["x"][0, 0, 0] += 1
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "changed.npz"
            np.savez(changed, **data)
            with self.assertRaisesRegex(ValueError, "frozen record"):
                read_beat(changed)
