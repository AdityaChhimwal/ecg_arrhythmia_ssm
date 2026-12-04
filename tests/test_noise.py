"""Regression coverage for the validation perturbation and pairing."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluate_noise import CLASSES, evaluate_paired_noise, perturb, run, unit_noise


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

    def test_output_records_the_reference_and_weights_used_by_the_sweep(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        manifest = root / "manifest.csv"
        manifest.write_text("split,record_id,patient_id\nvalidation,101,101\n", encoding="utf-8")
        protocol = {"manifest_sha256": sha256(manifest.read_bytes()).hexdigest(), "classes": list(CLASSES)}
        (root / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
        reference = root / "validation.json"
        checkpoint = root / "cnn.pt"
        output = root / "noise_validation.json"
        clean = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        clean[:, 0] = 1
        reference.write_text(json.dumps({**protocol, "models": {"cnn": {"confusion": clean.tolist()}}}),
                             encoding="utf-8")
        torch.save(Capture().state_dict(), checkpoint)
        original_reference = sha256(reference.read_bytes()).hexdigest()
        original_checkpoint = sha256(checkpoint.read_bytes()).hexdigest()
        args = SimpleNamespace(cache=root, checkpoints=root, manifest=manifest, reference=reference,
                               output=output, batch_size=5, threads=1)

        def replace_files_during_sweep(*values):
            reference.write_text("{}", encoding="utf-8")
            checkpoint.write_bytes(b"replaced checkpoint")
            return evaluate_paired_noise(*values)

        waves = torch.linspace(-1, 1, 216).repeat(5, 2, 1)
        with (patch("evaluate_noise.check_manifest"), patch("evaluate_noise.ARCHITECTURES", ("cnn",)),
              patch("evaluate_noise.build_model", return_value=Capture()),
              patch("evaluate_noise.load_development_fold", return_value=(waves, torch.arange(5))),
              patch("evaluate_noise.LEVELS_DB", (0,)), patch("evaluate_noise.SEEDS", (8,)),
              patch("evaluate_noise.evaluate_paired_noise", side_effect=replace_files_during_sweep)):
            run(args)
        result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(result["reference_sha256"], original_reference)
        self.assertEqual(result["checkpoint_sha256"], {"cnn": original_checkpoint})

    def test_noise_output_cannot_overwrite_the_clean_reference(self):
        path = Path("outputs/validation.json")
        with self.assertRaisesRegex(ValueError, "different path from the clean reference"):
            run(SimpleNamespace(reference=path, output=path, batch_size=128, threads=4))


if __name__ == "__main__":
    unittest.main()
