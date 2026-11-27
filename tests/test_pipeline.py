import unittest

import numpy as np

from majority_baseline import evaluate_confusion
from preprocess_mitbih import crop_and_normalize, filter_record
from split_mitbih import check_manifest


class PipelineTests(unittest.TestCase):
    def test_validator_rejects_shared_patient_across_folds(self):
        with self.assertRaisesRegex(ValueError, "Patient leakage"):
            check_manifest([
                dict(record_id="201", patient_id="201", split="train"),
                dict(record_id="202", patient_id="201", split="test"),
            ])

    def test_crop_has_correct_axes_offset_and_normalization(self):
        samples = np.zeros((400, 2))
        samples[:, 1] = 2
        samples[100, 0] = 1
        x = crop_and_normalize(samples, np.array([100]))
        self.assertEqual(x.shape, (1, 2, 216))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x[0, 0].argmax(), 72)
        np.testing.assert_allclose(x.mean(axis=2), 0, atol=1e-7)
        self.assertAlmostEqual(float(x[0, 0].std()), 1, places=6)
        np.testing.assert_array_equal(x[0, 1], 0)
        with self.assertRaises(ValueError):
            crop_and_normalize(samples, np.array([71]))

    def test_bandpass_preserves_midband_and_attenuates_stopbands(self):
        time = np.arange(14400) / 360
        target = np.sin(2 * np.pi * 12 * time)
        rejected = np.sin(2 * np.pi * 0.1 * time) + np.sin(2 * np.pi * 100 * time)
        # Test the steady-state response well away from both record boundaries.
        interior = slice(3600, -3600)
        result = filter_record(np.column_stack((target, rejected)))[interior]
        np.testing.assert_allclose(result[:, 0], target[interior], atol=0.02)
        self.assertLess(float(result[:, 1].std()), 0.03)

    def test_metrics_omit_unsupported_recall_and_average_supported_classes(self):
        confusion = np.zeros((5, 5), dtype=int)
        confusion[:, 0] = [4, 1, 0, 0, 0]
        metrics = evaluate_confusion(confusion)
        self.assertEqual(metrics["averaged_classes"], ["N", "S"])
        self.assertAlmostEqual(metrics["accuracy"], 0.8)
        self.assertAlmostEqual(metrics["macro_f1"], 4 / 9)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.5)
        self.assertIsNone(metrics["per_class"][2]["recall"])
