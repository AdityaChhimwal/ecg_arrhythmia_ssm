import unittest
import numpy as np
from audit_errors import summarize


class ErrorAuditTests(unittest.TestCase):
    def test_paired_groups_partition_the_same_beats(self):
        labels = np.array([0, 1, 2, 3])
        clean = np.eye(5)[[0, 0, 2, 0]] * .8 + .04
        noisy = np.eye(5)[[1, 1, 2, 4]] * .9 + .02
        result = summarize(labels, clean, noisy)
        self.assertEqual([result[k] for k in ("correct_to_wrong", "wrong_to_correct",
                                             "correct_to_correct", "wrong_to_wrong")], [1, 1, 1, 1])
        self.assertEqual(result["new_errors_with_score_increase"], 1)

    def test_high_score_wrong_is_not_a_paired_increase(self):
        labels = np.array([0])
        clean = np.array([[.99, .0025, .0025, .0025, .0025]])
        noisy = np.array([[.01, .96, .01, .01, .01]])
        result = summarize(labels, clean, noisy)
        self.assertEqual(result["wrong_at_score_ge_95"], 1)
        self.assertEqual(result["new_errors_with_score_increase"], 0)
        self.assertLess(result["mean_score_change_on_new_errors"], 0)

    def test_no_error_population_is_undefined_not_zero_confidence(self):
        result = summarize(np.array([0]), np.array([[1., 0, 0, 0, 0]]))
        self.assertIsNone(result["mean_wrong_score"])
        self.assertIsNone(result["mean_score_change_on_new_errors"])
        self.assertEqual(result["errors"], 0)

    def test_invalid_probabilities_are_rejected(self):
        with self.assertRaises(ValueError):
            summarize(np.array([0]), np.ones((1, 5)))

