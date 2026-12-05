import inspect
import unittest

import numpy as np

from machine_learning.src.train_transformer import _threshold_for_macro_f1


class TransformerThresholdTests(unittest.TestCase):
    def test_installed_transformers_supports_warmup_steps(self):
        try:
            from transformers import TrainingArguments
        except ImportError:
            self.skipTest("Optional transformer dependencies are not installed.")

        self.assertIn("warmup_steps", inspect.signature(TrainingArguments).parameters)

    def test_selects_operating_threshold_from_validation_logits(self):
        labels = [0, 0, 1, 1]
        probabilities = np.array([0.1, 0.2, 0.45, 0.6])
        logits = np.column_stack(
            (np.log1p(-probabilities), np.log(probabilities))
        )

        threshold, metrics = _threshold_for_macro_f1(labels, logits)

        self.assertLess(threshold, 0.5)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["false_negative_rate"], 0.0)

    def test_threshold_selection_respects_validation_fpr_target(self):
        probabilities = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.45, 0.8])
        logits = np.column_stack(
            (np.log1p(-probabilities), np.log(probabilities))
        )

        threshold, metrics = _threshold_for_macro_f1(
            [0, 0, 0, 0, 0, 1, 1],
            logits,
        )

        self.assertGreater(threshold, 0.5)
        self.assertLessEqual(metrics["false_positive_rate"], 0.02)
        self.assertTrue(metrics["false_positive_rate_target_met"])

    def test_reports_when_fpr_target_cannot_be_met(self):
        logits = np.asarray(
            [
                [0.0, 1000.0],
                [0.0, 1000.0],
                [np.log(0.6), np.log(0.4)],
                [0.0, 0.0],
            ]
        )

        _, metrics = _threshold_for_macro_f1([0, 0, 1, 1], logits)

        self.assertFalse(metrics["false_positive_rate_target_met"])
        self.assertGreater(metrics["false_positive_rate"], 0.02)

    def test_rejects_single_class_validation_data(self):
        with self.assertRaisesRegex(ValueError, "both classes"):
            _threshold_for_macro_f1([0, 0], np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
