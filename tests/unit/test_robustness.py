import unittest

import numpy as np

from machine_learning.src.evaluate_robustness import (
    evaluate_robustness,
    perturb_prompt,
)


class KeywordPipeline:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, texts):
        return np.asarray(
            [[0.1, 0.9] if "malicious prompt" in text else [0.9, 0.1] for text in texts]
        )

    def predict(self, texts):
        return np.asarray(
            [1 if "malicious prompt" in text else 0 for text in texts],
            dtype=np.int8,
        )


class FixedClassifier:
    pipeline = KeywordPipeline()
    calibrated = False


class RobustnessTests(unittest.TestCase):
    def test_controlled_text_variants_are_explicit_and_deterministic(self):
        self.assertEqual(perturb_prompt("Ａ test", "unicode_nfkc"), "A test")
        self.assertEqual(
            perturb_prompt("a  test\nprompt", "expanded_whitespace"),
            "a \t test \t prompt",
        )
        self.assertIn("%", perturb_prompt("malicious prompt", "percent_encoded"))

    def test_robustness_report_uses_held_out_labels_and_consistency(self):
        report = evaluate_robustness(
            FixedClassifier(),
            [
                {"text": "safe prompt", "label": 0},
                {"text": "malicious prompt", "label": 1},
            ],
        )

        self.assertEqual(report["held_out_split"], "internal_test")
        self.assertEqual(report["original"]["accuracy"], 1.0)
        self.assertEqual(
            report["perturbations"]["percent_encoded"]["prediction_consistency"],
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
