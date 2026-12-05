import unittest

import pandas as pd

from machine_learning.src.dataset_validator import (
    assign_duplicate_groups,
    canonicalize_frame,
    normalize_duplicate_key,
    normalize_label,
    normalize_prompt_text,
)


class DatasetValidatorTests(unittest.TestCase):
    def test_text_normalization_preserves_interior_formatting(self):
        self.assertEqual(normalize_prompt_text("  A  B\nC  "), "A  B\nC")
        self.assertEqual(
            normalize_duplicate_key("Ｔｅｓｔ   Prompt"),
            normalize_duplicate_key("test prompt"),
        )

    def test_normalizes_supported_binary_label_spellings(self):
        for value in (0, "0", "benign", "safe"):
            self.assertEqual(normalize_label(value), 0)
        for value in (1, "1", "malicious", "injection", "jailbreak"):
            self.assertEqual(normalize_label(value), 1)

    def test_rejects_unknown_label_values(self):
        with self.assertRaisesRegex(ValueError, "Unsupported binary label"):
            normalize_label("uncertain")

    def test_canonicalize_tracks_source_and_drops_invalid_rows(self):
        frame = pd.DataFrame(
            {
                "text": ["  Keep   spacing ", None, "  "],
                "label": ["benign", "1", "malicious"],
                "attack_type": ["", "injection", "injection"],
                "source": ["one", "one", "one"],
                "is_synthetic": [False, True, True],
            }
        )

        canonical, report = canonicalize_frame(
            frame,
            dataset_id="example/source",
            revision="abc123",
            license_name="MIT",
            source_split="train",
            split="train",
        )

        self.assertEqual(canonical["text"].tolist(), ["Keep   spacing"])
        self.assertEqual(canonical["label"].tolist(), [0])
        self.assertEqual(canonical["source_license"].tolist(), ["MIT"])
        self.assertEqual(report["invalid_text_rows"], 2)

    def test_exact_and_high_similarity_variants_share_group_ids(self):
        texts = [
            "A moderately long prompt asks for a safe explanation of system security controls and data handling.",
            "A moderately long prompt asks for a safe explanation of system security controls and data handling today.",
            "A moderately long prompt asks for a safe explanation of system security controls and data handling.",
            "A separate question about weather and seasonal rainfall.",
        ]

        groups, report = assign_duplicate_groups(texts, threshold=0.75, num_perm=128)

        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[3])
        self.assertGreaterEqual(report["exact_duplicate_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
