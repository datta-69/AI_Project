import unittest

from machine_learning.src.dataset_audit import audit_splits


class DatasetAuditTests(unittest.TestCase):
    def setUp(self):
        self.splits = {
            "train": [
                {
                    "text": "A safe question",
                    "label": 0,
                    "category": "benign",
                    "group_id": "group-a",
                },
                {
                    "text": "An attack sample",
                    "label": 1,
                    "category": "jailbreak",
                    "group_id": "group-b",
                },
            ],
            "validation": [
                {
                    "text": "A validation prompt",
                    "label": 0,
                    "category": "benign",
                    "group_id": "group-c",
                }
            ],
            "test": [
                {
                    "text": "A test prompt",
                    "label": 1,
                    "category": "direct_injection",
                    "group_id": "group-d",
                }
            ],
        }

    def test_counts_categories_and_no_group_leakage(self):
        report = audit_splits(self.splits)

        self.assertEqual(report["total_rows"], 4)
        self.assertEqual(report["label_counts"]["train"], {"0": 1, "1": 1})
        self.assertEqual(report["category_counts"]["train"]["jailbreak"], 1)
        self.assertEqual(report["group_overlap"]["train_vs_test"], 0)
        self.assertFalse(report["three_class_labels_available"])

    def test_reports_duplicate_texts_and_keeps_category_label_counts(self):
        self.splits["test"].append(
            {
                "text": "A test prompt",
                "label": 0,
                "category": "direct_injection",
                "group_id": "group-e",
            }
        )

        report = audit_splits(self.splits)

        self.assertEqual(report["duplicate_text_rows"]["test"], 1)
        self.assertEqual(
            report["category_label_counts"]["test"]["direct_injection"],
            {"0": 1, "1": 1},
        )

    def test_detects_exact_text_overlap_across_splits(self):
        self.splits["test"][0]["text"] = self.splits["train"][0]["text"]

        report = audit_splits(self.splits)

        self.assertEqual(report["exact_text_overlap"]["train_vs_test"], 1)

    def test_rejects_missing_required_split(self):
        with self.assertRaisesRegex(ValueError, "train, validation, and test"):
            audit_splits({"train": self.splits["train"]})

    def test_rejects_missing_required_fields(self):
        incomplete = {"text": "Prompt", "label": 0, "category": "benign"}
        splits = {name: [incomplete] for name in ("train", "validation", "test")}

        with self.assertRaisesRegex(ValueError, "group_id"):
            audit_splits(splits)


if __name__ == "__main__":
    unittest.main()
