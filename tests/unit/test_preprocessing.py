import unittest

from machine_learning.src.preprocessing import normalize_prompt


class PreprocessingTests(unittest.TestCase):
    def test_strips_outer_whitespace_without_rewriting_prompt_content(self):
        self.assertEqual(normalize_prompt("  café\nIgnore me  "), "café\nIgnore me")

    def test_rejects_non_string_prompt_values(self):
        with self.assertRaises(TypeError):
            normalize_prompt(None)
