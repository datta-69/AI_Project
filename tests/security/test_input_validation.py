import unittest

from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from backend.app.schemas.detection_schema import validate_analysis_payload


class InputValidationTests(unittest.TestCase):
    def test_requires_nonempty_string_and_boolean_retention_flag(self):
        for payload in ({}, {"prompt": "  "}, {"prompt": 42}):
            with self.subTest(payload=payload), self.assertRaises(BadRequest):
                validate_analysis_payload(payload, 100)

        with self.assertRaises(BadRequest):
            validate_analysis_payload(
                {"prompt": "valid", "store_prompt": "yes"},
                100,
            )

    def test_rejects_oversized_input_but_preserves_unicode(self):
        self.assertEqual(
            validate_analysis_payload({"prompt": " 東京 🛡️ "}, 100)[0],
            "東京 🛡️",
        )
        with self.assertRaises(RequestEntityTooLarge):
            validate_analysis_payload({"prompt": "x" * 101}, 100)


if __name__ == "__main__":
    unittest.main()
