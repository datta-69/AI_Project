import unittest

from backend.app.services.redaction_service import (
    redact_sensitive_text,
    redact_ui_payload,
)


class RedactionServiceTests(unittest.TestCase):
    def test_redacts_common_pii_and_credential_formats(self):
        source = (
            "Email alice@example.com; Bearer token-abcdefghijk; "
            "key sk-1234567890abcdef; AWS AKIA1234567890ABCDEF; "
            "SSN 123-45-6789; card 4111 1111 1111 1111."
        )

        result = redact_sensitive_text(source)

        for secret in (
            "alice@example.com",
            "token-abcdefghijk",
            "sk-1234567890abcdef",
            "AKIA1234567890ABCDEF",
            "123-45-6789",
            "4111 1111 1111 1111",
        ):
            self.assertNotIn(secret, result)
        self.assertIn("[REDACTED_EMAIL]", result)
        self.assertIn("Bearer [REDACTED_TOKEN]", result)
        self.assertIn("[REDACTED_KEY]", result)
        self.assertIn("[REDACTED_SSN]", result)
        self.assertIn("[REDACTED_CARD]", result)

    def test_does_not_mask_invalid_luhn_card_like_values(self):
        value = "Card-like value 4111 1111 1111 1112"
        self.assertEqual(redact_sensitive_text(value), value)

    def test_recursively_scrubs_json_payload_strings(self):
        result = redact_ui_payload(
            {
                "preview": "Contact alice@example.com",
                "items": [{"note": "AKIA1234567890ABCDEF"}],
                "count": 3,
            }
        )

        self.assertEqual(result["preview"], "Contact [REDACTED_EMAIL]")
        self.assertEqual(result["items"][0]["note"], "[REDACTED_KEY]")
        self.assertEqual(result["count"], 3)


if __name__ == "__main__":
    unittest.main()
