import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.config import Config, load_dotenv_file


class ConfigStartupTests(unittest.TestCase):
    def test_transformer_model_path_defaults_to_none(self):
        with patch.dict(os.environ, {}, clear=True):
            snapshot = Config.from_environment()

        self.assertIsNone(snapshot["TRANSFORMER_MODEL_PATH"])

    def test_optional_cascade_transformer_path_uses_screening_config(self):
        with patch.dict(
            os.environ,
            {"PROMPTSHIELD_CASCADE_TRANSFORMER_MODEL_PATH": "models/stage-two"},
            clear=True,
        ):
            snapshot = Config.from_environment()

        self.assertEqual(
            snapshot["CASCADE_TRANSFORMER_MODEL_PATH"],
            Path("models/stage-two"),
        )

    def test_load_dotenv_file_loads_json_vars_without_overriding_env(self):
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "# Comment line",
                        "PROMPTSHIELD_CASCADE_TRANSFORMER_MODEL_PATH=models/stage-two",
                        "EXISTING_VAR=from-dotenv",
                    ]
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EXISTING_VAR": "from-process"}, clear=True):
                loaded = load_dotenv_file(env_file)
                self.assertEqual(loaded, env_file)
                self.assertEqual(os.environ["EXISTING_VAR"], "from-process")
                self.assertEqual(
                    os.environ["PROMPTSHIELD_CASCADE_TRANSFORMER_MODEL_PATH"],
                    "models/stage-two",
                )

    def test_gateway_environment_is_not_part_of_app_configuration(self):
        with patch.dict(
            os.environ,
            {"PROMPTSHIELD_PROVIDERS_JSON": "{not-valid-json"},
            clear=False,
        ):
            snapshot = Config.from_environment()

        self.assertNotIn("GATEWAY_PROVIDERS", snapshot)


if __name__ == "__main__":
    unittest.main()
