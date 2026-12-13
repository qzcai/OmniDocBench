import logging
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class AzureCuApiVersionTests(unittest.TestCase):
    def test_api_version_is_forwarded_only_when_configured(self):
        script = Path(__file__).resolve().parents[1] / "tools/model_infer/Azure-CU-OCR_img2md.py"
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                "AZURE_CONTENT_UNDERSTANDING_ENDPOINT": "https://example.test",
                "AZURE_CONTENT_UNDERSTANDING_KEY": "test-key",
                "OMNIDOC_INPUT_DIR": directory,
                "OMNIDOC_OUTPUT_DIR": directory,
            }
            for version in (None, "2026-01-01-preview"):
                with (
                    self.subTest(version=version),
                    patch.dict(os.environ, environment, clear=True),
                    patch("logging.FileHandler", return_value=logging.NullHandler()),
                    patch("azure.ai.contentunderstanding.ContentUnderstandingClient") as factory,
                ):
                    if version is not None:
                        os.environ["AZURE_CONTENT_UNDERSTANDING_API_VERSION"] = version
                    runpy.run_path(str(script), run_name="__main__")
                    self.assertEqual(
                        factory.call_args.kwargs,
                        {"api_version": version} if version is not None else {},
                    )
