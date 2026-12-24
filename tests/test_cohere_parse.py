import importlib.util
import io
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from PIL import Image


def _load_cohere_module():
    script = (
        Path(__file__).resolve().parents[1]
        / "tools"
        / "model_infer"
        / "Cohere-Parse_img2md.py"
    )
    spec = importlib.util.spec_from_file_location("cohere_parse_img2md", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cohere_parse = _load_cohere_module()


class CohereParseTests(unittest.TestCase):
    def test_validate_endpoint_requires_https_v2_parse(self):
        valid = "https://example.polandcentral.inference.ml.azure.com/v2/parse"
        self.assertEqual(cohere_parse.validate_endpoint(valid), valid)
        for bad in (
            "http://example.test/v2/parse",
            "https://example.test/v1/parse",
            "https://user@example.test/v2/parse",
            "https://example.test/v2/parse?foo=bar",
        ):
            with self.subTest(endpoint=bad):
                with self.assertRaises(ValueError):
                    cohere_parse.validate_endpoint(bad)

    def test_read_document_preserves_small_image_and_resizes_oversized(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            small_path = root / "small.png"
            Image.new("RGB", (64, 32), color="white").save(small_path, format="PNG")
            raw_bytes, media_type = cohere_parse.read_document(small_path)
            self.assertEqual(raw_bytes, small_path.read_bytes())
            self.assertEqual(media_type, "image/png")

            large_path = root / "large.png"
            Image.new("RGB", (300, 200), color="white").save(large_path, format="PNG")
            with patch.object(cohere_parse, "MAX_IMAGE_PIXELS", 10_000):
                resized_bytes, resized_media = cohere_parse.read_document(large_path)
            self.assertEqual(resized_media, "image/jpeg")
            with Image.open(io.BytesIO(resized_bytes)) as resized:
                self.assertLessEqual(resized.width * resized.height, 10_000)
                self.assertGreater(resized.width, 0)
                self.assertGreater(resized.height, 0)

    def test_parse_image_retries_429_and_extracts_markdown(self):
        endpoint = "https://example.test/v2/parse"
        req = httpx.Request("POST", endpoint)
        rate_limited = httpx.Response(429, headers={"retry-after": "0.01"}, request=req)
        ok = httpx.Response(
            200,
            json={"pages": [{"markdown": {"content": "# Heading\n\nBody"}}]},
            request=req,
        )
        with (
            patch.object(cohere_parse, "get_token", return_value="tok"),
            patch("httpx.post", side_effect=[rate_limited, ok]) as post,
            patch("time.sleep") as sleep,
        ):
            result = cohere_parse.parse_image(
                endpoint=endpoint,
                model_group="group-a",
                auth_mode="default",
                image_bytes=b"png-bytes",
                media_type="image/png",
                timeout_s=30.0,
            )
        self.assertEqual(result, "# Heading\n\nBody")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(0.01)
        sent_headers = post.call_args.kwargs["headers"]
        self.assertEqual(sent_headers["Authorization"], "Bearer tok")
        self.assertEqual(sent_headers["azureml-model-group"], "group-a")
        sent_json = post.call_args.kwargs["json"]
        self.assertEqual(sent_json["model"], "parse-v5.0")
        self.assertEqual(sent_json["output_format"], "markdown")
        self.assertTrue(
            sent_json["document"]["image_url"].startswith("data:image/png;base64,")
        )

    def test_get_token_uses_default_without_managed_identity_or_azure_cli(self):
        cohere_parse._TOKEN_PROVIDERS.clear()
        with (
            patch("azure.identity.DefaultAzureCredential") as default_cred,
            patch("azure.identity.AzureCliCredential") as cli_cred,
            patch(
                "azure.identity.get_bearer_token_provider",
                side_effect=lambda cred, scope: (lambda: f"token:{scope}"),
            ),
        ):
            self.assertEqual(
                cohere_parse.get_token("default"),
                "token:https://ml.azure.com/.default",
            )
            default_cred.assert_called_once_with(
                exclude_managed_identity_credential=True
            )
            self.assertEqual(
                cohere_parse.get_token("azure_cli"),
                "token:https://ml.azure.com/.default",
            )
            cli_cred.assert_called_once_with()
        cohere_parse._TOKEN_PROVIDERS.clear()

    def test_main_processes_images_and_skips_existing_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inp = root / "in"
            out = root / "out"
            inp.mkdir()
            out.mkdir()
            Image.new("RGB", (16, 16), color="white").save(inp / "a.png", format="PNG")
            Image.new("RGB", (16, 16), color="white").save(inp / "b.jpg", format="JPEG")
            (out / "a.md").write_text("existing", encoding="utf-8")

            env = {
                "COHERE_API_ENDPOINT": "https://example.test/v2/parse",
                "COHERE_MODEL_GROUP": "group-a",
                "OMNIDOC_INPUT_DIR": str(inp),
                "OMNIDOC_OUTPUT_DIR": str(out),
                "OMNIDOC_INFERENCE_MAX_CONCURRENCY": "2",
            }
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(cohere_parse, "_configure_logging"),
                patch.object(cohere_parse, "parse_image", return_value="parsed b") as parse,
            ):
                cohere_parse.main()

            self.assertEqual((out / "a.md").read_text(encoding="utf-8"), "existing")
            self.assertEqual((out / "b.md").read_text(encoding="utf-8"), "parsed b")
            parse.assert_called_once()
            self.assertEqual(parse.call_args.kwargs["media_type"], "image/jpeg")
