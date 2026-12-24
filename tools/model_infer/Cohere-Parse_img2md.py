"""Azure ML Cohere Parse v5 folder inference for OmniDocBench."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import logging
import math
import os
from pathlib import Path
from threading import Lock
import time
from typing import Callable
from urllib.parse import urlsplit

import httpx
from PIL import Image
from tqdm import tqdm


MODEL = "parse-v5.0"
TOKEN_SCOPE = "https://ml.azure.com/.default"
MAX_IMAGE_PIXELS = 50_000_000
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 20
SUPPORTED_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}

Image.MAX_IMAGE_PIXELS = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False

_TOKEN_LOCK = Lock()
_TOKEN_PROVIDERS: dict[str, Callable[[], str]] = {}


def _configure_logging() -> None:
    if logger.handlers:
        return
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for handler in (logging.FileHandler("ocr_conversion.log"), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def validate_endpoint(endpoint: str) -> str:
    url = urlsplit(endpoint)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.path != "/v2/parse"
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "COHERE_API_ENDPOINT must be an HTTPS /v2/parse URL without "
            "credentials or parameters."
        )
    return endpoint


def get_token(auth_mode: str) -> str:
    from azure.core.exceptions import AzureError
    from azure.identity import (
        AzureCliCredential,
        DefaultAzureCredential,
        get_bearer_token_provider,
    )

    if auth_mode not in {"default", "azure_cli"}:
        raise ValueError("COHERE_AUTH_MODE must be 'default' or 'azure_cli'.")

    with _TOKEN_LOCK:
        provider = _TOKEN_PROVIDERS.get(auth_mode)
        if provider is None:
            credential = (
                AzureCliCredential()
                if auth_mode == "azure_cli"
                else DefaultAzureCredential(exclude_managed_identity_credential=True)
            )
            provider = get_bearer_token_provider(credential, TOKEN_SCOPE)
            _TOKEN_PROVIDERS[auth_mode] = provider
        try:
            return provider()
        except AzureError as error:
            raise RuntimeError(
                "Cohere Entra authentication failed; check your Azure credentials."
            ) from error


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
            try:
                delay = float(response.headers.get(name, 0)) * scale
                if delay > 0:
                    return delay
            except (TypeError, ValueError):
                pass
    return min(2 ** (attempt + 1), 30)


def read_document(document_path: Path) -> tuple[bytes, str]:
    suffix = document_path.suffix.lower()
    if suffix not in SUPPORTED_MEDIA_TYPES:
        raise ValueError(f"Unsupported image format for Cohere Parse: {document_path.name}")
    media_type = SUPPORTED_MEDIA_TYPES[suffix]
    with Image.open(document_path) as image:
        pixels = image.width * image.height
        if pixels <= MAX_IMAGE_PIXELS:
            return document_path.read_bytes(), media_type

        scale = math.sqrt(MAX_IMAGE_PIXELS / pixels)
        new_width = max(1, math.floor(image.width * scale))
        new_height = max(1, math.floor(image.height * scale))
        resized = image.convert("RGB").resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS,
        )
        output = BytesIO()
        resized.save(output, format="JPEG", quality=95)
        logger.info(
            "Resized %s from %sx%s (%s px) to %sx%s (%s px)",
            document_path.name,
            image.width,
            image.height,
            pixels,
            resized.width,
            resized.height,
            resized.width * resized.height,
        )
        return output.getvalue(), "image/jpeg"


def parse_image(
    *,
    endpoint: str,
    model_group: str,
    auth_mode: str,
    image_bytes: bytes,
    media_type: str,
    timeout_s: float,
    model: str = MODEL,
) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": model,
        "document": {
            "type": "image_url",
            "image_url": f"data:{media_type};base64,{encoded}",
        },
        "output_format": "markdown",
    }
    response: httpx.Response | None = None
    for attempt in range(MAX_ATTEMPTS):
        token = get_token(auth_mode)
        headers = {
            "Authorization": f"Bearer {token}",
            "azureml-model-group": model_group,
            "Content-Type": "application/json",
        }
        try:
            response = httpx.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=timeout_s,
            )
        except httpx.TransportError as error:
            if attempt == MAX_ATTEMPTS - 1:
                raise RuntimeError("Cohere Parse request failed.") from error
            time.sleep(_retry_delay(None, attempt))
            continue

        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt == MAX_ATTEMPTS - 1:
                response.raise_for_status()
            time.sleep(_retry_delay(response, attempt))
            continue

        response.raise_for_status()
        break

    assert response is not None
    body = response.json()
    if not isinstance(body, dict):
        raise ValueError("Cohere Parse returned a non-object JSON response.")
    pages = body.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ValueError("Unexpected Cohere Parse response: expected non-empty pages.")
    markdowns: list[str] = []
    for page in pages:
        if not isinstance(page, dict):
            raise ValueError("Unexpected Cohere Parse response: invalid page entry.")
        markdown = page.get("markdown")
        if not isinstance(markdown, dict) or not isinstance(markdown.get("content"), str):
            raise ValueError("Unexpected Cohere Parse response: missing Markdown content.")
        markdowns.append(markdown["content"])
    return "\n\n".join(markdowns)


def process_document(
    document_path: Path,
    output_path: Path,
    *,
    endpoint: str,
    model_group: str,
    auth_mode: str,
    timeout_s: float,
) -> bool:
    try:
        logger.info("Process file: %s", document_path.name)
        image_bytes, media_type = read_document(document_path)
        markdown = parse_image(
            endpoint=endpoint,
            model_group=model_group,
            auth_mode=auth_mode,
            image_bytes=image_bytes,
            media_type=media_type,
            timeout_s=timeout_s,
        )
        tmp_path = output_path.with_suffix(".md.tmp")
        tmp_path.write_text(markdown, encoding="utf-8")
        tmp_path.replace(output_path)
        logger.info("Successfully processed %s -> %s", document_path.name, output_path.name)
        return True
    except Exception as error:
        logger.error("Process %s wrong: %s", document_path.name, error)
        return False


def process_documents(
    documents: list[Path],
    output_folder: Path,
    *,
    endpoint: str,
    model_group: str,
    auth_mode: str,
    timeout_s: float,
) -> None:
    max_workers = max(1, int(os.environ.get("OMNIDOC_INFERENCE_MAX_CONCURRENCY", "1")))

    def run_document(document: Path) -> bool:
        output = output_folder / f"{document.stem}.md"
        if output.exists():
            return True
        return process_document(
            document,
            output,
            endpoint=endpoint,
            model_group=model_group,
            auth_mode=auth_mode,
            timeout_s=timeout_s,
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(
            tqdm(
                executor.map(run_document, documents),
                total=len(documents),
                desc="Process document",
            )
        )
    successful = sum(results)
    logger.info(
        "Process done! Success: %s, failure: %s, total: %s",
        successful,
        len(documents) - successful,
        len(documents),
    )


def main() -> None:
    _configure_logging()
    endpoint_value = os.environ.get("COHERE_API_ENDPOINT", "").strip()
    model_group = os.environ.get("COHERE_MODEL_GROUP", "").strip()
    if not endpoint_value or not model_group:
        raise RuntimeError(
            "COHERE_API_ENDPOINT and COHERE_MODEL_GROUP are required."
        )
    endpoint = validate_endpoint(endpoint_value)
    auth_mode = os.environ.get("COHERE_AUTH_MODE", "default").strip() or "default"
    if auth_mode not in {"default", "azure_cli"}:
        raise ValueError("COHERE_AUTH_MODE must be 'default' or 'azure_cli'.")
    timeout_s = float(os.environ.get("COHERE_TIMEOUT_S", "180"))

    document_folder = Path(os.environ.get("OMNIDOC_INPUT_DIR", "YOUR DOCUMENT Folder"))
    output_folder = Path(os.environ.get("OMNIDOC_OUTPUT_DIR", "YOUR OUTPUT Folder"))
    output_folder.mkdir(parents=True, exist_ok=True)

    documents = sorted(
        path
        for path in document_folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_MEDIA_TYPES
    )
    process_documents(
        documents,
        output_folder,
        endpoint=endpoint,
        model_group=model_group,
        auth_mode=auth_mode,
        timeout_s=timeout_s,
    )


if __name__ == "__main__":
    main()
