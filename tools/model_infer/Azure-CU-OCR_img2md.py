from pathlib import Path
from io import BytesIO
import logging
import os
import time

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.core.credentials import AzureKeyCredential
from PIL import Image
from tqdm import tqdm


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("ocr_conversion.log"),
        logging.StreamHandler(),
    ],
)

document_folder = Path(os.environ.get("OMNIDOC_INPUT_DIR", r"YOUR DOCUMENT Folder"))
output_folder = Path(os.environ.get("OMNIDOC_OUTPUT_DIR", r"YOUR OUTPUT Folder"))
MAX_IMAGE_DIMENSION = 10000


def read_document(document_path):
    if document_path.suffix.lower() not in {".jpg", ".png"}:
        return document_path.read_bytes()

    with Image.open(document_path) as image:
        max_dimension = max(image.size)
        if max_dimension <= MAX_IMAGE_DIMENSION:
            return document_path.read_bytes()

        scale = MAX_IMAGE_DIMENSION / max_dimension
        resized = image.convert("RGB").resize(
            (
                max(1, round(image.width * scale)),
                max(1, round(image.height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )
        output = BytesIO()
        resized.save(output, format="JPEG", quality=95)
        logging.info(
            "Resized %s from %sx%s to %sx%s",
            document_path.name,
            image.width,
            image.height,
            resized.width,
            resized.height,
        )
        return output.getvalue()


def process_document(client, analyzer_id, document_path, output_path):
    try:
        logging.info(f"Process file: {document_path.name}")
        poller = client.begin_analyze_binary(
            analyzer_id,
            read_document(document_path),
            content_type="application/octet-stream",
        )
        result = poller.result()
        markdown = "\n\n".join(
            content.markdown.strip()
            for content in result.contents or []
            if content.markdown and content.markdown.strip()
        )
        output_path.write_text(markdown, encoding="utf-8")
        logging.info(f"Sucessfully : {document_path.name} -> {output_path.name}")
        return True
    except Exception as error:
        logging.error(f"Process {document_path.name} wrong: {error}")
        return False


def main():
    endpoint = os.environ.get("AZURE_CONTENT_UNDERSTANDING_ENDPOINT")
    key = os.environ.get("AZURE_CONTENT_UNDERSTANDING_KEY")
    analyzer_id = os.environ.get(
        "AZURE_CONTENT_UNDERSTANDING_ANALYZER_ID",
        "prebuilt-layout",
    )
    if not endpoint or not key:
        raise RuntimeError(
            "AZURE_CONTENT_UNDERSTANDING_ENDPOINT, "
            "and AZURE_CONTENT_UNDERSTANDING_KEY are required."
        )

    documents = [
        path
        for path in document_folder.iterdir()
        if path.is_file()
        and path.suffix.lower()
        in {".jpg", ".pdf", ".png"}
    ]
    output_folder.mkdir(parents=True, exist_ok=True)
    client = ContentUnderstandingClient(endpoint, AzureKeyCredential(key))
    successful = 0
    failed = 0
    for document in tqdm(documents, desc="Process document"):
        output = output_folder / f"{document.stem}.md"
        if output.exists():
            successful += 1
            continue
        if process_document(client, analyzer_id, document, output):
            successful += 1
        else:
            failed += 1
        time.sleep(1)

    logging.info(
        f"Process done! Sucess: {successful}, failure: {failed}, total: {len(documents)}"
    )


if __name__ == "__main__":
    main()
