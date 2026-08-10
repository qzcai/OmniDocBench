from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import time

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.core.credentials import AzureKeyCredential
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


def process_document(client, analyzer_id, document_path, output_path):
    try:
        logging.info(f"Process file: {document_path.name}")
        poller = client.begin_analyze_binary(
            analyzer_id,
            document_path.read_bytes(),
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


def process_documents(client, analyzer_id, documents, output_folder):
    max_workers = int(os.environ.get("OMNIDOC_INFERENCE_MAX_CONCURRENCY", "1"))

    def run_document(document):
        output = output_folder / f"{document.stem}.md"
        if output.exists():
            return True
        successful = process_document(
            client,
            analyzer_id,
            document,
            output,
        )
        time.sleep(1)
        return successful

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(
            tqdm(
                executor.map(run_document, documents),
                total=len(documents),
                desc="Process document",
            )
        )
    successful = sum(results)
    logging.info(
        f"Process done! Success: {successful}, "
        f"failure: {len(documents) - successful}, total: {len(documents)}"
    )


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

    documents = sorted(
        path
        for path in document_folder.iterdir()
        if path.is_file()
        and path.suffix.lower()
        in {".jpg", ".pdf", ".png"}
    )
    output_folder.mkdir(parents=True, exist_ok=True)
    client = ContentUnderstandingClient(endpoint, AzureKeyCredential(key))
    process_documents(client, analyzer_id, documents, output_folder)


if __name__ == "__main__":
    main()
