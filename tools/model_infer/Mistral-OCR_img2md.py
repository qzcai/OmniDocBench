from mistralai.client import Mistral
from mistralai.client.models import OCRResponse
import base64
import os
from pathlib import Path
import time
from tqdm import tqdm
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("ocr_conversion.log"),
        logging.StreamHandler()
    ]
)

api_key = os.environ.get("MISTRAL_API_KEY", "YOUR API KEY")
provider = os.environ.get("MISTRAL_OCR_PROVIDER", "mistral")
if provider == "azure":
    from mistralai.azure.client import MistralAzure

    endpoint = os.environ.get("MISTRAL_API_ENDPOINT")
    if not endpoint:
        raise RuntimeError("MISTRAL_API_ENDPOINT is required for the Azure provider.")
    client = MistralAzure(server_url=endpoint.rstrip("/"), api_key=api_key)
    model = os.environ.get("MISTRAL_OCR_MODEL", "mistral-ocr-4-0")
elif provider == "mistral":
    client = Mistral(api_key=api_key)
    model = os.environ.get("MISTRAL_OCR_MODEL", "mistral-ocr-latest")
else:
    raise ValueError(f"Unsupported Mistral OCR provider: {provider}")

document_folder = Path(os.environ.get("OMNIDOC_INPUT_DIR", r"YOUR DOCUMENT Folder"))
output_folder = Path(os.environ.get("OMNIDOC_OUTPUT_DIR", r"YOUR OUTPUT Folder"))

output_folder.mkdir(parents=True, exist_ok=True)

SUPPORTED_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".pdf": "application/pdf",
    ".png": "image/png",
}


def get_combined_markdown(ocr_response: OCRResponse) -> str:
    markdowns = []
    for page in ocr_response.pages:
        markdowns.append(page.markdown)
    
    return "\n\n".join(markdowns)


def process_document(document_path, output_path):
    try:
        logging.info(f"Process file: {document_path.name}")
        encoded = base64.b64encode(document_path.read_bytes()).decode("ascii")
        suffix = document_path.suffix.lower()
        media_type = SUPPORTED_MEDIA_TYPES[suffix]
        if media_type == "application/pdf":
            document = {
                "type": "document_url",
                "document_url": f"data:{media_type};base64,{encoded}",
            }
        else:
            document = {
                "type": "image_url",
                "image_url": f"data:{media_type};base64,{encoded}",
            }

        pdf_response = client.ocr.process(
            document=document,
            model=model,
            include_image_base64=False
        )
        
        combined_markdown = get_combined_markdown(pdf_response)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(combined_markdown)
            
        logging.info(f"Sucessfully : {document_path.name} -> {output_path.name}")
        return True
        
    except Exception as e:
        logging.error(f"Process {document_path.name} wrong: {str(e)}")
        return False


def main():
    documents = [
        path
        for path in document_folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_MEDIA_TYPES
    ]
    total_files = len(documents)
    logging.info(f"Find {total_files} document files")
    
    successful = 0
    failed = 0
    
    for document_file in tqdm(documents, desc="Process document file"):
        output_file = output_folder / f"{document_file.stem}.md"
        
        if output_file.exists():
            logging.info(f"Skip finished file: {document_file.name}")
            successful += 1
            continue
            
        if process_document(document_file, output_file):
            successful += 1
        else:
            failed += 1
            
        time.sleep(1)
    
    logging.info(f"Process done! Sucess: {successful}, failure: {failed}, total: {total_files}")


if __name__ == "__main__":
    main()