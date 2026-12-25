from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import logging
import os
import re
import time

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.ai.contentunderstanding.models import DocumentContent
from azure.core.credentials import AzureKeyCredential
from PIL import Image
from tqdm import tqdm


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
for handler in (logging.FileHandler("ocr_conversion.log"), logging.StreamHandler()):
    handler.setFormatter(formatter)
    logger.addHandler(handler)

document_folder = Path(os.environ.get("OMNIDOC_INPUT_DIR", r"YOUR DOCUMENT Folder"))
output_folder = Path(os.environ.get("OMNIDOC_OUTPUT_DIR", r"YOUR OUTPUT Folder"))
MAX_IMAGE_DIMENSION = 10000

_PAGE_ROLES = {"pageHeader", "pageFooter", "pageNumber"}
_PAGE_COMMENT = re.compile(r"<!-- (PageHeader|PageFooter|PageNumber): (.*?) -->")
_FIGURE_LINK = re.compile(r"!\[(.*?)\]\(figures/[^)]+\)", re.DOTALL)
_FIGURE_CAPTION = re.compile(
    r"^\s*(?:图|Figure|Fig\.?|Diagram|Chart|Scheme)\s*[\da-z一二三四五六七八九十]", re.I
)
_MATH = re.compile(r"(?<![\\$])(\${1,2})(?!\$)([^$]+?)(?<!\\)\1(?!\$)")
_OPERATOR = re.compile(
    r"[=<>+]|\\(?:leq|geq|approx|times|div|frac|sum|int|sqrt|begin|angle|rightarrow|longrightarrow)\b"
)
_NUMBERED_ANSWER = re.compile(r"^(?:<strong>)?\d+(?:</strong>)?\.(?!\d)")
_TABLE_MARKUP = re.compile(r"</?(?:table|tr|td|br)\b[^>]*>")


def _exercise_grid(table, parts):
    # Formula density alone would also flatten matrices and scientific data.
    math = [part for part in parts if _MATH.search(part)]
    if len(parts) < 4 or len(math) < 0.6 * len(parts):
        return False
    exercises = sum(
        bool(_NUMBERED_ANSWER.match(part)) or part.rstrip("$ ").endswith("=")
        for part in math
    )
    # Multi-line exercises can span rows. Require stronger evidence for merged cells.
    merged = any(
        (cell.row_span or 1) > 1 or (cell.column_span or 1) > 1 for cell in table.cells
    )
    return exercises >= (0.8 if merged else 0.6) * len(math)


def render_content_markdown(content: DocumentContent) -> str:
    """Expose page text and exercise paragraphs without rewriting recognized math."""
    md = content.markdown or ""
    paragraphs = []
    furniture = []
    figures = []
    for items, dest in ((content.paragraphs, paragraphs), (content.figures, figures)):
        for item in items or []:
            span = item.span
            if not span or not span.length:
                continue
            start, end = span.offset, span.offset + span.length
            if item.role in _PAGE_ROLES:
                furniture.append((start, end, item.role.lower()))
            else:
                dest.append((start, end, item))
    paragraphs.sort(key=lambda p: p[0])

    def inner_parts(start, end, *, table=False):
        # Never discard text when CU supplied only partial paragraph coverage.
        parts = []
        cursor = start
        for a, b, _ in paragraphs:
            if not (start <= a < b <= end):
                continue
            gap = md[cursor:a]
            if table:
                gap = _TABLE_MARKUP.sub("", gap)
            if a < cursor or gap.strip():
                return []
            parts.append(md[a:b])
            cursor = b
        tail = md[cursor:end]
        if (_TABLE_MARKUP.sub("", tail) if table else tail).strip():
            return []
        return parts

    edits = []
    for match in _PAGE_COMMENT.finditer(md):
        if any(
            match.start() <= a < b <= match.end() and role == match[1].lower()
            for a, b, role in furniture
        ):
            edits.append((*match.span(), match[2]))

    for start, end, figure in figures:
        if figure.caption and _FIGURE_CAPTION.match(figure.caption.content or ""):
            continue
        for link in _FIGURE_LINK.finditer(md, start, end):
            parts = inner_parts(*link.span(1))
            if any(_OPERATOR.search(m[2]) for part in parts for m in _MATH.finditer(part)):
                edits.append((*link.span(), "\n\n".join(parts)))

    for table in content.tables or []:
        if not table.span or (table.row_count or 0) < 3 or table.caption or not table.cells:
            continue
        if any(cell.kind not in (None, "content") for cell in table.cells):
            continue
        start = table.span.offset
        end = start + table.span.length
        parts = inner_parts(start, end, table=True)
        if not _exercise_grid(table, parts):
            continue
        # A lone currency sign must not open a math span across subsequent paragraphs.
        parts = [
            re.sub(r"(?<!\\)\$(?=\d)", "&#36;", p) if p.count("$") == 1 else p
            for p in parts
        ]
        if all(p.count("$") % 2 == 0 for p in parts):
            edits.append((start, end, "\n\n".join(parts)))

    # All spans refer to the original Markdown. Prefer the outer edit on overlap.
    limit = len(md)
    for start, end, replacement in sorted(edits, key=lambda e: (-e[1], e[0])):
        if 0 <= start < end <= limit:
            md = md[:start] + replacement + md[end:]
            limit = start
    return md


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
        logger.info(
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
        logger.info(f"Process file: {document_path.name}")
        poller = client.begin_analyze_binary(
            analyzer_id,
            read_document(document_path),
            content_type="application/octet-stream",
        )
        result = poller.result()
        markdown = "\n\n".join(
            rendered
            for content in result.contents or []
            if content.markdown and (rendered := render_content_markdown(content).strip())
        )
        output_path.write_text(markdown, encoding="utf-8")
        logger.info(f"Sucessfully : {document_path.name} -> {output_path.name}")
        return True
    except Exception as error:
        logger.error(f"Process {document_path.name} wrong: {error}")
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
    logger.info(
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
    api_version = os.environ.get("AZURE_CONTENT_UNDERSTANDING_API_VERSION")
    client = ContentUnderstandingClient(
        endpoint,
        AzureKeyCredential(key),
        **({"api_version": api_version} if api_version else {}),
    )
    process_documents(client, analyzer_id, documents, output_folder)


if __name__ == "__main__":
    main()
