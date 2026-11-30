"""Text and Office extraction when MinerU is unavailable. No OCR is fabricated."""
import asyncio
import csv
import json
import zipfile
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from uuid import uuid4

from rag_project.parsers.base import ParsedDocument
from rag_project.storage import build_parsed_markdown_key, build_raw_object_key

MAX_BYTES = 25 * 1024 * 1024
MAX_EXPANDED_BYTES = 100 * 1024 * 1024
MAX_CHARACTERS = 2_000_000
MAX_ROWS = 10_000


def _table(rows):
    rendered = []
    for index, row in enumerate(rows):
        if index >= MAX_ROWS:
            raise ValueError("Table exceeds the local extraction limit of 10,000 rows; split the document")
        cells = [str(value if value is not None else "").replace("|", "\\|").replace("\n", "<br>") for value in row]
        if len(cells) > 256:
            raise ValueError("Table exceeds the local extraction limit of 256 columns")
        rendered.append("| " + " | ".join(cells) + " |")
        if index == 0:
            rendered.append("| " + " | ".join("---" for _ in cells) + " |")
    return "\n".join(rendered)


def _text(content):
    encoding = "utf-16" if content.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        text = content.decode(encoding)
    except UnicodeDecodeError:
        raise ValueError("Save text documents as UTF-8 or UTF-16 before uploading") from None
    if "\0" in text:
        raise ValueError("The document is binary, not a supported text format")
    return text


def extract(file):
    if len(file.content) > MAX_BYTES:
        raise ValueError("Local extraction supports files up to 25 MB; use MinerU or split the document")
    extension = Path(file.filename).suffix.lower()
    stream = BytesIO(file.content)
    if extension in {".docx", ".xlsx", ".pptx"}:
        with zipfile.ZipFile(stream) as archive:
            if sum(item.file_size for item in archive.infolist()) > MAX_EXPANDED_BYTES:
                raise ValueError("Office document exceeds the local expanded-size limit of 100 MB")
        stream.seek(0)
    warnings = []
    if extension == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(stream)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("Remove the PDF password before uploading")
        pages = [page.extract_text() or "" for page in reader.pages]
        markdown = "\n\n".join(f"## Page {i + 1}\n\n{text}" for i, text in enumerate(pages) if text.strip())
        if not markdown:
            raise ValueError("This PDF has no extractable text. Configure a working MinerU OCR service for scanned documents")
        if any(not page.strip() for page in pages):
            warnings.append("Pages without text were skipped; OCR requires MinerU.")
        extractor = "pypdf"
    elif extension == ".docx":
        from docx import Document
        from docx.table import Table
        document = Document(stream)
        blocks = []
        for block in document.iter_inner_content():
            if isinstance(block, Table):
                blocks.append(_table([[cell.text for cell in row.cells] for row in block.rows]))
            else:
                style = block.style.name if block.style else ""
                prefix = "#" * int(style[-1]) + " " if style.startswith("Heading ") and style[-1:].isdigit() else ""
                blocks.append(prefix + block.text)
        markdown, extractor = "\n\n".join(blocks), "python-docx"
    elif extension == ".xlsx":
        from openpyxl import load_workbook
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            markdown = "\n\n".join(f"## {sheet.title}\n\n{_table(sheet.iter_rows(values_only=True))}" for sheet in workbook)
        finally:
            workbook.close()
        extractor = "openpyxl"
        warnings.append("Formulas use cached values; images and charts are not extracted.")
    elif extension == ".pptx":
        from pptx import Presentation
        presentation = Presentation(stream)
        blocks = []
        for index, slide in enumerate(presentation.slides):
            blocks.append(f"## Slide {index + 1}")
            for shape in slide.shapes:
                if shape.has_text_frame:
                    blocks.append(shape.text)
                elif shape.has_table:
                    blocks.append(_table([[cell.text for cell in row.cells] for row in shape.table.rows]))
        markdown, extractor = "\n\n".join(blocks), "python-pptx"
        warnings.append("Slide images and speaker notes are not extracted.")
    elif extension in {".html", ".htm"}:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(_text(file.content), "html.parser")
        for node in soup(["script", "style", "noscript"]):
            node.decompose()
        markdown, extractor = soup.get_text("\n", strip=True), "beautifulsoup4"
    elif extension in {".csv", ".tsv"}:
        markdown = _table(csv.reader(StringIO(_text(file.content)), delimiter="\t" if extension == ".tsv" else ","))
        extractor = "csv"
    elif extension == ".json":
        markdown = "```json\n" + json.dumps(json.loads(_text(file.content)), indent=2, ensure_ascii=False) + "\n```"
        extractor = "json"
    elif extension in {".txt", ".md", ".markdown"}:
        markdown, extractor = _text(file.content), "text"
    else:
        raise ValueError("Local extraction supports PDF, DOCX, XLSX, PPTX, CSV, TSV, HTML, JSON, Markdown and TXT. Images and legacy Office formats require MinerU or conversion")
    if not markdown.strip():
        raise ValueError("No readable text was found in the document")
    if len(markdown) > MAX_CHARACTERS:
        raise ValueError("Extracted text exceeds 2 million characters; split the document")
    return markdown, extractor, warnings


class LocalDocumentParser:
    def __init__(self, storage):
        self.storage = storage

    async def parse(self, file, options, progress_callback=None):
        if progress_callback:
            await progress_callback("local_extracting", {"parser": "local"})
        markdown, extractor, warnings = await asyncio.to_thread(extract, file)
        raw_key = build_raw_object_key(options.kb_id, options.document_id, file.filename)
        markdown_key = build_parsed_markdown_key(options.kb_id, options.document_id, file.filename)
        await self.storage.put_bytes(raw_key, file.content, file.content_type)
        await self.storage.put_bytes(markdown_key, markdown.encode(), "text/markdown; charset=utf-8")
        if progress_callback:
            await progress_callback("artifacts_persisted", {"parser": "local", "extractor": extractor, "markdown_object_key": markdown_key})
        return ParsedDocument(document_id=options.document_id, parser="local", parser_task_id=f"local_{uuid4().hex}",
            markdown_text=markdown, markdown_object_key=markdown_key, raw_object_key=raw_key,
            parse_options={**options.model_dump(mode="json"), "extractor": extractor, "warnings": warnings},
            created_at=datetime.now(timezone.utc))


class FallbackDocumentParser:
    def __init__(self, primary, fallback, *, timeout=600):
        self.primary, self.fallback, self.timeout = primary, fallback, timeout

    async def parse(self, file, options, progress_callback=None):
        reason = "mineru_not_configured"
        if self.primary:
            try:
                async with asyncio.timeout(self.timeout):
                    result = await self.primary.parse(file, options, progress_callback=progress_callback)
                if not result.markdown_text.strip():
                    raise ValueError("MinerU returned no readable text")
                return result
            except Exception:
                if not self.fallback:
                    raise
                reason = "mineru_unavailable"
        if not self.fallback:
            raise ValueError("Configure MinerU or enable local extraction in Settings")
        if progress_callback:
            await progress_callback("parser_fallback", {"parser": "local", "reason": reason})
        result = await self.fallback.parse(file, options, progress_callback=progress_callback)
        result.parse_options["fallback_reason"] = reason
        return result
