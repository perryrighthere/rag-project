import asyncio
from io import BytesIO

import pytest

from rag_project.parsers import ParseOptions, UploadedFile
from rag_project.parsers.local import FallbackDocumentParser, LocalDocumentParser, extract


class Storage:
    def __init__(self): self.objects = {}
    async def put_bytes(self, key, content, content_type=None): self.objects[key] = content


def office_file(extension):
    stream = BytesIO()
    if extension == 'docx':
        from docx import Document
        doc = Document()
        doc.add_heading('Revenue', level=1)
        table = doc.add_table(rows=2, cols=2)
        for row, values in zip(table.rows, [('Region', 'Amount'), ('East', '123')]):
            for cell, value in zip(row.cells, values): cell.text = value
        doc.add_paragraph('After the table')
        doc.save(stream)
    elif extension == 'xlsx':
        from openpyxl import Workbook
        doc = Workbook()
        doc.active.title = 'Revenue'
        doc.active.append(['Region', 'Amount'])
        doc.active.append(['East', 123])
        doc.save(stream)
    else:
        from pptx import Presentation
        doc = Presentation()
        slide = doc.slides.add_slide(doc.slide_layouts[1])
        slide.shapes.title.text = 'Revenue'
        slide.placeholders[1].text = 'East: 123'
        doc.save(stream)
    return UploadedFile('report.' + extension, stream.getvalue())


@pytest.mark.parametrize('extension', ['docx', 'xlsx', 'pptx'])
def test_office_extractors_preserve_business_text(extension):
    markdown, extractor, warnings = extract(office_file(extension))
    assert 'Revenue' in markdown and 'East' in markdown and '123' in markdown
    if extension == 'docx':
        assert markdown.index('# Revenue') < markdown.index('| East | 123 |') < markdown.index('After the table')


@pytest.mark.parametrize('filename,content,expected', [
    ('notes.md', b'# Heading\nSome text', '# Heading'),
    ('notes.txt', '你好'.encode('utf-16'), '你好'),
    ('data.csv', b'Region,Amount\nEast,123', '| East | 123 |'),
    ('page.html', b'<script>secret script</script><h1>Revenue</h1><p>123</p>', 'Revenue'),
    ('data.json', b'{"amount":123}', '"amount": 123'),
])
def test_text_formats(filename, content, expected):
    markdown, _, _ = extract(UploadedFile(filename, content))
    assert expected in markdown and 'secret script' not in markdown


def test_pdf_text_and_scanned_pdf_limitation():
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    blank = BytesIO(); writer.write(blank)
    with pytest.raises(ValueError, match='OCR'):
        extract(UploadedFile('scanned.pdf', blank.getvalue()))
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'), NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject(); stream.set_data(b'BT /F1 12 Tf 20 200 Td (Revenue 123) Tj ET')
    page[NameObject('/Contents')] = writer._add_object(stream)
    output = BytesIO(); writer.write(output)
    assert 'Revenue 123' in extract(UploadedFile('report.pdf', output.getvalue()))[0]


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['missing', 'failed', 'empty', 'timeout'])
async def test_fallback_records_provenance_and_persists_artifacts(mode):
    class Primary:
        async def parse(self, *args, **kwargs):
            if mode == 'failed': raise RuntimeError('private-provider-url')
            if mode == 'timeout': await asyncio.sleep(1)
            from types import SimpleNamespace
            return SimpleNamespace(markdown_text='')
    storage = Storage()
    parser = FallbackDocumentParser(None if mode == 'missing' else Primary(), LocalDocumentParser(storage), timeout=.01)
    events = []
    async def observe(stage, payload): events.append(stage)
    result = await parser.parse(UploadedFile('notes.md', b'# Useful evidence'), ParseOptions(kb_id='kb1', document_id='doc1'), observe)
    assert result.parser == 'local' and result.parse_options['extractor'] == 'text'
    assert result.parse_options['fallback_reason'] == ('mineru_not_configured' if mode == 'missing' else 'mineru_unavailable')
    assert storage.objects[result.markdown_object_key] == b'# Useful evidence'
    assert storage.objects[result.raw_object_key] == b'# Useful evidence'
    assert events == ['parser_fallback', 'local_extracting', 'artifacts_persisted']
    assert 'private-provider-url' not in result.model_dump_json()


@pytest.mark.asyncio
async def test_disabled_fallback_and_cancellation_are_not_swallowed():
    options = ParseOptions(kb_id='kb', document_id='doc')
    file = UploadedFile('a.txt', b'hello')
    with pytest.raises(ValueError, match='enable local extraction'):
        await FallbackDocumentParser(None, None).parse(file, options)
    class Cancelled:
        async def parse(self, *args, **kwargs): raise asyncio.CancelledError()
    storage = Storage()
    with pytest.raises(asyncio.CancelledError):
        await FallbackDocumentParser(Cancelled(), LocalDocumentParser(storage)).parse(file, options)
    assert not storage.objects


def test_unsupported_and_empty_inputs_fail_clearly():
    with pytest.raises(ValueError, match='legacy Office'):
        extract(UploadedFile('old.doc', b'binary'))
    with pytest.raises(ValueError, match='No readable text'):
        extract(UploadedFile('empty.txt', b' '))


@pytest.mark.asyncio
async def test_duplicate_uploads_get_owned_artifacts_and_forced_extraction(monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from rag_project.parsers.reuse import ReusingDocumentParser
    storage = Storage()
    underlying = LocalDocumentParser(storage)
    underlying.parse = AsyncMock(wraps=underlying.parse)
    store = Mock()
    store.find_parsed.return_value = None
    parser = ReusingDocumentParser(underlying, store, storage)
    uploaded = UploadedFile("first.md", b"# Hello")
    options = ParseOptions(kb_id="one", document_id="first")
    first = await parser.parse(uploaded, options)
    store.find_parsed.return_value = first
    second_options = options.model_copy(update={"document_id":"second"})
    second = await parser.parse(UploadedFile("copy.md", uploaded.content), second_options)
    underlying.parse.assert_awaited_once()
    assert second.parse_options["cache_hit"] and "second/" in second.markdown_object_key
    assert storage.objects[second.raw_object_key] == storage.objects[first.raw_object_key]
    assert storage.objects[second.markdown_object_key] == storage.objects[first.markdown_object_key]
    await parser.parse_fresh(uploaded, second_options)
    assert underlying.parse.await_count == 2
