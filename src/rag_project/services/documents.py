"""Application-owned document processing jobs; HTTP only schedules these operations."""
import asyncio
from rag_project.core.config import get_settings
from rag_project.chunking import MarkdownChunker
from rag_project.parsers import DocumentParser, ParseOptions, UploadedFile as ParserUploadedFile
from rag_project.services.indexing import DocumentIndexer, EmbeddingClientFactory
from rag_project.vectorstores import MilvusVectorStoreAdapter

async def run_parse_task(task_id: str, document_id: str, parser: DocumentParser, *, store) -> None:
    document = store.get_document(document_id)
    if document is None:
        await store.update_task(task_id, status="failed", error=f"Document not found: {document_id}")
        return
    settings = get_settings()
    assert document.file_content is not None
    await store.update_task(task_id, status="running")

    async def record_progress(stage: str, details: dict) -> None:
        current = store.get_task(task_id)
        await store.update_task(task_id, result={**(current.result or {}), "stage": stage, **details})
        if raw_object_key := details.get("raw_object_key"):
            await store.update_document(document_id, raw_object_key=raw_object_key)

    try:
        parse = getattr(parser, "parse_fresh", parser.parse)
        parsed = await parse(
            ParserUploadedFile(
                filename=document.filename,
                content=document.file_content,
                content_type=document.content_type,
            ),
            ParseOptions(
                kb_id=document.kb_id,
                document_id=document.document_id,
                backend=settings.mineru_backend,
                parse_method=settings.mineru_parse_method,
                lang_list=settings.mineru_lang_list,
            ),
            progress_callback=record_progress,
        )
        await store.update_document(
            document_id,
            status="parsed",
            raw_object_key=parsed.raw_object_key,
            parsed_document=parsed,
            error=None,
        )
        await store.update_task(task_id, status="succeeded", result=parsed.model_dump(mode="json"))
    except Exception as exc:
        await store.update_document(document_id, status="failed", error=str(exc))
        await store.update_task(task_id, status="failed", error=str(exc))


async def run_index_task(
    task_id: str,
    document_id: str,
    embedding_client_factory: EmbeddingClientFactory,
    vector_store: MilvusVectorStoreAdapter,
    *, store,
) -> None:
    indexer = DocumentIndexer(store=store, embedding_client_factory=embedding_client_factory, vector_store=vector_store)
    document = store.get_document(document_id)
    if document is None:
        await store.update_task(task_id, status="failed", error=f"Document not found: {document_id}")
        return
    knowledge_base = store.get_knowledge_base(document.kb_id)
    if knowledge_base is None:
        await store.update_task(task_id, status="failed", error=f"Knowledge base not found: {document.kb_id}")
        return
    assert document.parsed_document is not None

    await store.update_task(task_id, status="running", result={"stage": "chunk_document"})
    try:
        source_uri = document.parsed_document.source_uri or _source_uri(document.parsed_document.markdown_object_key)
        chunker = MarkdownChunker(knowledge_base.chunking_config)
        chunks = await asyncio.to_thread(
            chunker.chunk_parsed_document,
            document.parsed_document,
            kb_id=document.kb_id,
            document_id=document.document_id,
            document_metadata=document.metadata,
            source_uri=source_uri,
        )
        await store.update_document(document_id, status="embedding")
        await store.update_task(task_id, result={"stage": "embed_chunks"})
        batch = await indexer.embed(chunks, kb_id=document.kb_id, metadata_schema=knowledge_base.metadata_schema)

        await store.update_task(task_id, result={"stage": "upsert_milvus"})
        chunks = await indexer.replace(
            batch, kb_id=document.kb_id, document_id=document_id, metadata_schema=knowledge_base.metadata_schema,
        )
        await store.update_document(
            document_id,
            status="indexed",
            chunk_count=len(chunks),
            embedding_model=batch.embedding_model,
            embedding_dim=batch.embedding_dim,
            error=None,
        )
        await store.update_task(
            task_id,
            status="succeeded",
            result={"stage": "indexed", "chunk_count": len(chunks), "embedding_model": batch.embedding_model},
        )
    except Exception as exc:
        await store.update_document(document_id, status="failed", error=str(exc))
        await store.update_task(task_id, status="failed", error=str(exc))


def _source_uri(object_key: str) -> str:
    settings = get_settings()
    return f"minio://{settings.minio_bucket}/{object_key}"
