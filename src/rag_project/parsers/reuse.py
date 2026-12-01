"""Reuse a parsed upload within its knowledge base while preserving artifact ownership."""

import hashlib
import json
import mimetypes
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from rag_project.core.config import get_settings
from rag_project.storage import build_parsed_markdown_key, build_raw_object_key
from rag_project.storage.object_keys import sanitize_object_part


def parse_signature(file, options):
    settings = get_settings()
    inputs = [
        "parse-v2",
        Path(file.filename).suffix.lower(),
        file.content_type,
        options.model_dump(exclude={"kb_id", "document_id"}),
        str(settings.mineru_base_url),
        settings.parser_fallback_enabled,
        settings.vlm_image_explanations_enabled,
        settings.vlm_base_url,
        settings.vlm_model,
        settings.vlm_prompt,
        settings.vlm_max_tokens,
        settings.minio_bucket,
        settings.minio_endpoint,
        settings.minio_public_endpoint,
    ]
    digest = hashlib.sha256(file.content)
    digest.update(json.dumps(inputs, sort_keys=True).encode())
    return digest.hexdigest()


class ReusingDocumentParser:
    def __init__(self, parser, store, storage):
        self.parser, self.store, self.storage = parser, store, storage

    async def parse_fresh(self, file, options, progress_callback=None):
        parsed = await self.parser.parse(file, options, progress_callback=progress_callback)
        parsed.parse_options["signature"] = parse_signature(file, options)
        return parsed

    async def parse(self, file, options, progress_callback=None):
        cached = self.store.find_parsed(options.kb_id, parse_signature(file, options))
        if cached is None:
            return await self.parse_fresh(file, options, progress_callback)
        if cached.document_id == options.document_id:
            return cached
        # Each copy owns its files so purging either document cannot break the other.
        prefix = f"parsed/{sanitize_object_part(options.kb_id)}/"
        old = prefix + sanitize_object_part(cached.document_id) + "/"
        new = prefix + sanitize_object_part(options.document_id) + "/"
        mapping = {}
        assets = [*cached.image_object_keys, cached.content_list_object_key, cached.middle_json_object_key]
        for key in filter(None, assets):
            if not key.startswith(old):
                return await self.parse_fresh(file, options, progress_callback)
            mapping[key] = new + key[len(old) :]
        replacements = {self.storage.object_url(k): self.storage.object_url(v) for k, v in mapping.items()}

        def rewrite(text):
            for before, after in replacements.items():
                text = text.replace(before, after)
            return text

        # Source artifacts can disappear after a storage change. Re-extract on cache miss.
        from minio.error import S3Error

        try:
            for key, destination in mapping.items():
                data = await self.storage.get_bytes(key)
                if key in (cached.content_list_object_key, cached.middle_json_object_key):
                    data = rewrite(data.decode()).encode()
                await self.storage.put_bytes(destination, data, mimetypes.guess_type(key)[0])
        except S3Error as error:
            if error.code not in {"NoSuchKey", "NoSuchBucket", "NoSuchObject"}:
                raise
            return await self.parse_fresh(file, options, progress_callback)
        raw_key = build_raw_object_key(options.kb_id, options.document_id, file.filename)
        markdown_key = build_parsed_markdown_key(options.kb_id, options.document_id, file.filename)
        markdown = rewrite(cached.markdown_text)
        await self.storage.put_bytes(raw_key, file.content, file.content_type)
        await self.storage.put_bytes(markdown_key, markdown.encode(), "text/markdown; charset=utf-8")
        images = []
        for item in cached.image_explanation_chunks:
            key = mapping[item.image_object_key]
            url = self.storage.object_url(key)
            images.append(
                item.model_copy(
                    update={
                        "chunk_id": "img_chunk_" + uuid4().hex,
                        "image_url": url,
                        "image_object_key": key,
                        "page_content": rewrite(item.page_content),
                        "metadata": {
                            **item.metadata,
                            "document_id": options.document_id,
                            "image_url": url,
                            "image_object_key": key,
                        },
                    }
                )
            )
        if progress_callback:
            await progress_callback("parse_reused", {"raw_object_key": raw_key})
        return cached.model_copy(
            update={
                "raw_object_key": raw_key,
                "markdown_object_key": markdown_key,
                "markdown_text": markdown,
                "document_id": options.document_id,
                "source_uri": None,
                "content_list_object_key": mapping.get(cached.content_list_object_key),
                "middle_json_object_key": mapping.get(cached.middle_json_object_key),
                "image_object_keys": [mapping[k] for k in cached.image_object_keys],
                "image_explanation_chunks": images,
                "created_at": datetime.now(timezone.utc),
                "parse_options": {**cached.parse_options, **options.model_dump(), "cache_hit": True},
            }
        )
