from functools import lru_cache
from pathlib import Path
import hashlib
import os
import tempfile


@lru_cache
def offline_encoder():
    # tiktoken may otherwise download a vocabulary during the first query.
    url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    cache = Path(os.environ.get("TIKTOKEN_CACHE_DIR", Path(tempfile.gettempdir()) / "data-gym-cache"))
    if (cache / hashlib.sha1(url.encode()).hexdigest()).exists():
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    return None


def assemble(store, matches, settings):
    """Keep hits first, then eligible neighbors. Never expand into a different document."""
    candidates = list(matches)
    if settings.include_neighbors and hasattr(store, "neighbors"):
        for hit in matches:
            candidates.extend(store.neighbors(hit))
    remaining = settings.context_token_budget
    result = []
    seen = set()
    encoding = offline_encoder()
    for doc in candidates:
        key = doc.metadata.get("chunk_id")
        if key in seen:
            continue
        # UTF-8 bytes are a conservative bound when tokenizer data isn't installed.
        size = len(encoding.encode_ordinary(doc.page_content)) if encoding else len(doc.page_content.encode())
        if size > remaining:
            if result or not remaining:
                continue
            # Keep a useful excerpt even when the highest-ranked chunk exceeds the whole budget.
            if encoding:
                content = encoding.decode_bytes(
                    encoding.encode_ordinary(doc.page_content)[:remaining]
                ).decode("utf-8", "ignore")
            else:
                content = doc.page_content.encode()[:remaining].decode("utf-8", "ignore")
            doc = doc.model_copy(
                update={"page_content": content, "metadata": {**doc.metadata, "truncated": True}}
            )
            size = remaining
        result.append(doc)
        seen.add(key)
        remaining -= size
    return result
