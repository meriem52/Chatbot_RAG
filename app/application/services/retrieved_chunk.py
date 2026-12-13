# app/application/services/retrieved_chunk.py
"""
Light application-level view of a chunk.

Document name, specification, pages and section come from the chunk
catalog (all_chunks.json), not from the vector/BM25 payloads, which do
not contain them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# MinerU page_idx is 0-based. Set to 0 if your pages are already 1-based.
PAGE_OFFSET = 1


@dataclass(frozen=True)
class CatalogChunk:
    chunk_id: str
    specification: str
    document_title: str
    section: str
    pages: tuple[int, ...]
    text: str
    token_count: int


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int  # 1-based position in the context, used by [S#] markers
    score: float
    chunk: CatalogChunk


def load_catalog(path: Path) -> dict[str, CatalogChunk]:
    if not path.is_file():
        raise FileNotFoundError(f"Chunk catalog not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    catalog: dict[str, CatalogChunk] = {}

    for item in raw:
        chunk_id = item.get("chunk_id")
        if not chunk_id:
            continue

        meta = item.get("metadata") or {}
        page_idx = meta.get("page_idx")
        pages = (
            (int(page_idx) + PAGE_OFFSET,)
            if page_idx is not None
            else ()
        )

        catalog[chunk_id] = CatalogChunk(
            chunk_id=chunk_id,
            specification=item.get("specification") or "spécification inconnue",
            document_title=item.get("document_title") or "",
            section=meta.get("path_section") or "",
            pages=pages,
            text=item.get("text") or "",
            token_count=int(item.get("token_count") or 0),
        )

    return catalog