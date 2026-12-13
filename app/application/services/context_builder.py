# app/application/services/context_builder.py
"""Build the context sent to the LLM. Each chunk is prefixed by [S#]."""

from __future__ import annotations

from app.application.services.retrieved_chunk import RetrievedChunk

_SEPARATOR = "\n\n---\n\n"


def build_context(chunks: list[RetrievedChunk]) -> str:
    return _SEPARATOR.join(_render(item) for item in chunks)


def _render(item: RetrievedChunk) -> str:
    chunk = item.chunk

    pages = (
        ", ".join(f"p.{p}" for p in chunk.pages)
        if chunk.pages
        else "n/a"
    )
    section = chunk.section or "root"

    header = (
        f"[S{item.rank} | spec={chunk.specification} | "
        f"section={section} | pages={pages}]"
    )
    return f"{header}\n{chunk.text}"