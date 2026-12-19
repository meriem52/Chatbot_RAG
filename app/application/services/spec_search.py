# app/application/services/spec_search.py
"""
Search session shared by the agentic modes (OpenAI Agents SDK and ReAct).

One session lives for one question. Each search reuses the hybrid
retriever and the chunk selection of AnswerQuestionUseCase (routing by
specification, section diversity, token budget), and gives every chunk a
stable [S#] rank for the whole session: a chunk found by two searches
keeps the same marker, so citations stay valid across tool calls.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.application.answer_question import (
    CANDIDATE_POOL,
    AnswerQuestionUseCase,
    expand_query,
)
from app.application.services.context_builder import build_context
from app.application.services.retrieved_chunk import RetrievedChunk
from app.application.services.specification_routing import (
    SpecificationRouter,
)

logger = logging.getLogger("paperlens.application.search")

TOOL_TOP_K = 6  # chunks returned by one search


@dataclass
class SearchSession:
    use_case: AnswerQuestionUseCase
    router: SpecificationRouter
    top_k: int = TOOL_TOP_K
    chunks: list[RetrievedChunk] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list)
    _rank_by_id: dict[str, int] = field(default_factory=dict)

    def list_specifications(self) -> str:
        return ", ".join(self.router.available()) or "(index is empty)"

    def search(self, query: str, specification: str | None = None) -> str:
        """Run one search and return the chunks rendered with [S#] headers."""
        query = (query or "").strip()
        if not query:
            return "Error: the query is empty."

        try:
            spec = self.router.resolve(specification)
        except ValueError as exc:
            return f"Error: {exc}"

        allowed = self.router.allowed_ids(spec) if spec else None
        search_text = expand_query(query)

        fused = self.use_case.retriever.retrieve(
            search_text, top_k=CANDIDATE_POOL,
        )
        selected, _scanned, _eligible, _quota = self.use_case._select(
            fused, allowed, spec,
        )
        chunks = self._register(selected[: self.top_k])

        self.searches.append({
            "query": query,
            "search_text": search_text,
            "specification": spec,
            "chunk_ids": [item.chunk.chunk_id for item in chunks],
            "ranks": [item.rank for item in chunks],
        })
        logger.info("search(%r, %s) -> %d chunks",
                    query, spec or "all", len(chunks))

        if not chunks:
            return "No chunk found for this search."
        return build_context(chunks)

    def _register(self, items: list[RetrievedChunk]) -> list[RetrievedChunk]:
        out = []
        for item in items:
            chunk_id = item.chunk.chunk_id
            rank = self._rank_by_id.get(chunk_id)
            if rank is None:
                rank = len(self.chunks) + 1
                self._rank_by_id[chunk_id] = rank
                self.chunks.append(
                    RetrievedChunk(rank=rank, score=item.score, chunk=item.chunk)
                )
            out.append(self.chunks[rank - 1])
        return out
