# app/application/answer_question.py
"""
Use case: answer a question strictly from retrieved chunks.

Context budget:
    - one specification (or a sub-question on one spec) -> CHUNKS_PER_SPEC chunks
    - all specifications (comparison / multi-spec)      -> CHUNKS_PER_SPEC per spec

Pipeline:

    question + optional specification
      ↓
    query planner (only for composite or comparative questions)
      ↓  for each sub-question:
    query expansion (3GPP acronyms expanded) + question
      ↓
    hybrid retrieval (BM25 + dense, RRF)
      ↓
    keep chunks of the sub-question's specification(s), section diversity
      ↓
    LLM answer from [S#] markers only
      ↓
    markers -> verified sources (specification, pages, section)
      ↓
    term check (unsupported technical terms flagged)
      ↓
    merge the sub-answers
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from app.application.services.citation_formatter import apply_citations
from app.application.services.context_builder import build_context
from app.application.services.hybrid_retriever import HybridRetriever
from app.application.services.query_planner import QueryPlanner, SubQuestion
from app.application.services.retrieved_chunk import (
    CatalogChunk,
    RetrievedChunk,
)
from app.application.services.specification_routing import (
    SpecificationRouter,
)
from app.config.settings import Settings
from app.domain.repositories.bm25_index import BM25IndexPort
from app.domain.repositories.embedder import EmbedderPort
from app.domain.repositories.llm import LLMPort
from app.domain.repositories.vector_store import VectorStorePort

logger = logging.getLogger("paperlens.application.answer")

CHUNKS_PER_SPEC = 10    # chunks given to the LLM, per spec (or per sub-question)
MAX_PER_SECTION = 2     # avoid many chunks from the same section
CANDIDATE_POOL = 1000   # candidates scanned before filtering

NOT_FOUND = "I could not find this information in the documents."

# 3GPP acronyms: the expansion is added to the search query so that
# definitional sections (e.g. "6.2.1 AMF") rank higher.
ACRONYMS: dict[str, str] = {
    "AMF": "Access and Mobility Management Function",
    "SMF": "Session Management Function",
    "UPF": "User Plane Function",
    "NRF": "Network Repository Function",
    "PCF": "Policy Control Function",
    "UDM": "Unified Data Management",
    "AUSF": "Authentication Server Function",
    "NSSF": "Network Slice Selection Function",
    "UE": "User Equipment",
    "PDU": "Protocol Data Unit",
    "QoS": "Quality of Service",
    "NAS": "Non-Access Stratum",
    "5GMM": "5G Mobility Management",
    "5GSM": "5G Session Management",
    "GUAMI": "Globally Unique AMF Identifier",
    "5G-GUTI": "5G Globally Unique Temporary Identifier",
}

# Technical terms checked against the cited chunks (uppercase tokens).
_TERM = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*\b")
_TERM_IGNORE = {"I", "A", "THE", "AND", "OR", "NOT", "IF", "IS", "TS", "SA"}

SYSTEM_PROMPT = f"""You are PaperLens, an assistant that answers questions about 3GPP technical specifications.

Strict rules:
1. Use ONLY the information written in the context chunks. Never use your own knowledge, even if you know the answer.
2. Use only the relevant information: ignore chunks or parts of chunks that do not answer the question.
3. Answer the question exactly as asked. Do not add related topics, examples, procedures or consequences that were not requested.
4. Write at most 4 short sentences, in English.
5. Every sentence must be directly supported by the chunk you cite. Never add terms, identifiers or details that are not written in the cited chunk (for example do not mention TAI unless the chunk mentions it).
6. After each sentence, cite the chunk(s) that directly support it, using the markers exactly as written in the context, for example [S2] or [S1, S3]. Never cite a chunk that does not support the sentence.
7. Never write document names, section titles, page numbers or bibliographic numbers such as [12]. The application adds the sources from the markers.
8. If the chunks do not contain the information needed to answer, reply with exactly this sentence and nothing else:
{NOT_FOUND}
Do not guess. Do not invent. If you know the answer but it is not in the chunks, reply with the sentence above.
"""


@dataclass(frozen=True)
class Routing:
    specification: str | None
    candidates_scanned: int
    eligible_candidates: int
    selected: int
    quota: str


@dataclass
class SubAnswer:
    sub: SubQuestion
    search_text: str
    routing: Routing
    chunks: list[RetrievedChunk]
    raw_answer: str
    final_answer: str
    cited_ranks: list[int]
    citation_ok: bool
    not_found: bool
    unsupported_terms: list[str]
    llm_stats: dict[str, Any] | None


@dataclass
class Answer:
    question: str
    sub_answers: list[SubAnswer]
    final_answer: str


def expand_query(text: str) -> str:
    """Append the full name of every known acronym found in the text."""
    extra = []
    for acronym, expansion in ACRONYMS.items():
        if re.search(rf"\b{re.escape(acronym)}\b", text):
            extra.append(expansion)
    return f"{text} {' '.join(extra)}".strip()


def unsupported_terms(answer: str, chunks: list[RetrievedChunk]) -> list[str]:
    """Technical terms in the answer that appear in none of the cited chunks."""
    if not chunks:
        return []
    source = " ".join(item.chunk.text for item in chunks).upper()
    found = []
    for term in _TERM.findall(answer):
        if term in _TERM_IGNORE or term.isdigit():
            continue
        if term not in source and term not in found:
            found.append(term)
    return found


class AnswerQuestionUseCase:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbedderPort,
        vector_store: VectorStorePort,
        bm25_index: BM25IndexPort,
        llm: LLMPort,
        catalog: dict[str, CatalogChunk],
        router: SpecificationRouter,
    ) -> None:
        self.llm = llm
        self.catalog = catalog
        self.router = router
        self.max_context_tokens = settings.max_context_tokens
        self.planner = QueryPlanner(llm, router)

        self.retriever = HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            rrf_k=settings.rrf_k,
            use_bm25=True,
            use_dense=True,
            use_rrf=True,
        )

    def run(
        self,
        question: str,
        specification: str | None,
    ) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("La question est vide.")

        explicit = self.router.resolve(specification)

        plan = self.planner.plan(question, explicit)
        logger.info("Planner produced %d sub-question(s)", len(plan))

        sub_answers = [self._answer_sub(sub) for sub in plan]

        return Answer(
            question=question,
            sub_answers=sub_answers,
            final_answer=self._merge(sub_answers),
        )

    def _answer_sub(self, sub: SubQuestion) -> SubAnswer:
        allowed = (
            self.router.allowed_ids(sub.specification)
            if sub.specification
            else None
        )

        base = (
            sub.query
            if sub.query.strip().lower() == sub.question.strip().lower()
            else f"{sub.query} {sub.question}"
        )
        search_text = expand_query(base)

        fused = self.retriever.retrieve(search_text, top_k=CANDIDATE_POOL)
        chunks, scanned, eligible, quota = self._select(
            fused, allowed, sub.specification,
        )

        routing = Routing(
            specification=sub.specification,
            candidates_scanned=scanned,
            eligible_candidates=eligible,
            selected=len(chunks),
            quota=quota,
        )

        if not chunks:
            return SubAnswer(
                sub=sub,
                search_text=search_text,
                routing=routing,
                chunks=[],
                raw_answer="",
                final_answer=NOT_FOUND,
                cited_ranks=[],
                citation_ok=True,
                not_found=True,
                unsupported_terms=[],
                llm_stats=None,
            )

        user_prompt = (
            f"Question:\n{sub.question}\n\n"
            f"Context chunks:\n{build_context(chunks)}\n\n"
            "Answer:"
        )

        raw = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        llm_stats = getattr(self.llm, "last_stats", None)

        not_found = NOT_FOUND.lower() in raw.lower()

        if not_found:
            final, cited_ranks, citation_ok, flagged = NOT_FOUND, [], True, []
        else:
            final, cited = apply_citations(raw, chunks)
            cited_ranks = [item.rank for item in cited]
            citation_ok = bool(cited_ranks)
            flagged = unsupported_terms(
                final, [item for item in chunks if item.rank in cited_ranks],
            )
            if flagged:
                logger.warning(
                    "Terms not found in cited chunks: %s", ", ".join(flagged),
                )

        return SubAnswer(
            sub=sub,
            search_text=search_text,
            routing=routing,
            chunks=chunks,
            raw_answer=raw,
            final_answer=final,
            cited_ranks=cited_ranks,
            citation_ok=citation_ok,
            not_found=not_found,
            unsupported_terms=flagged,
            llm_stats=llm_stats,
        )

    @staticmethod
    def _merge(sub_answers: list[SubAnswer]) -> str:
        if len(sub_answers) == 1:
            return sub_answers[0].final_answer

        blocks = []
        for sa in sub_answers:
            label = sa.sub.specification or "all specifications"
            blocks.append(f"[{label}] {sa.sub.question}\n{sa.final_answer}")
        return "\n\n".join(blocks)

    def _select(
        self,
        fused: list[tuple[str, float, dict[str, Any]]],
        allowed: set[str] | None,
        specification: str | None,
    ) -> tuple[list[RetrievedChunk], int, int, str]:
        """Keep the best chunks: CHUNKS_PER_SPEC per spec, section diversity."""
        per_spec_quota = specification is None
        quota_desc = (
            f"{CHUNKS_PER_SPEC} par spécification"
            if per_spec_quota
            else f"{CHUNKS_PER_SPEC} au total (spécification {specification})"
        )

        selected: list[RetrievedChunk] = []
        section_count: dict[str, int] = defaultdict(int)
        spec_count: dict[str, int] = defaultdict(int)
        eligible = 0
        tokens = 0

        for chunk_id, score, _payload in fused:
            if allowed is not None and chunk_id not in allowed:
                continue

            eligible += 1

            chunk = self.catalog.get(chunk_id)
            if chunk is None:
                logger.warning("Chunk %s missing from catalog, skipped", chunk_id)
                continue

            spec = chunk.specification

            if per_spec_quota:
                if spec_count[spec] >= CHUNKS_PER_SPEC:
                    continue
            elif len(selected) >= CHUNKS_PER_SPEC:
                break

            section_key = f"{spec}|{chunk.section or chunk_id}"
            if section_count[section_key] >= MAX_PER_SECTION:
                continue

            if tokens + chunk.token_count > self.max_context_tokens:
                continue

            selected.append(
                RetrievedChunk(
                    rank=len(selected) + 1,
                    score=float(score),
                    chunk=chunk,
                )
            )
            section_count[section_key] += 1
            spec_count[spec] += 1
            tokens += chunk.token_count

            if per_spec_quota and self._quota_reached(spec_count):
                break

        return selected, len(fused), eligible, quota_desc

    def _quota_reached(self, spec_count: dict[str, int]) -> bool:
        return all(
            spec_count.get(spec, 0) >= CHUNKS_PER_SPEC
            for spec in self.router.available()
        )