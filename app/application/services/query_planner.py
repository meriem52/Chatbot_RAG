# app/application/services/query_planner.py
"""
Decide whether a question needs planning, then split it into sub-questions
and reformulate each one into a search query.

The planner LLM call is made only when the question looks composite or
comparative. Simple questions go straight to retrieval.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from app.application.services.specification_routing import SpecificationRouter
from app.domain.repositories.llm import LLMPort

logger = logging.getLogger("paperlens.application.planner")

MAX_SUB_QUESTIONS = 4

_COMPLEX_HINTS = re.compile(
    r"\b(compare|comparison|compared|difference|differ|versus|vs|between|"
    r"and what|as well as|both)\b"
    r"|\?.*\?",
    re.IGNORECASE,
)
_SPEC_NUMBER = re.compile(r"\b\d{2}\.\d{3}\b")

PLANNER_PROMPT = """You prepare a question about 3GPP specifications for a search engine.

Return ONLY a JSON object, with no text before or after it:
{"sub_questions": [{"question": "...", "query": "...", "specification": "23.501" or null}]}

Rules:
- "question": one sub-question, written as the user asked it.
- "query": a search query in English, 4 to 12 words. Expand acronyms into their full names and add the main technical terms. Example: for "AMF" write "Access and Mobility Management Function AMF functions registration mobility".
- "specification": the 3GPP specification number named for this sub-question (for example "23.501"), otherwise null.
- If the question compares two specifications, create one sub-question per specification, with the same topic.
- If the question has several distinct parts, create one sub-question per part.
- Otherwise return exactly one sub-question.
- At most {max_sub} sub-questions.
- Default specification when none is named: {default_spec}.
"""


def needs_planning(question: str) -> bool:
    """True when the question looks composite or comparative."""
    if _COMPLEX_HINTS.search(question):
        return True
    return len(set(_SPEC_NUMBER.findall(question))) > 1


@dataclass(frozen=True)
class SubQuestion:
    question: str
    query: str
    specification: str | None  # canonical spec, or None = all specs


class QueryPlanner:
    def __init__(self, llm: LLMPort, router: SpecificationRouter) -> None:
        self.llm = llm
        self.router = router

    def plan(
        self,
        question: str,
        explicit_spec: str | None,
    ) -> list[SubQuestion]:
        """explicit_spec is already canonical (or None)."""
        single = [SubQuestion(question, question, explicit_spec)]

        if not needs_planning(question):
            logger.info("Question is simple, planner skipped.")
            return single

        prompt = (
            PLANNER_PROMPT
            .replace("{max_sub}", str(MAX_SUB_QUESTIONS))
            .replace("{default_spec}", explicit_spec or "none")
        )

        try:
            raw = self.llm.generate(prompt, f"Question:\n{question}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Planner failed (%s), using the question as is.", exc)
            return single

        data = self._parse_json(raw)
        if not data:
            logger.warning("Planner returned invalid JSON, using the question as is.")
            return single

        subs: list[SubQuestion] = []
        seen: set[str] = set()

        for item in (data.get("sub_questions") or [])[:MAX_SUB_QUESTIONS]:
            if not isinstance(item, dict):
                continue

            sub_question = str(item.get("question") or "").strip()
            if not sub_question or sub_question.lower() in seen:
                continue
            seen.add(sub_question.lower())

            query = str(item.get("query") or sub_question).strip()
            spec = explicit_spec or self._safe_spec(item.get("specification"))

            subs.append(SubQuestion(sub_question, query, spec))

        return subs or single

    def _safe_spec(self, value: object) -> str | None:
        if not value:
            return None
        try:
            return self.router.resolve(str(value))
        except ValueError:
            return None

    @staticmethod
    def _parse_json(raw: str) -> dict | None:
        text = re.sub(r"```(?:json)?", "", raw or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None