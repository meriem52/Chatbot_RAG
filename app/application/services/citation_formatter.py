# app/application/services/citation_formatter.py
"""
Replace [S#] markers by verified sources built from the catalog.

The LLM never writes document names, sections or pages: they are taken
from the chunk that the marker points to. Sections are shortened to their
last heading to keep citations readable.
"""

from __future__ import annotations

import re

from app.application.services.retrieved_chunk import RetrievedChunk

# Marker groups: [S1], [S1, S3], [S2 | S4], [S1][S2] (adjacent groups merged)
_ITEM = r"S\d+"
_SEP = r"\s*[,;|/&]\s*"
_GROUP = rf"\[\s*{_ITEM}(?:{_SEP}{_ITEM})*\s*\]"
_RUN = re.compile(rf"{_GROUP}(?:\s*{_GROUP})*", re.IGNORECASE)

# The LLM sometimes echoes a whole header: "[S2 | spec=... | pages=...]"
_HEADER_ECHO = re.compile(r"\[\s*(S\d+)\s*\|[^\[\]]*\]", re.IGNORECASE)
_ITEM_NUMBER = re.compile(r"S(\d+)", re.IGNORECASE)


def _short_section(section: str) -> str:
    """'5 High level features > 5.21 ... > 5.21.2.3 Procedure for AMF Auto-recovery'
    -> '5.21.2.3 Procedure for AMF Auto-recovery'."""
    if not section:
        return ""
    return section.split(">")[-1].strip()


def format_source(item: RetrievedChunk) -> str:
    chunk = item.chunk

    if not chunk.pages:
        page_text = "page inconnue"
    elif len(chunk.pages) == 1:
        page_text = f"p. {chunk.pages[0]}"
    else:
        page_text = "pp. " + ", ".join(str(p) for p in chunk.pages)

    parts = [chunk.specification, page_text]
    short = _short_section(chunk.section)
    if short:
        parts.append(f"§ {short}")

    return ", ".join(parts)


def apply_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, list[RetrievedChunk]]:
    """
    Return (answer with verified sources, chunks actually cited).

    Markers pointing to unknown ranks are removed. Bibliographic numbers
    such as [3] are left untouched because markers must start with S.
    """
    by_rank = {item.rank: item for item in chunks}
    cited: dict[int, RetrievedChunk] = {}

    def replace(match: re.Match) -> str:
        sources: list[str] = []

        for number in _ITEM_NUMBER.findall(match.group(0)):
            item = by_rank.get(int(number))
            if item is None:
                continue

            cited[item.rank] = item
            text = format_source(item)
            if text not in sources:
                sources.append(text)

        if not sources:
            return ""

        return "(Source : " + " ; ".join(sources) + ")"

    text = _HEADER_ECHO.sub(lambda m: f"[{m.group(1).upper()}]", answer)
    text = _RUN.sub(replace, text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)

    return text.strip(), [cited[r] for r in sorted(cited)]