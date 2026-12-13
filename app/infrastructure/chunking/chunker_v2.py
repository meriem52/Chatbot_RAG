# app/infrastructure/chunking/chunker_v2.py
"""
Hierarchical, page-aware chunker for TS 3GPP specs.

Rules
-----
1. A chunk NEVER spans two pages: as soon as `page_idx` changes, the
   current buffer is flushed.
2. A chunk NEVER spans two sections: as soon as `path_section` changes,
   the buffer is flushed.
3. Text items are packed together only if they share the same page
   AND the same path_section AND the cumulative token count (plus
   overlap) stays under `max_tokens`.
4. Overlap is only applied WITHIN the same page: the tail of the
   previous chunk is prepended to the next one, never across pages.
5. Tables (type "table") store their content in `table_body` as HTML
   `<table>...</table>`. They are parsed to columns/rows, rendered as
   Markdown, and:
     - one chunk if the whole Markdown fits under `max_tokens`;
     - multiple chunks otherwise, each repeating caption+header+footnote.
6. Images / charts are always one chunk each, never merged.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Iterable

logger = logging.getLogger("paperlens.infrastructure.chunking")


# ----------------------------------------------------------------------
# Token counting (approximate, ~4 chars/token)
# ----------------------------------------------------------------------


def count_tokens(text: str) -> int:
    """Approximate token count: ~4 characters per token."""
    if not text:
        return 0
    return max(1, len(text) // 4)


# ----------------------------------------------------------------------
# HTML table parser (MinerU `table_body`)
# ----------------------------------------------------------------------


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs) -> None:
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag) -> None:
        if tag in ("td", "th") and self._cell is not None:
            if self._row is None:
                self._row = []
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_table_html(html: str) -> tuple[list[str], list[list[str]]]:
    """Return (columns, rows) from a MinerU `table_body` HTML string."""
    if not html:
        return [], []
    p = _TableParser()
    p.feed(html)
    if not p.rows:
        return [], []
    return p.rows[0], p.rows[1:]


def _cell_md(value) -> str:
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def render_table_md(
    columns: list[str],
    rows: list[list[str]],
    caption: str = "",
    footnote: str = "",
    label: str = "",
) -> str:
    parts: list[str] = []
    title = f"{caption} {label}".strip()
    if title:
        parts.append(f"**{title}**")

    if columns:
        header = "| " + " | ".join(_cell_md(c) for c in columns) + " |"
        sep = "| " + " | ".join("---" for _ in columns) + " |"
        data = [
            "| " + " | ".join(
                _cell_md(c) for c in (list(r) + [""] * len(columns))[: len(columns)]
            ) + " |"
            for r in rows
        ]
        parts.append("\n".join([header, sep, *data]))

    if footnote:
        parts.append(f"*{footnote}*")

    return "\n\n".join(parts).strip()


# ----------------------------------------------------------------------
# Data model + grouping
# ----------------------------------------------------------------------


@dataclass
class Section:
    """A run of items sharing the same path_section."""

    path_section: str
    items: list[dict] = field(default_factory=list)


def group_by_section(items: Iterable[dict]) -> list[Section]:
    sections: list[Section] = []
    current: Section | None = None

    for item in items:
        ps = item.get("path_section") or ""
        if current is None or current.path_section != ps:
            current = Section(path_section=ps)
            sections.append(current)
        current.items.append(item)

    return sections


def group_by_page(items: list[dict]) -> list[list[dict]]:
    pages: list[list[dict]] = []
    current_page = None
    current_group: list[dict] = []

    for item in items:
        p = item.get("page_idx")
        if current_page is None or p != current_page:
            if current_group:
                pages.append(current_group)
            current_page = p
            current_group = [item]
        else:
            current_group.append(item)

    if current_group:
        pages.append(current_group)

    return pages


# ----------------------------------------------------------------------
# Table chunking
# ----------------------------------------------------------------------


def chunk_table(item: dict, max_tokens: int) -> list[str]:
    """Split one table item into one or more Markdown chunks."""
    html = item.get("table_body") or ""
    caption = item.get("table_caption") or item.get("caption") or ""
    footnote = item.get("table_footnote") or item.get("footnote") or ""
    if isinstance(caption, list):
        caption = " ".join(caption)
    if isinstance(footnote, list):
        footnote = " ".join(footnote)
    caption = caption.strip()
    footnote = footnote.strip()

    columns, rows = parse_table_html(html)

    if not columns:
        fallback = "\n\n".join(p for p in (caption, footnote) if p)
        if not fallback:
            logger.warning(
                "Table on page %s has no HTML and no caption; skipped",
                item.get("page_idx"),
            )
            return []
        return [fallback]

    whole = render_table_md(columns, rows, caption, footnote)
    if count_tokens(whole) <= max_tokens:
        return [whole]

    overhead = count_tokens(
        render_table_md(columns, [], caption, footnote, label="(part 99/99)")
    )
    budget = max(max_tokens - overhead, 50)

    groups: list[list[list[str]]] = []
    current: list[list[str]] = []
    used = 0

    for row in rows:
        row_md = "| " + " | ".join(
            _cell_md(c) for c in (list(row) + [""] * len(columns))[: len(columns)]
        ) + " |"
        cost = count_tokens(row_md) + 1

        if cost > budget and not current:
            groups.append([row])
            continue

        if current and used + cost > budget:
            groups.append(current)
            current, used = [], 0

        current.append(row)
        used += cost

    if current:
        groups.append(current)

    if len(groups) <= 1:
        return [render_table_md(columns, rows, caption, footnote)]

    return [
        render_table_md(
            columns, group, caption, footnote,
            label=f"(part {i}/{len(groups)})",
        )
        for i, group in enumerate(groups, 1)
    ]


# ----------------------------------------------------------------------
# Chunk payload
# ----------------------------------------------------------------------


@dataclass
class ChunkPayload:
    text: str
    type: str  # "text" | "table" | "image" | "chart"
    page_idx: int
    path_section: str
    image_path: str | None = None


# ----------------------------------------------------------------------
# Main chunker
# ----------------------------------------------------------------------


def chunk_document(
    items: list[dict],
    max_tokens: int = 512,
    overlap: int = 64,
) -> list[ChunkPayload]:
    """Chunk the full item list according to the module docstring rules."""
    chunks: list[ChunkPayload] = []

    for section in group_by_section(items):
        for page_items in group_by_page(section.items):
            chunks.extend(
                _chunk_page_items(
                    page_items,
                    section.path_section,
                    max_tokens,
                    overlap,
                )
            )

    return chunks


def _chunk_page_items(
    page_items: list[dict],
    path_section: str,
    max_tokens: int,
    overlap: int,
) -> list[ChunkPayload]:
    chunks: list[ChunkPayload] = []
    text_buffer: list[dict] = []

    def flush_text() -> None:
        nonlocal text_buffer
        if not text_buffer:
            return
        chunks.extend(
            _chunk_text_run(text_buffer, path_section, max_tokens, overlap)
        )
        text_buffer = []

    for item in page_items:
        kind = item.get("type", "text")

        if kind in ("text", "list"):
            text_buffer.append(item)
            continue

        flush_text()

        if kind == "table":
            for text in chunk_table(item, max_tokens):
                chunks.append(
                    ChunkPayload(
                        text=text,
                        type="table",
                        page_idx=item.get("page_idx", 0),
                        path_section=path_section,
                        image_path=(
                            item.get("img_path") or item.get("image_path")
                        ),
                    )
                )
        elif kind in ("image", "chart"):
            caption = item.get("caption") or item.get("image_caption") or ""
            footnote = item.get("footnote") or item.get("image_footnote") or ""
            if isinstance(caption, list):
                caption = " ".join(caption)
            if isinstance(footnote, list):
                footnote = " ".join(footnote)
            text = "\n\n".join(
                p for p in (caption.strip(), footnote.strip()) if p
            )
            if not text:
                logger.debug(
                    "Skipping %s without caption (page %s)",
                    kind, item.get("page_idx"),
                )
                continue
            chunks.append(
                ChunkPayload(
                    text=text,
                    type=kind,
                    page_idx=item.get("page_idx", 0),
                    path_section=path_section,
                    image_path=(
                        item.get("img_path") or item.get("image_path")
                    ),
                )
            )

    flush_text()
    return chunks


def _chunk_text_run(
    run: list[dict],
    path_section: str,
    max_tokens: int,
    overlap: int,
) -> list[ChunkPayload]:
    payloads: list[ChunkPayload] = []
    if not run:
        return payloads

    units: list[tuple[str, int]] = []
    for item in run:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        units.append((text, count_tokens(text)))

    if not units:
        return payloads

    buffer: list[tuple[str, int]] = []
    used = 0
    sep = "\n\n"
    sep_tokens = count_tokens(sep)

    def flush() -> None:
        nonlocal buffer, used
        if not buffer:
            return
        text = sep.join(t for t, _ in buffer)
        payloads.append(
            ChunkPayload(
                text=text,
                type="text",
                page_idx=run[0].get("page_idx", 0),
                path_section=path_section,
            )
        )

        tail: list[tuple[str, int]] = []
        tail_tokens = 0
        for unit in reversed(buffer):
            cost = unit[1] + (sep_tokens if tail else 0)
            if tail_tokens + cost > overlap:
                break
            tail.insert(0, unit)
            tail_tokens += cost

        buffer = tail
        used = tail_tokens

    for unit in units:
        cost = unit[1] + (sep_tokens if buffer else 0)

        if buffer and used + cost > max_tokens:
            flush()
            cost = unit[1] + (sep_tokens if buffer else 0)
            if used + cost > max_tokens:
                buffer = []
                used = 0
                cost = unit[1]

        buffer.append(unit)
        used += cost

    if buffer:
        text = sep.join(t for t, _ in buffer)
        payloads.append(
            ChunkPayload(
                text=text,
                type="text",
                page_idx=run[0].get("page_idx", 0),
                path_section=path_section,
            )
        )

    return payloads