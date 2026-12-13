# extraction/document_mapper.py
"""
Maps the JSON produced by the extraction pipeline to a domain Document.

This is the only place that knows the JSON layout. Layout noise emitted
by MinerU is dropped here, so the domain and the chunker never see it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import Iterator

from app.domain.entities.block import (
    Block,
    EquationBlock,
    ListBlock,
    TableBlock,
    TextBlock,
    VisualBlock,
    VisualKind,
)
from app.domain.entities.document import Document, DocumentMetadata
from app.domain.entities.section import Section
from app.domain.value_objects.ids import DocumentId, ImageId, TableId
from app.domain.value_objects.section_path import SectionPath

IGNORED_TYPES = frozenset(
    {"aside_text", "header", "footer", "page_number", "page_footnote"}
)


def _as_text(value) -> str:
    """Normalize a str, a list of str, or None into a single string."""
    if isinstance(value, list):
        return " ".join(str(item) for item in value if item).strip()
    return str(value or "").strip()


def _stable_image_id(image_path: str | None, fallback: int) -> ImageId:
    """
    Prefer the content-hash file name (stable across re-ingestions);
    fall back to a positional id only when no path is available.
    """
    if image_path:
        stem = Path(image_path).stem
        if stem:
            return ImageId(stem)
    return ImageId(f"image_{fallback}")


@dataclass
class _Counters:
    """Fallback id generators for assets that have no id in the JSON."""
    images: Iterator[int] = field(default_factory=lambda: count(1))
    tables: Iterator[int] = field(default_factory=lambda: count(1))


class DocumentMapper:
    def to_document(
        self,
        data: dict,
        document_id: DocumentId | None = None,
        file_path: Path | None = None,
    ) -> Document:
        """
        Map an extraction JSON to a domain Document.

        `document_id` defaults to `data["metadata"]["document_id"]`,
        which is the canonical source. Passing it explicitly is only
        needed for backwards compatibility with older JSONs that predate
        UUIDs.
        """
        meta = data.get("metadata") or {}

        if document_id is None:
            stored = meta.get("document_id")
            if not stored:
                raise ValueError(
                    "data has no metadata.document_id and no explicit "
                    "document_id was passed"
                )
            document_id = DocumentId(stored)

        root = self._map_section(
            data.get("content") or {},
            SectionPath.empty(),
            _Counters(),
        )

        document = Document(
            metadata=DocumentMetadata(
                document_id=document_id,
                filename=meta.get("source_file") or "",
                file_path=str(file_path) if file_path else "",
                file_size_bytes=(
                    file_path.stat().st_size
                    if file_path and file_path.is_file()
                    else 0
                ),
                page_count=int(meta.get("pages") or 0),
                title=meta.get("title_guess"),
                # --- Métadonnées 3GPP ---
                specification=meta.get("specification"),
                release=meta.get("release"),
                version=meta.get("version"),
                publication=meta.get("publication"),
            ),
            root=root,
        )

        return document

    # ------------------------------------------------------------------

    def _map_section(
        self,
        raw: dict,
        parent_path: SectionPath,
        counters: _Counters,
    ) -> Section:
        title = raw.get("title")
        path = parent_path.child(title) if title else parent_path

        blocks = [
            block
            for block in (
                self._map_block(item, counters)
                for item in raw.get("blocks") or []
            )
            if block is not None
        ]

        return Section(
            title=title,
            level=int(raw.get("level") or 0),
            page=raw.get("page"),
            path=path,
            blocks=blocks,
            subsections=[
                self._map_section(sub, path, counters)
                for sub in raw.get("subsections") or []
            ],
        )

    def _map_block(self, raw: dict, counters: _Counters) -> Block | None:
        kind = raw.get("type")
        page = raw.get("page")

        if kind in IGNORED_TYPES:
            return None

        if kind == "equation":
            latex = _as_text(raw.get("latex") or raw.get("text"))
            return EquationBlock(page=page, latex=latex) if latex else None

        if kind == "list":
            items = tuple(
                text
                for text in map(_as_text, raw.get("list_items") or [])
                if text
            )
            return ListBlock(page=page, items=items) if items else None

        if kind == "table":
            return self._map_table(raw, page, counters)

        if kind in ("image", "chart"):
            return self._map_visual(raw, kind, page, counters)

        # "text" and any unknown type: keep it only if it carries text.
        text = _as_text(raw.get("text"))
        return TextBlock(page=page, text=text) if text else None

    @staticmethod
    def _map_table(raw: dict, page, counters: _Counters) -> TableBlock:
        return TableBlock(
            page=page,
            table_id=TableId(raw.get("id") or f"table_{next(counters.tables)}"),
            columns=tuple(str(c) for c in raw.get("columns") or []),
            rows=tuple(
                tuple(None if cell is None else str(cell) for cell in row)
                for row in raw.get("rows") or []
            ),
            caption=_as_text(raw.get("caption")),
            footnote=_as_text(raw.get("footnote")),
            image_path=raw.get("image_path") or None,
        )

    @staticmethod
    def _map_visual(
        raw: dict,
        kind: str,
        page,
        counters: _Counters,
    ) -> VisualBlock:
        image_path = raw.get("image_path") or raw.get("img_path") or None

        return VisualBlock(
            page=page,
            kind=VisualKind(kind),
            image_id=_stable_image_id(image_path, next(counters.images)),
            image_path=image_path,
            caption=_as_text(raw.get("caption") or raw.get("chart_caption")),
            footnote=_as_text(raw.get("footnote") or raw.get("chart_footnote")),
        )