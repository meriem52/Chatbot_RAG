# app/domain/entities/document.py
from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.entities.section import Section
from app.domain.value_objects.ids import DocumentId


@dataclass
class DocumentMetadata:
    document_id: DocumentId
    filename: str
    file_path: str
    file_size_bytes: int
    page_count: int
    title: str | None = None
    # Champs 3GPP (nouveaux)
    specification: str | None = None    # ex. "TS 23.501"
    release: str | None = None          # ex. "18"
    version: str | None = None          # ex. "18.12.0"
    publication: str | None = None      # ex. "2025-09"


@dataclass
class Document:
    metadata: DocumentMetadata
    root: Section

    def find_section(self, title: str) -> Section | None:
        """DFS sur l'arbre pour retrouver une section par son titre exact."""
        def visit(section: Section) -> Section | None:
            if section.title == title:
                return section
            for sub in section.subsections:
                found = visit(sub)
                if found is not None:
                    return found
            return None
        return visit(self.root)