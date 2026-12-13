# extraction/document_builder.py
from __future__ import annotations

import re
from pathlib import Path

from .hierarchy import (
    detect_logical_level,
    extract_section_number,
    has_section_number,
    is_toc_entry,
    strip_section_number,
)
from .page_filter import is_page_header_or_footer, parse_version_line
from .utils import join_value


# ----------------------------------------------------------------------
# Heading detection
# ----------------------------------------------------------------------

# Heading qui déclenche le vrai début du document ("1  Scope").
_FIRST_SECTION = re.compile(r"^1\s+Scope\b", re.IGNORECASE)

# Longueur max d'un vrai titre de section 3GPP. Au-delà, on considère
# qu'il s'agit d'un paragraphe qui commence par un nombre.
_MAX_HEADING_LENGTH = 120

# Ponctuation de fin de phrase : un vrai titre n'en contient jamais.
_SENTENCE_END = re.compile(r"[.;:!?]\s")


def is_numbered_heading(text: str) -> bool:
    """
    True si le texte ressemble à un titre de section 3GPP.

    Critères :
      - commence par X, X.Y, X.Y.Z, X.Y.Z.H, X.Y.Z.H.G
        ou Annex A, ou A.1 / D.7.1 / K.2.2.1 / N.2.3
      - pas de leader de TOC ('. . . . 42')
      - pas de ponctuation de fin de phrase après le numéro
      - reste court (<= 120 caractères)
      - le titre (sans le numéro) n'est pas vide
    """
    text = (text or "").strip()
    if not text or len(text) > _MAX_HEADING_LENGTH:
        return False
    if is_toc_entry(text):
        return False
    if not has_section_number(text):
        return False

    title_only = strip_section_number(text).strip()
    if not title_only:
        return False

    if _SENTENCE_END.search(title_only):
        return False

    return True


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def page_number(item: dict) -> int | None:
    """Convert MinerU's 0-based page index to a 1-based page number."""
    page = item.get("page_idx")
    return page + 1 if isinstance(page, int) else None


def resolve_path(base_dir: Path, relative: str) -> str:
    """Resolve a MinerU relative asset path to an absolute path."""
    return str((base_dir / relative).resolve()) if relative else ""


def new_section(title, level, page):
    return {
        "title": title,
        "level": level,
        "page": page,
        "blocks": [],
        "subsections": [],
    }


# ----------------------------------------------------------------------
# Items -> blocks
# ----------------------------------------------------------------------


def to_block(item: dict, base_dir: Path) -> dict | None:
    kind = item.get("type", "unknown")
    page = page_number(item)

    if kind == "text":
        text = (item.get("text") or "").strip()
        if text:
            return {"type": "text", "text": text, "page": page}
        return None

    if kind == "equation":
        latex = (item.get("text") or "").strip()
        if latex:
            return {"type": "equation", "latex": latex, "page": page}
        return None

    if kind == "table":
        block = {
            "type": "table",
            "caption": join_value(item.get("table_caption")),
            "footnote": join_value(item.get("table_footnote")),
            "page": page,
            "mineru_html": item.get("table_body", "") or "",
        }
        if item.get("img_path"):
            block["image_path"] = resolve_path(base_dir, item["img_path"])
        return block

    if kind == "image":
        return {
            "type": "image",
            "caption": join_value(item.get("image_caption")),
            "footnote": join_value(item.get("image_footnote")),
            "image_path": resolve_path(base_dir, item.get("img_path", "")),
            "page": page,
        }

    if kind == "chart":
        return {
            "type": "chart",
            "caption": join_value(item.get("chart_caption")),
            "footnote": join_value(item.get("chart_footnote")),
            "image_path": resolve_path(base_dir, item.get("img_path", "")),
            "page": page,
        }

    block = {k: v for k, v in item.items() if k != "page_idx"}
    block["page"] = page
    return block


# ----------------------------------------------------------------------
# Section context / TOC
# ----------------------------------------------------------------------


def get_section_context(stack: list[dict]) -> dict:
    sections = [s for s in stack if s.get("level", 0) > 0]
    if not sections:
        return {
            "section": None,
            "subsection": None,
            "section_path": [],
            "section_number": None,
            "section_title": None,
        }

    section = None
    subsection = None
    for current in sections:
        level = current.get("level", 0)
        if level == 1:
            section = current.get("title")
            subsection = None
        elif level >= 2:
            if section is None:
                section = current.get("title")
            else:
                subsection = current.get("title")

    deepest = sections[-1].get("title") or ""
    return {
        "section": section,
        "subsection": subsection,
        "section_path": [s.get("title") for s in sections if s.get("title")],
        "section_number": extract_section_number(deepest),
        "section_title": strip_section_number(deepest),
    }


def build_toc(root: dict) -> list[list]:
    """Flatten the section tree into [level, title, page] entries."""
    toc = []

    def visit(section):
        title = (section.get("title") or "").strip()
        level = section.get("level", 0)
        page = section.get("page")
        if title and level > 0:
            toc.append([level, title, page])
        for sub in section.get("subsections", []):
            visit(sub)

    for section in root.get("subsections", []):
        visit(section)
    return toc


# ----------------------------------------------------------------------
# Tree builder
# ----------------------------------------------------------------------


class _TreeBuilder:
    """
    Construit l'arbre de sections d'une spec 3GPP.

    Particularités 3GPP :
      * en-têtes de page répétés (Release 18 / 3GPP TS …) filtrés,
      * front matter (couverture, TOC, Foreword) ignoré : on démarre
        au premier titre "1  Scope",
      * niveaux décimaux 5.17.2.5.1 et annexes A.1 / D.7.1 / K.2.2.1.
      * le ``text_level`` de MinerU est ignoré (il est faux) ; le
        niveau réel est calculé depuis le numéro du titre.
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.root = new_section(None, 0, None)
        self.stack = [self.root]
        self.max_page = 0
        self._started = False
        self.spec_meta: dict | None = None

    # ------------------------------------------------------------------

    def add(self, item: dict) -> None:
        page = item.get("page_idx")
        if isinstance(page, int):
            self.max_page = max(self.max_page, page + 1)

        text = (item.get("text") or "").strip()

        # 1. Capture des métadonnées (spec / release / version) sur la
        #    première ligne de version rencontrée (avant filtrage).
        if text and self.spec_meta is None:
            meta = parse_version_line(text)
            if meta:
                self.spec_meta = meta

        # 2. Filtre des en-têtes / pieds de page répétés.
        if text and is_page_header_or_footer(text):
            return

        # 3. Détection du titre par le NUMÉRO, pas par text_level
        #    (MinerU met systématiquement text_level=1).
        is_heading = bool(
            item.get("type") == "text"
            and text
            and is_numbered_heading(text)
        )

        # 4. Attendre "1  Scope" avant d'ouvrir l'arbre.
        if not self._started:
            if is_heading and _FIRST_SECTION.match(text):
                self._started = True
            elif _FIRST_SECTION.match(text) and not is_toc_entry(text):
                is_heading = True
                self._started = True
            else:
                return

        # 5. Après démarrage : ignorer les entrées de sommaire résiduelles.
        if is_heading and is_toc_entry(text):
            return

        if is_heading:
            self._add_heading(text, page_number(item))
            return

        block = to_block(item, self.base_dir)
        if block is not None:
            self._add_block(block)

    # ------------------------------------------------------------------

    def to_document(self, source: str) -> dict:
        metadata = {
            "source_file": source,
            "pages": self.max_page,
            "title_guess": None,
        }
        if self.spec_meta:
            metadata.update(self.spec_meta)

        return {
            "metadata": metadata,
            "toc": build_toc(self.root),
            "content": self.root,
        }

    # ------------------------------------------------------------------

    def _open_section(self, title: str, level: int, page) -> dict:
        while len(self.stack) > 1 and self.stack[-1]["level"] >= level:
            self.stack.pop()
        section = new_section(title, level, page)
        self.stack[-1]["subsections"].append(section)
        self.stack.append(section)
        return section

    def _add_heading(self, text: str, page) -> None:
        # Filtre de sécurité : si un en-tête de page a été taggé heading.
        if is_page_header_or_footer(text):
            return
        level = detect_logical_level(text)
        self._open_section(text, level, page)

    def _add_block(self, block: dict) -> None:
        if block["type"] == "text" and is_page_header_or_footer(block["text"]):
            return
        self._append(block)

    def _append(self, block: dict) -> None:
        ctx = get_section_context(self.stack)
        if ctx["section"] is not None:
            block["section"] = ctx["section"]
        if ctx["subsection"] is not None:
            block["subsection"] = ctx["subsection"]
        block["section_path"] = ctx["section_path"]
        if ctx["section_number"] is not None:
            block["section_number"] = ctx["section_number"]
        if ctx["section_title"] is not None:
            block["section_title"] = ctx["section_title"]
        self.stack[-1]["blocks"].append(block)


def build_document(items: list, base_dir: Path, source: str) -> dict:
    builder = _TreeBuilder(base_dir)
    for item in items:
        builder.add(item)
    return builder.to_document(source)


# ----------------------------------------------------------------------
# Tree utilities
# ----------------------------------------------------------------------


def iter_tables(section: dict):
    """Yield every table block in the section and its subsections."""
    for block in section.get("blocks", []):
        if block.get("type") == "table":
            yield block
    for sub in section.get("subsections", []):
        yield from iter_tables(sub)


def count_blocks(section: dict, counts: dict | None = None) -> dict:
    """Count blocks by type across the whole section tree."""
    if counts is None:
        counts = {}
    for block in section.get("blocks", []):
        t = block.get("type", "unknown")
        counts[t] = counts.get(t, 0) + 1
    for sub in section.get("subsections", []):
        count_blocks(sub, counts)
    return counts