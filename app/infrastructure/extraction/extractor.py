# app/infrastructure/extraction/extractor.py
"""
MinerU extraction pipeline, exposed as a domain port.

On-disk artefacts next to the raw MinerU output:

    <stem>_content_list.json               (MinerU raw, 0-based page_idx)
    <stem>_content_list.filtered.json      (drop "discarded")
    <stem>_content_list.hierarchized.json  (type + text_level fixed, no bbox)
    <stem>_content_list.merged.json        (split titles merged)
    <stem>_content_list.annotated.json     (empty texts dropped, path_section added)
    <stem>_content_list.no_titles.json     (heading items removed)
    <stem>_content_list.final.json         (page_idx shifted to 1-based)

The final tree is written to:

    data/debug/<stem>.json
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

from app.config.settings import Settings
from app.domain.entities.document import Document
from app.domain.exceptions import ExtractionError, MinerUError
from app.domain.repositories.document_extractor import DocumentExtractorPort
from app.domain.value_objects.ids import DocumentId, new_document_id

from .document_builder import build_document, count_blocks
from .document_mapper import DocumentMapper
from .hierarchy import (
    detect_logical_level,
    has_section_number,
    is_toc_entry,
    strip_section_number,
)
from .runner import find_content_list, run_mineru
from .statistics import print_statistics, print_toc
from .table_enricher import enrich_tables

logger = logging.getLogger("paperlens.infrastructure.extraction")

# ----------------------------------------------------------------------
# Heading detection
# ----------------------------------------------------------------------

_MAX_HEADING_LENGTH = 120
_SENTENCE_END = re.compile(r"[.;:!?]\s")

_NUMBER_ONLY = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*|Annex\s+[A-Z]|[A-Z](?:\.\d+)+)\s*\.?\s*$"
)

_HEADING_TYPES = frozenset({"section_title", "sub_section_title"})


def is_numbered_heading(text: str) -> bool:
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


def is_number_only(text: str) -> bool:
    return bool(_NUMBER_ONLY.match(text or ""))


def is_probable_title_fragment(text: str) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    if len(text) > _MAX_HEADING_LENGTH:
        return False
    if is_number_only(text):
        return False
    if _SENTENCE_END.search(text):
        return False
    return True


def _text_is_empty(item: dict) -> bool:
    if not isinstance(item, dict):
        return True
    if "text" in item:
        return not (item.get("text") or "").strip()
    return False


# ----------------------------------------------------------------------
# Stage 1 : *.filtered.json
# ----------------------------------------------------------------------


def write_filtered_content_list(content_list: Path) -> Path:
    try:
        items = json.loads(content_list.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(
            f"Could not read MinerU content list "
            f"{content_list}: {exc}"
        ) from exc

    if not isinstance(items, list):
        return content_list

    kept = [
        it for it in items
        if not (isinstance(it, dict) and it.get("type") == "discarded")
    ]
    print(f"Filtered {len(items) - len(kept)} 'discarded' block(s).")

    filtered_path = content_list.with_suffix(".filtered.json")
    filtered_path.write_text(
        json.dumps(kept, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Filtered content list written: %s", filtered_path)
    return filtered_path


# ----------------------------------------------------------------------
# Stage 2 : *.hierarchized.json
# ----------------------------------------------------------------------


def write_hierarchized_content_list(filtered_path: Path) -> Path:
    try:
        items = json.loads(filtered_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(
            f"Could not read filtered content list "
            f"{filtered_path}: {exc}"
        ) from exc

    if not isinstance(items, list):
        return filtered_path

    heading_count = 0
    subheading_count = 0
    stripped_count = 0
    bbox_removed = 0

    for item in items:
        if not isinstance(item, dict):
            continue

        if "bbox" in item:
            item.pop("bbox")
            bbox_removed += 1

        if item.get("type") != "text":
            continue

        text = (item.get("text") or "").strip()

        if text and is_number_only(text):
            if "text_level" in item:
                item.pop("text_level", None)
                stripped_count += 1
            continue

        if text and is_numbered_heading(text):
            level = detect_logical_level(text)
            item["text_level"] = level
            if level == 1:
                item["type"] = "section_title"
                heading_count += 1
            else:
                item["type"] = "sub_section_title"
                subheading_count += 1
        else:
            if "text_level" in item:
                item.pop("text_level", None)
                stripped_count += 1

    print(
        f"Hierarchized: {heading_count} section_title(s), "
        f"{subheading_count} sub_section_title(s); "
        f"removed text_level from {stripped_count} non-heading block(s); "
        f"dropped {bbox_removed} bbox field(s)."
    )

    hierarchized_path = filtered_path.parent / filtered_path.name.replace(
        ".filtered.json", ".hierarchized.json"
    )
    hierarchized_path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Hierarchized content list written: %s", hierarchized_path)
    return hierarchized_path


# ----------------------------------------------------------------------
# Stage 3 : *.merged.json
# ----------------------------------------------------------------------


def write_merged_content_list(hierarchized_path: Path) -> Path:
    try:
        items = json.loads(hierarchized_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(
            f"Could not read hierarchized content list "
            f"{hierarchized_path}: {exc}"
        ) from exc

    if not isinstance(items, list):
        return hierarchized_path

    merged: list[dict] = []
    i = 0
    merges = 0

    while i < len(items):
        current = items[i]

        if (
            isinstance(current, dict)
            and current.get("type") == "text"
            and is_number_only(current.get("text", ""))
            and i + 1 < len(items)
        ):
            nxt = items[i + 1]
            if (
                isinstance(nxt, dict)
                and nxt.get("type") == "text"
                and nxt.get("page_idx") == current.get("page_idx")
                and is_probable_title_fragment(nxt.get("text", ""))
            ):
                number = (current.get("text") or "").strip().rstrip(".")
                title = (nxt.get("text") or "").strip()
                combined = f"{number} {title}"
                level = detect_logical_level(combined)
                merged.append(
                    {
                        "type": (
                            "section_title" if level == 1
                            else "sub_section_title"
                        ),
                        "text": combined,
                        "text_level": level,
                        "page_idx": current.get("page_idx"),
                    }
                )
                merges += 1
                i += 2
                continue

        merged.append(current)
        i += 1

    print(f"Merged: {merges} split title(s) reassembled.")

    merged_path = hierarchized_path.parent / hierarchized_path.name.replace(
        ".hierarchized.json", ".merged.json"
    )
    merged_path.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Merged content list written: %s", merged_path)
    return merged_path


# ----------------------------------------------------------------------
# Stage 4 : *.annotated.json
# ----------------------------------------------------------------------


def write_annotated_content_list(merged_path: Path) -> Path:
    try:
        items = json.loads(merged_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(
            f"Could not read merged content list "
            f"{merged_path}: {exc}"
        ) from exc

    if not isinstance(items, list):
        return merged_path

    stack: list[tuple[int, str]] = []
    annotated: list[dict] = []
    dropped_empty = 0
    annotated_count = 0

    for item in items:
        if not isinstance(item, dict):
            continue

        if _text_is_empty(item):
            dropped_empty += 1
            continue

        kind = item.get("type")

        if kind in _HEADING_TYPES:
            level = item.get("text_level")
            if not isinstance(level, int) or level < 1:
                level = detect_logical_level(item.get("text", ""))

            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, (item.get("text") or "").strip()))
            annotated.append(item)
            continue

        if stack:
            item["path_section"] = " > ".join(title for _, title in stack)
            annotated_count += 1
        else:
            item["path_section"] = ""

        annotated.append(item)

    print(
        f"Annotated: {annotated_count} block(s) got a path_section; "
        f"dropped {dropped_empty} empty item(s)."
    )

    annotated_path = merged_path.parent / merged_path.name.replace(
        ".merged.json", ".annotated.json"
    )
    annotated_path.write_text(
        json.dumps(annotated, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Annotated content list written: %s", annotated_path)
    return annotated_path


# ----------------------------------------------------------------------
# Stage 5 : *.no_titles.json
# ----------------------------------------------------------------------


def write_no_titles_content_list(annotated_path: Path) -> Path:
    try:
        items = json.loads(annotated_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(
            f"Could not read annotated content list "
            f"{annotated_path}: {exc}"
        ) from exc

    if not isinstance(items, list):
        return annotated_path

    kept: list[dict] = []
    removed = 0

    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") in _HEADING_TYPES:
            removed += 1
            continue
        kept.append(item)

    print(
        f"No-titles: removed {removed} heading item(s); "
        f"{len(kept)} content block(s) kept."
    )

    no_titles_path = annotated_path.parent / annotated_path.name.replace(
        ".annotated.json", ".no_titles.json"
    )
    no_titles_path.write_text(
        json.dumps(kept, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("No-titles content list written: %s", no_titles_path)
    return no_titles_path


# ----------------------------------------------------------------------
# Stage 6 : *.final.json
#           (shift page_idx from 0-based to 1-based)
# ----------------------------------------------------------------------


def write_final_content_list(no_titles_path: Path) -> Path:
    """
    Take the no_titles file and shift every ``page_idx`` by +1.

    MinerU records a 0-based page index; the rest of the pipeline and
    the UI display human-friendly 1-based page numbers, so we align
    them here.
    """
    try:
        items = json.loads(no_titles_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExtractionError(
            f"Could not read no-titles content list "
            f"{no_titles_path}: {exc}"
        ) from exc

    if not isinstance(items, list):
        return no_titles_path

    shifted = 0
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("page_idx"), int):
            item["page_idx"] = item["page_idx"] + 1
            shifted += 1

    print(f"Final: shifted {shifted} page_idx value(s) by +1.")

    final_path = no_titles_path.parent / no_titles_path.name.replace(
        ".no_titles.json", ".final.json"
    )
    final_path.write_text(
        json.dumps(items, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Final content list written: %s", final_path)
    return final_path


# ----------------------------------------------------------------------
# Extractor
# ----------------------------------------------------------------------


class MinerUExtractor(DocumentExtractorPort):
    SUPPORTED_SUFFIXES = frozenset({".pdf"})

    def __init__(
        self,
        settings: Settings,
        backend: str = "pipeline",
        skip_mineru_tables: bool = False,
    ) -> None:
        self.settings = settings
        self.backend = backend
        self.skip_mineru_tables = skip_mineru_tables
        self._mapper = DocumentMapper()

    def supports(self, file_path: str) -> bool:
        return Path(file_path).suffix.lower() in self.SUPPORTED_SUFFIXES

    def extract(self, file_path: str) -> Document:
        path = Path(file_path).resolve()
        if not path.is_file():
            raise ExtractionError(f"File not found: {path}")

        json_file = self.settings.debug_dir / f"{path.stem}.json"
        existing_document_id = self._load_existing_document_id(json_file)

        try:
            data = self._run_pipeline(
                pdf_path=path,
                no_run=json_file.is_file(),
                force_gemini=False,
            )
        except MinerUError as exc:
            raise ExtractionError(
                f"MinerU extraction failed for {path}: {exc}"
            ) from exc
        except ExtractionError:
            raise
        except (OSError, ValueError) as exc:
            raise ExtractionError(
                f"Extraction failed for {path}: {exc}"
            ) from exc

        document_id = existing_document_id or new_document_id()
        logger.info("Using document_id: %s", document_id)
        data.setdefault("metadata", {})["document_id"] = str(document_id)

        self.settings.debug_dir.mkdir(parents=True, exist_ok=True)
        json_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Extraction JSON written: %s", json_file)

        return self._mapper.to_document(
            data, document_id=document_id, file_path=path
        )

    @staticmethod
    def _load_existing_document_id(json_file: Path) -> DocumentId | None:
        if not json_file.is_file():
            return None
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        stored = (data.get("metadata") or {}).get("document_id")
        if not stored:
            return None
        try:
            return DocumentId(stored)
        except (TypeError, ValueError):
            return None

    def _run_pipeline(
        self,
        pdf_path: Path,
        no_run: bool = False,
        force_gemini: bool = False,
    ) -> dict:
        total_start = time.perf_counter()
        pdf_path = pdf_path.resolve()
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        raw_dir = self.settings.mineru_raw_dir / pdf_path.stem
        cache_dir = (
            self.settings.debug_dir / "gemini_tables" / pdf_path.stem
        )

        stats = {
            "mineru_time": 0.0,
            "cpu_average": 0.0,
            "cpu_max": 0.0,
            "ram_average": 0,
            "ram_max": 0,
        }

        logger.info("PDF extraction: %s", pdf_path)

        if not no_run:
            run_mineru(
                pdf_path, raw_dir, self.backend, stats,
                self.skip_mineru_tables,
            )
        else:
            logger.info("--no-run mode: using existing MinerU output")

        content_list = find_content_list(raw_dir)
        logger.info("Reading content list: %s", content_list)

        filtered_path = write_filtered_content_list(content_list)
        hierarchized_path = write_hierarchized_content_list(filtered_path)
        merged_path = write_merged_content_list(hierarchized_path)
        annotated_path = write_annotated_content_list(merged_path)
        no_titles_path = write_no_titles_content_list(annotated_path)
        final_path = write_final_content_list(no_titles_path)

        items = json.loads(final_path.read_text(encoding="utf-8"))

        document = build_document(
            items, content_list.parent, pdf_path.name,
        )
        print_toc(document["toc"])
        enrich_tables(document, cache_dir, force_gemini, stats)
        print_statistics(
            pdf_path, stats, count_blocks(document["content"]),
            time.perf_counter() - total_start,
        )
        return document


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("-b", "--backend", default="pipeline")
    parser.add_argument("--no-run", action="store_true")
    parser.add_argument("--force-gemini", action="store_true")
    parser.add_argument("--skip-mineru-tables", action="store_true")
    return parser


def main() -> None:
    from app.config.settings import settings as default_settings
    from app.infrastructure.logging.structured_logger import (
        configure_logging,
    )
    configure_logging(level=default_settings.log_level)
    default_settings.ensure_directories()

    parser = build_argument_parser()
    args = parser.parse_args()

    extractor = MinerUExtractor(
        settings=default_settings,
        backend=args.backend,
        skip_mineru_tables=args.skip_mineru_tables,
    )
    try:
        extractor._run_pipeline(
            pdf_path=args.pdf,
            no_run=args.no_run,
            force_gemini=args.force_gemini,
        )
    except (MinerUError, ExtractionError) as exc:
        logger.error("Extraction failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()