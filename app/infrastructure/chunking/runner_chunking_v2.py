# app/infrastructure/chunking/runner_chunking_v2.py
"""
CLI runner for the hierarchical, page-aware chunker (v2).

Supports per-document metadata so multiple specs (TS 23.501, TS 24.501, ...)
can be chunked into the same output directory without ID collisions.

Usage:
    python -m app.infrastructure.chunking.runner_chunking_v2 \
        <final_json> -o <output_json> \
        --title "..." --spec "3GPP TS 24.501" \
        --release 18 --version V18.14.0 \
        --document-id "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import uuid
from pathlib import Path

from app.infrastructure.chunking.chunker_v2 import (
    ChunkPayload,
    chunk_document,
    count_tokens,
)

logger = logging.getLogger("paperlens.infrastructure.chunking")

# Defaults are only fallbacks; always pass --title / --spec / --release /
# --version / --document-id explicitly when chunking a second document.
DEFAULT_DOCUMENT_TITLE = ""
DEFAULT_SPECIFICATION = ""
DEFAULT_RELEASE = ""
DEFAULT_VERSION = ""


def _build_chunk_dict(
    document_id: str,
    document_title: str,
    specification: str,
    release: str,
    version: str,
    index: int,
    payload: ChunkPayload,
) -> dict:
    embedded_text = (
        f"Section: {payload.path_section}\n\n{payload.text}"
        if payload.path_section else payload.text
    )
    return {
        "chunk_id": f"{document_id}_{index:04d}",
        "document_id": document_id,
        "document_title": document_title,
        "specification": specification,
        "release": release,
        "version": version,
        "text": embedded_text,
        "token_count": count_tokens(embedded_text),
        "metadata": {
            "chunk_index": index,
            "type": payload.type,
            "page_idx": payload.page_idx,
            "path_section": payload.path_section,
            "image_path": payload.image_path,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hierarchical page-aware chunker (v2).",
    )
    parser.add_argument("final_json", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path,
        default=Path("data/output/chunks.json"),
    )
    parser.add_argument("--document-id", default=None,
                        help="UUID for this document. Defaults to a new UUID4.")
    parser.add_argument("--title", default=DEFAULT_DOCUMENT_TITLE,
                        help="Full document title (goes into every chunk).")
    parser.add_argument("--spec", default=DEFAULT_SPECIFICATION,
                        help="Specification identifier (e.g. '3GPP TS 24.501').")
    parser.add_argument("--release", default=DEFAULT_RELEASE,
                        help="Release (e.g. '18').")
    parser.add_argument("--version", default=DEFAULT_VERSION,
                        help="Version (e.g. 'V18.14.0').")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    args = parse_args(argv)
    if not args.final_json.is_file():
        logger.error("Input not found: %s", args.final_json)
        return 1

    document_id = args.document_id or str(uuid.uuid4())
    t0 = time.perf_counter()

    raw = json.loads(args.final_json.read_text(encoding="utf-8"))
    logger.info("Loaded %d item(s) from %s", len(raw), args.final_json)

    payloads = chunk_document(
        raw, max_tokens=args.max_tokens, overlap=args.overlap,
    )
    logger.info("Produced %d chunk payload(s)", len(payloads))

    chunks = [
        _build_chunk_dict(
            document_id=document_id,
            document_title=args.title,
            specification=args.spec,
            release=args.release,
            version=args.version,
            index=i,
            payload=p,
        )
        for i, p in enumerate(payloads)
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - t0

    types: dict[str, int] = {}
    for c in chunks:
        t = c["metadata"]["type"]
        types[t] = types.get(t, 0) + 1
    total_tokens = sum(c["token_count"] for c in chunks)

    print()
    print("=" * 70)
    print("CHUNKING V2 SUMMARY")
    print("=" * 70)
    print(f"Document ID     : {document_id}")
    print(f"Specification   : {args.spec}")
    print(f"Release/Version : {args.release} / {args.version}")
    print(f"Input items     : {len(raw)}")
    print(f"Chunks produced : {len(chunks)}")
    print(f"Total tokens    : {total_tokens}")
    print(f"Avg tokens/chunk: {total_tokens / max(len(chunks), 1):.1f}")
    print(f"Types           : {types}")
    print(f"Elapsed         : {elapsed:.1f}s")
    print(f"Output          : {args.output}")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())