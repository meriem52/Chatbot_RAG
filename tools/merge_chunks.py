# tools/merge_chunks.py
"""
Merge chunk files from multiple PDFs into a single all_chunks.json.

Checks:
  - all chunk_id values are unique (no collision between documents)
  - reports per-document chunk count
"""
from __future__ import annotations

import json
from pathlib import Path


FILES = [
    Path("data/output/TS_23.501_V18.12.0_chunks_v2.json"),
    Path("data/output/TS_24.501_V18.14.0_chunks_v2.json"),
]

OUTPUT = Path("data/output/all_chunks.json")


def main() -> None:
    all_chunks = []
    per_doc: dict[str, int] = {}

    for f in FILES:
        if not f.is_file():
            print(f"WARNING: {f} not found, skipping.")
            continue
        chunks = json.loads(f.read_text(encoding="utf-8"))
        doc_id = chunks[0]["document_id"] if chunks else "?"
        per_doc[doc_id] = len(chunks)
        print(f"{f.name}: {len(chunks)} chunks (doc_id={doc_id})")
        all_chunks.extend(chunks)

    ids = [c["chunk_id"] for c in all_chunks]
    if len(ids) != len(set(ids)):
        raise SystemExit(
            "ERROR: duplicate chunk_id detected. "
            "Each document must use a different document_id."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print(f"Total: {len(all_chunks)} chunks from {len(per_doc)} document(s)")
    for did, n in per_doc.items():
        print(f"  - {did}: {n}")
    print(f"Output: {OUTPUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()