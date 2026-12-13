# app/application/index_chunks_runner.py
"""
Index a merged chunks.json file into both Qdrant (vector) and BM25 (keyword).

Usage:
    python -m app.application.index_chunks_runner \
        data/output/all_chunks.json

Produces (in settings.storage_dir):
    storage/vector/          (Qdrant collection "paperlens_chunks")
    storage/bm25/bm25.pkl    (BM25 pickled index)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from app.config.settings import settings
from app.infrastructure.bm25.rank_bm25_index import RankBM25Index
from app.infrastructure.embeddings.sentence_transformer_embedder import (
    SentenceTransformerEmbedder,
)
from app.infrastructure.vector_store.qdrant_local_store import (
    QdrantLocalStore,
)

logger = logging.getLogger("paperlens.application.indexing")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Index a merged chunks.json into Qdrant + BM25.",
    )
    parser.add_argument(
        "chunks_json",
        type=Path,
        help="Path to the merged chunks file (all_chunks.json).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size (default: 32).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)

    if not args.chunks_json.is_file():
        logger.error("File not found: %s", args.chunks_json)
        return 1

    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # 1. Load chunks
    # ------------------------------------------------------------------
    logger.info("Loading chunks from %s", args.chunks_json)
    chunks = json.loads(args.chunks_json.read_text(encoding="utf-8"))
    total = len(chunks)
    if total == 0:
        logger.warning("Empty chunk file, nothing to index.")
        return 0

    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    payloads = [c["metadata"] for c in chunks]

    # Sanity check: no duplicate chunk_id (would collide in Qdrant/BM25)
    if len(set(ids)) != len(ids):
        logger.error("Duplicate chunk_id detected in %s", args.chunks_json)
        return 1

    # Per-document stats
    per_doc: dict[str, int] = {}
    for c in chunks:
        did = c.get("document_id", "?")
        per_doc[did] = per_doc.get(did, 0) + 1
    logger.info("Loaded %d chunks from %d document(s):", total, len(per_doc))
    for did, n in per_doc.items():
        logger.info("  - %s: %d chunks", did, n)

    # ------------------------------------------------------------------
    # 2. Embedder
    # ------------------------------------------------------------------
    logger.info("Loading embedder...")
    embedder = SentenceTransformerEmbedder()
    logger.info("Embedder dimension: %d", embedder.dimension)

    # ------------------------------------------------------------------
    # 3. Qdrant
    # ------------------------------------------------------------------
    logger.info("Opening Qdrant store at %s", settings.vector_store_path)
    with QdrantLocalStore(
        settings.vector_store_path, embedder.dimension,
    ) as store:
        batch = args.batch_size
        for i in range(0, total, batch):
            batch_ids = ids[i:i + batch]
            batch_texts = texts[i:i + batch]
            batch_payloads = payloads[i:i + batch]

            vectors = embedder.embed_documents(batch_texts)
            store.upsert(batch_ids, vectors, batch_payloads)

            done = min(i + batch, total)
            logger.info("  Qdrant: %d/%d (%.1f%%)",
                        done, total, 100 * done / total)

    # ------------------------------------------------------------------
    # 4. BM25
    # ------------------------------------------------------------------
    logger.info("Opening BM25 index at %s", settings.bm25_store_path)
    bm25 = RankBM25Index(settings.bm25_store_path)
    bm25.load()  # no-op if the file does not exist yet
    logger.info("Adding %d chunks to BM25...", total)
    bm25.add(ids=ids, texts=texts, payloads=payloads)
    bm25.persist()
    logger.info("BM25 index size: %d documents", bm25.count())

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t0

    print()
    print("=" * 70)
    print("INDEXING SUMMARY")
    print("=" * 70)
    print(f"Input            : {args.chunks_json}")
    print(f"Total chunks     : {total}")
    print(f"Documents        : {len(per_doc)}")
    for did, n in per_doc.items():
        print(f"  - {did}: {n} chunks")
    print(f"Embedder dim     : {embedder.dimension}")
    print(f"Qdrant store     : {settings.vector_store_path}")
    print(f"BM25 store       : {settings.bm25_store_path}")
    print(f"Total time       : {elapsed:.1f}s")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())