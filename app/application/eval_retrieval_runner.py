# app/application/eval_retrieval_runner.py
"""
Retrieval-only evaluation (no ground truth).

For each question, dump the top-K retrieved chunks (with section, page,
text preview) into results JSON files, one per retrieval mode:

    <output_stem>_bm25.json         BM25 only
    <output_stem>_dense.json        Dense (semantic) only
    <output_stem>_rrf.json          Hybrid BM25 + Dense fused with RRF
    <output_stem>_rrf_rerank.json   RRF candidates reranked by Cross-Encoder

You then annotate each chunk as relevant or not, and re-run with --score
on each file to compute Hit@K, Precision@K and MRR.

Usage:
    # 1) Retrieve chunks for each question
    python -m app.application.eval_retrieval_runner \
        data/eval/questions.json \
        data/eval/config.json \
        -o data/eval/results.json

    # Only some modes
    python -m app.application.eval_retrieval_runner \
        data/eval/questions.json \
        data/eval/config.json \
        -o data/eval/results.json \
        --modes rrf rrf_rerank

    # 2) After you filled "relevant": true/false, score each file
    python -m app.application.eval_retrieval_runner \
        data/eval/questions.json \
        data/eval/config.json \
        -o data/eval/results_rrf_rerank.json \
        --score
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from app.application.services.hybrid_retriever import HybridRetriever
from app.application.services.retrieval_filter import filter_chunks
from app.config.settings import settings
from app.infrastructure.bm25.rank_bm25_index import RankBM25Index
from app.infrastructure.embeddings.sentence_transformer_embedder import (
    SentenceTransformerEmbedder,
)
from app.infrastructure.reranking.cross_encoder_reranker import (
    CrossEncoderReranker,
)
from app.infrastructure.vector_store.qdrant_local_store import QdrantLocalStore

logger = logging.getLogger("paperlens.application.eval")

ALL_CHUNKS_PATH = Path("data/output/all_chunks.json")

# Each mode defines which retrieval components are active.
RETRIEVAL_MODES: dict[str, dict[str, bool]] = {
    "bm25": {
        "use_bm25": True, "use_dense": False,
        "use_rrf": False, "use_reranker": False,
    },
    "dense": {
        "use_bm25": False, "use_dense": True,
        "use_rrf": False, "use_reranker": False,
    },
    "rrf": {
        "use_bm25": True, "use_dense": True,
        "use_rrf": True, "use_reranker": False,
    },
    "rrf_rerank": {
        "use_bm25": True, "use_dense": True,
        "use_rrf": True, "use_reranker": True,
    },
}


# ----------------------------------------------------------------------
# Metrics (based on manual annotations)
# ----------------------------------------------------------------------


def hit_at_k(relevances: list[bool], k: int) -> float:
    """1.0 if at least one of the top-k chunks is relevant, else 0.0."""
    if k <= 0 or not relevances:
        return 0.0
    return 1.0 if any(relevances[:k]) else 0.0


def precision_at_k(relevances: list[bool], k: int) -> float:
    if k <= 0 or not relevances:
        return 0.0
    top = relevances[:k]
    return sum(1 for r in top if r) / len(top)


def mrr(relevances: list[bool]) -> float:
    """Reciprocal rank of the first relevant chunk (0.0 if none)."""
    for i, r in enumerate(relevances, start=1):
        if r:
            return 1.0 / i
    return 0.0


# ----------------------------------------------------------------------
# Catalog helpers
# ----------------------------------------------------------------------


def load_catalog(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Chunk catalog not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_token_counts(catalog: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    missing = 0
    for c in catalog:
        cid = c.get("chunk_id")
        tokens = c.get("token_count")
        if cid is None:
            continue
        if not isinstance(tokens, int):
            missing += 1
            continue
        counts[cid] = tokens
    if missing:
        logger.warning(
            "%d chunk(s) have no valid token_count and will be ignored "
            "by the filter.",
            missing,
        )
    return counts


def first_value(*values: Any) -> Any:
    """Return the first value that is not None or an empty string."""
    for v in values:
        if v is not None and v != "":
            return v
    return None


def output_path_for(output: Path, mode: str) -> Path:
    """results.json -> results_bm25.json, ..., results_rrf_rerank.json"""
    return output.with_name(f"{output.stem}_{mode}{output.suffix}")


# ----------------------------------------------------------------------
# Reranker adapter
# ----------------------------------------------------------------------


class TextEnrichingReranker:
    """Wraps a reranker and fills the missing `text` in candidate payloads.

    Qdrant and BM25 payloads do not contain the chunk text, so the
    Cross-Encoder would score empty strings. The text is taken from the
    chunk catalog instead.
    """

    def __init__(
        self,
        inner: Any,
        catalog_by_id: dict[str, dict[str, Any]],
    ) -> None:
        self._inner = inner
        self._catalog = catalog_by_id

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, float, dict[str, Any]]],
        top_k: int,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        enriched: list[tuple[str, float, dict[str, Any]]] = []
        missing = 0

        for cid, score, payload in candidates:
            new_payload = dict(payload or {})
            if not new_payload.get("text"):
                doc = self._catalog.get(cid, {})
                text = doc.get("text") or ""
                new_payload["text"] = text
                if not text:
                    missing += 1
            enriched.append((cid, score, new_payload))

        if missing:
            logger.warning(
                "%d/%d candidate(s) have no text in the catalog.",
                missing, len(candidates),
            )

        return self._inner.rerank(
            query=query,
            candidates=enriched,
            top_k=top_k,
        )


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieval-only evaluation (annotate manually).",
    )
    parser.add_argument("questions_json", type=Path)
    parser.add_argument("config_json", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path,
        default=Path("data/eval/results.json"),
        help="Base output path. Mode suffixes are added automatically.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(RETRIEVAL_MODES),
        default=list(RETRIEVAL_MODES),
        help="Retrieval modes to run (default: all).",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Read relevance annotations from the output file given by -o "
             "and print Hit@K, Precision@K and MRR.",
    )
    return parser.parse_args(argv)


# ----------------------------------------------------------------------
# SCORING MODE (read existing results file, compute metrics)
# ----------------------------------------------------------------------


def score_results(results_path: Path) -> int:
    results = json.loads(results_path.read_text(encoding="utf-8"))

    per_question = []
    for r in results:
        retrieved = r.get("retrieved", [])
        relevances = [bool(c.get("relevant", False)) for c in retrieved]

        annotated = sum(1 for c in retrieved if c.get("relevant") is not None)
        if annotated == 0:
            logger.warning(
                "[%s] No annotation found, skipped from scoring.",
                r.get("id"),
            )
            continue
        if annotated < len(retrieved):
            logger.warning(
                "[%s] Only %d/%d chunks annotated.",
                r.get("id"), annotated, len(retrieved),
            )

        per_question.append({
            "id": r.get("id"),
            "query": r.get("query"),
            "hit@3": hit_at_k(relevances, 3),
            "hit@5": hit_at_k(relevances, 5),
            "hit@10": hit_at_k(relevances, 10),
            "precision@3": precision_at_k(relevances, 3),
            "precision@5": precision_at_k(relevances, 5),
            "precision@10": precision_at_k(relevances, 10),
            "mrr": mrr(relevances),
            "n_relevant": sum(relevances),
            "n_retrieved": len(retrieved),
        })

    if not per_question:
        print("No annotated questions found.")
        return 1

    print()
    print("=" * 70)
    print("RETRIEVAL SCORING (manual annotations)")
    print("=" * 70)
    print(f"Results file : {results_path}")
    print(f"Questions    : {len(per_question)}")
    print()
    print("Per-question:")
    for q in per_question:
        print(
            f"  [{q['id']}] "
            f"H@3={q['hit@3']:.0f} "
            f"H@5={q['hit@5']:.0f} "
            f"H@10={q['hit@10']:.0f} "
            f"P@3={q['precision@3']:.2f} "
            f"P@5={q['precision@5']:.2f} "
            f"P@10={q['precision@10']:.2f} "
            f"RR={q['mrr']:.2f} "
            f"({q['n_relevant']}/{q['n_retrieved']} relevant)"
        )
    print()

    def avg(key: str) -> float:
        return sum(q[key] for q in per_question) / len(per_question)

    print("Averages:")
    print(f"  Hit Rate@3   : {avg('hit@3'):.4f}")
    print(f"  Hit Rate@5   : {avg('hit@5'):.4f}")
    print(f"  Hit Rate@10  : {avg('hit@10'):.4f}")
    print(f"  Precision@3  : {avg('precision@3'):.4f}")
    print(f"  Precision@5  : {avg('precision@5'):.4f}")
    print(f"  Precision@10 : {avg('precision@10'):.4f}")
    print(f"  MRR          : {avg('mrr'):.4f}")
    print("=" * 70)
    return 0


# ----------------------------------------------------------------------
# RETRIEVAL MODE (produce one results file per mode)
# ----------------------------------------------------------------------


def retrieve_all(
    questions: list[Any],
    retriever: HybridRetriever,
    cfg: dict[str, Any],
    token_counts: dict[str, int],
    catalog_by_id: dict[str, dict[str, Any]],
    mode: str,
) -> list[dict[str, Any]]:
    # min_relevance_score is calibrated on RRF scores only. Other modes
    # (BM25, dense, Cross-Encoder) use None, meaning no threshold.
    min_score = cfg["min_relevance_score"] if mode == "rrf" else None

    results: list[dict[str, Any]] = []
    top_k = cfg["top_k"]

    for i, q in enumerate(questions, 1):
        qid = q["id"] if isinstance(q, dict) else f"q{i:02d}"
        query = q["query"] if isinstance(q, dict) else q

        logger.info(
            "[%s][%d/%d] %s : %s",
            mode, i, len(questions), qid, query[:80],
        )

        raw = retriever.retrieve(query, top_k=cfg["max_chunks"])
        filtered = filter_chunks(
            fused=raw,
            token_counts=token_counts,
            min_relevance_score=min_score,
            max_chunks=cfg["max_chunks"],
            max_context_tokens=cfg["max_context_tokens"],
        )

        retrieved = []
        for cid, score, payload in filtered[:top_k]:
            doc = catalog_by_id.get(cid, {})
            meta = doc.get("metadata") or {}
            payload = payload or {}

            text = first_value(doc.get("text"), payload.get("text")) or ""

            retrieved.append({
                "chunk_id": cid,
                "score": round(float(score), 6),
                "document_id": first_value(
                    doc.get("document_id"),
                    payload.get("document_id"),
                ),
                "specification": first_value(
                    doc.get("specification"),
                    meta.get("specification"),
                    payload.get("specification"),
                ),
                "page_idx": first_value(
                    meta.get("page_idx"),
                    payload.get("page_idx"),
                ),
                "path_section": first_value(
                    meta.get("path_section"),
                    payload.get("path_section"),
                ),
                "text_preview": text[:600],
                "relevant": None,  # <-- tu remplis true / false
            })

        results.append({
            "id": qid,
            "query": query,
            "expect_no_answer": bool(q.get("expect_no_answer", False))
            if isinstance(q, dict) else False,
            "retrieved": retrieved,
        })

    return results


def run_retrieval(
    questions_json: Path,
    config_json: Path,
    output: Path,
    modes: list[str],
) -> int:
    questions = json.loads(questions_json.read_text(encoding="utf-8"))
    cfg = json.loads(config_json.read_text(encoding="utf-8"))
    logger.info("Loaded %d question(s)", len(questions))
    logger.info("Modes: %s", ", ".join(modes))

    logger.info("Loading chunk catalog from %s...", ALL_CHUNKS_PATH)
    catalog = load_catalog(ALL_CHUNKS_PATH)
    catalog_by_id = {c["chunk_id"]: c for c in catalog if "chunk_id" in c}
    token_counts = build_token_counts(catalog)

    # Heavy resources are loaded once and shared across modes.
    logger.info("Loading embedder...")
    embedder = SentenceTransformerEmbedder()

    logger.info("Opening Qdrant...")
    qdrant = QdrantLocalStore(settings.vector_store_path, embedder.dimension)

    logger.info("Loading BM25...")
    bm25 = RankBM25Index(settings.bm25_store_path)
    bm25.load()

    # The Cross-Encoder is only loaded if a selected mode needs it.
    reranker = None
    if any(RETRIEVAL_MODES[m]["use_reranker"] for m in modes):
        logger.info(
            "Loading Cross-Encoder reranker '%s'...",
            settings.reranker_model,
        )
        base_reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
        )
        reranker = TextEnrichingReranker(base_reranker, catalog_by_id)

    candidate_k = cfg.get(
        "reranker_candidate_k", settings.reranker_candidate_k,
    )

    written: list[tuple[str, Path, int]] = []
    t_total = time.perf_counter()

    try:
        for mode in modes:
            flags = RETRIEVAL_MODES[mode]
            logger.info("=== Mode: %s %s ===", mode, flags)

            retriever = HybridRetriever(
                embedder=embedder,
                vector_store=qdrant,
                bm25_index=bm25,
                rrf_k=cfg["rrf_k"],
                reranker=reranker,
                reranker_candidate_k=candidate_k,
                **flags,
            )

            t0 = time.perf_counter()
            results = retrieve_all(
                questions=questions,
                retriever=retriever,
                cfg=cfg,
                token_counts=token_counts,
                catalog_by_id=catalog_by_id,
                mode=mode,
            )
            elapsed = time.perf_counter() - t0

            out_path = output_path_for(output, mode)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(results, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            written.append((mode, out_path, len(results)))
            logger.info(
                "Mode %s done in %.1fs -> %s", mode, elapsed, out_path,
            )
    finally:
        qdrant.close()

    print()
    print("=" * 70)
    print("RETRIEVAL DUMP")
    print("=" * 70)
    print(f"Questions   : {len(questions)}")
    print(f"Top-K       : {cfg['top_k']}")
    print(f"Elapsed     : {time.perf_counter() - t_total:.1f}s")
    print()
    print("Output files:")
    for mode, path, n in written:
        print(f"  [{mode:<11}] {path}  ({n} questions)")
    print()
    print("Next steps:")
    print("  1. Open each output file, set \"relevant\": true/false")
    print("     on every chunk (leave null to skip a question).")
    print("  2. Score each file with --score -o <file>.")
    print("=" * 70)
    return 0


# ----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)

    if args.score:
        return score_results(args.output)

    return run_retrieval(
        args.questions_json,
        args.config_json,
        args.output,
        args.modes,
    )


if __name__ == "__main__":
    sys.exit(main())