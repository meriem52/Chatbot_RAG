# app/application/ask_cli.py
"""
Ask questions from the terminal.

One-shot:
    python -m app.application.ask_cli "What is the role of the AMF?" --spec 23.501
    python -m app.application.ask_cli "Compare the AMF in 23.501 and 24.501"
    python -m app.application.ask_cli "What is the role of the AMF?" --answer-only

Interactive (specification optional, Enter = all specifications):
    python -m app.application.ask_cli
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from app.application.answer_question import Answer, AnswerQuestionUseCase
from app.application.services.retrieved_chunk import load_catalog
from app.application.services.specification_routing import (
    SpecificationRouter,
)
from app.config.settings import settings
from app.domain.exceptions import LLMError
from app.infrastructure.bm25.rank_bm25_index import RankBM25Index
from app.infrastructure.embeddings.sentence_transformer_embedder import (
    SentenceTransformerEmbedder,
)
from app.infrastructure.llm.factory import build_llm
from app.infrastructure.vector_store.qdrant_local_store import QdrantLocalStore

ALL_CHUNKS_PATH = Path("data/output/all_chunks.json")
TRACE_PATH = settings.data_dir / "logs" / "queries.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask a question about the indexed 3GPP specifications.",
    )
    parser.add_argument(
        "question", nargs="?", default=None,
        help="Question. If omitted, the interactive mode starts.",
    )
    parser.add_argument(
        "--spec", default=None,
        help="Specification number, e.g. 23.501. Omit to search all.",
    )
    parser.add_argument(
        "--answer-only", action="store_true",
        help="Print only the final answer (no routing, no chunks).",
    )
    parser.add_argument(
        "--show-context", action="store_true",
        help="Print the full text of every chunk given to the LLM.",
    )
    parser.add_argument(
        "--trace", type=Path, default=TRACE_PATH,
        help=f"JSON-lines trace file (default: {TRACE_PATH}).",
    )
    return parser.parse_args(argv)


def build_use_case(
) -> tuple[AnswerQuestionUseCase, SpecificationRouter, QdrantLocalStore]:
    catalog = load_catalog(ALL_CHUNKS_PATH)
    router = SpecificationRouter(catalog)

    embedder = SentenceTransformerEmbedder()
    qdrant = QdrantLocalStore(settings.vector_store_path, embedder.dimension)

    bm25 = RankBM25Index(settings.bm25_store_path)
    bm25.load()

    use_case = AnswerQuestionUseCase(
        settings=settings,
        embedder=embedder,
        vector_store=qdrant,
        bm25_index=bm25,
        llm=build_llm(settings),
        catalog=catalog,
        router=router,
    )
    return use_case, router, qdrant


def print_answer(
    answer: Answer,
    show_context: bool,
    answer_only: bool = False,
) -> None:
    if answer_only:
        print()
        print(answer.final_answer)
        print()
        return

    print()
    print("=" * 70)
    print(f"Question       : {answer.question}")
    print(f"Sous-questions : {len(answer.sub_answers)}")

    for i, sa in enumerate(answer.sub_answers, 1):
        r = sa.routing
        scope = r.specification or "toutes les spécifications"

        print("-" * 70)
        print(f"[{i}] {sa.sub.question}")
        print(f"    requête    : {sa.search_text}")
        print(
            f"    routage    : {scope} | {r.eligible_candidates} chunks "
            f"éligibles sur {r.candidates_scanned} candidats"
        )

        for item in sa.chunks:
            c = item.chunk
            pages = ", ".join(str(p) for p in c.pages) or "n/a"
            print(
                f"      [S{item.rank}] score={item.score:.4f} | "
                f"{c.specification} | p. {pages} | {c.section}"
            )
            if show_context:
                print(c.text)
                print("      " + "-" * 30)

        print("    Réponse :")
        print("    " + sa.final_answer.replace("\n", "\n    "))

        if not sa.not_found and not sa.citation_ok:
            print("    ATTENTION : aucune citation valide dans cette réponse.")

    if len(answer.sub_answers) > 1:
        print("=" * 70)
        print("RÉPONSE FINALE")
        print(answer.final_answer)

    print("=" * 70)


def write_trace(path: Path, answer: Answer) -> None:
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": answer.question,
        "sub_questions": [
            {
                "question": sa.sub.question,
                "query": sa.sub.query,
                "search_text": sa.search_text,
                "specification": sa.sub.specification,
                "routing": {
                    "candidates_scanned": sa.routing.candidates_scanned,
                    "eligible_candidates": sa.routing.eligible_candidates,
                    "selected": sa.routing.selected,
                },
                "chunks": [
                    {
                        "rank": item.rank,
                        "score": round(item.score, 6),
                        "chunk_id": item.chunk.chunk_id,
                        "specification": item.chunk.specification,
                        "pages": list(item.chunk.pages),
                        "section": item.chunk.section,
                        "tokens": item.chunk.token_count,
                    }
                    for item in sa.chunks
                ],
                "raw_answer": sa.raw_answer,
                "final_answer": sa.final_answer,
                "cited_ranks": sa.cited_ranks,
                "citation_ok": sa.citation_ok,
                "not_found": sa.not_found,
                "llm_stats": sa.llm_stats,
            }
            for sa in answer.sub_answers
        ],
        "final_answer": answer.final_answer,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def ask(
    use_case: AnswerQuestionUseCase,
    question: str,
    specification: str | None,
    args: argparse.Namespace,
) -> None:
    try:
        answer = use_case.run(question, specification)
    except ValueError as exc:
        print(f"Erreur : {exc}")
        return
    except LLMError as exc:
        print(f"Erreur LLM : {exc}")
        return

    print_answer(
        answer,
        show_context=args.show_context,
        answer_only=args.answer_only,
    )
    write_trace(args.trace, answer)


def interactive(
    use_case: AnswerQuestionUseCase,
    router: SpecificationRouter,
    args: argparse.Namespace,
) -> None:
    print("PaperLens. Spécifications disponibles : "
          + ", ".join(router.available()))
    print("Question vide pour quitter.")

    while True:
        try:
            spec = input(
                "\nSpécification (ex: 23.501, Entrée = toutes) : "
            ).strip() or None
            question = input("Question : ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            break

        ask(use_case, question, spec, args)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    try:
        use_case, router, qdrant = build_use_case()
    except FileNotFoundError as exc:
        print(f"Erreur : {exc}")
        return 1

    try:
        if args.question:
            ask(use_case, args.question, args.spec, args)
        else:
            interactive(use_case, router, args)
    finally:
        qdrant.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())