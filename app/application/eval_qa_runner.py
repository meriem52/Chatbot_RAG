# app/application/eval_qa_runner.py
"""
Run the question-answering pipeline on an evaluation question set and save
everything needed to compute metrics: the question, the routing, the chunks
sent to the LLM (full text), the raw and final answers, and LLM statistics.

Usage:
    python -m app.application.eval_qa_runner \
        data/eval/qa_questions.json \
        -o data/eval/qa_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from app.application.answer_question import Answer, AnswerQuestionUseCase
from app.application.ask_cli import ALL_CHUNKS_PATH, build_use_case
from app.config.settings import settings
from app.domain.exceptions import LLMError
from app.infrastructure.llm.factory import describe_llm

logger = logging.getLogger("paperlens.application.qa_eval")


def serialize_answer(
    item: dict[str, Any],
    answer: Answer,
    elapsed_s: float,
) -> dict[str, Any]:
    return {
        "id": item["id"],
        "category": item["category"],
        "expected_spec": item.get("spec"),
        "question": answer.question,
        "elapsed_s": round(elapsed_s, 2),
        "sub_answers": [
            {
                "sub_question": sa.sub.question,
                "search_text": sa.search_text,
                "specification": sa.sub.specification,
                "routing": asdict(sa.routing),
                "chunks": [
                    {
                        "rank": c.rank,
                        "score": round(c.score, 6),
                        "chunk_id": c.chunk.chunk_id,
                        "specification": c.chunk.specification,
                        "pages": list(c.chunk.pages),
                        "section": c.chunk.section,
                        "text": c.chunk.text,
                    }
                    for c in sa.chunks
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


def run(questions_path: Path, output: Path) -> int:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    logger.info("Loaded %d question(s)", len(questions))

    use_case, _router, qdrant = build_use_case()

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    t_total = time.perf_counter()

    try:
        for i, item in enumerate(questions, 1):
            logger.info("[%d/%d] %s : %s", i, len(questions), item["id"], item["question"])
            t0 = time.perf_counter()
            try:
                answer = use_case.run(item["question"], item.get("spec"))
            except (ValueError, LLMError) as exc:
                logger.error("%s failed: %s", item["id"], exc)
                errors.append({"id": item["id"], "error": str(exc)})
                continue

            results.append(
                serialize_answer(item, answer, time.perf_counter() - t0)
            )
    finally:
        qdrant.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "questions_file": str(questions_path),
        "catalog_file": str(ALL_CHUNKS_PATH),
        "config": {
            "chunks_per_spec": "see answer_question.CHUNKS_PER_SPEC",
            "llm": describe_llm(settings),
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "llm_think": settings.llm_think,
            "temperature": settings.temperature,
            "num_ctx": settings.num_ctx,
            "max_context_tokens": settings.max_context_tokens,
        },
        "total_elapsed_s": round(time.perf_counter() - t_total, 1),
        "results": results,
        "errors": errors,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("=" * 70)
    print(f"Questions  : {len(questions)}")
    print(f"Réussies   : {len(results)}")
    print(f"Erreurs    : {len(errors)}")
    print(f"Fichier    : {output}")
    print("=" * 70)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the QA pipeline on an evaluation set.")
    parser.add_argument("questions_json", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/eval/qa_results.json"))
    return parser.parse_args(argv)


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
    return run(args.questions_json, args.output)


if __name__ == "__main__":
    sys.exit(main())