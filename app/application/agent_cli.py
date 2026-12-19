# app/application/agent_cli.py
"""
Ask questions to the PaperLens agent (OpenAI Agents SDK) from the terminal.

The agent chooses its own searches (which specification, which keywords,
how many) instead of the fixed plan -> retrieve -> answer pipeline.

One-shot:
    python -m app.application.agent_cli "Compare the AMF in 23.501 and 24.501"
    python -m app.application.agent_cli "What is the role of the AMF?" --show-searches

Interactive:
    python -m app.application.agent_cli
"""

from __future__ import annotations

import argparse
import logging
import sys

from agents.exceptions import AgentsException

from app.application.agent.paperlens_agent import (
    DEFAULT_MAX_TURNS,
    AgentAnswer,
    build_agent,
    run_agent,
)
from app.application.ask_cli import build_use_case
from app.config.settings import settings
from app.domain.exceptions import LLMError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask the PaperLens agent (OpenAI Agents SDK).",
    )
    parser.add_argument(
        "question", nargs="?", default=None,
        help="Question. If omitted, the interactive mode starts.",
    )
    parser.add_argument(
        "--max-turns", type=int, default=DEFAULT_MAX_TURNS,
        help=f"Maximum LLM turns per question (default: {DEFAULT_MAX_TURNS}).",
    )
    parser.add_argument(
        "--show-searches", action="store_true",
        help="Print the searches the agent decided to run.",
    )
    return parser.parse_args(argv)


def print_answer(answer: AgentAnswer, show_searches: bool) -> None:
    print()
    if show_searches:
        print("=" * 70)
        print(f"Recherches de l'agent : {len(answer.searches)}")
        for i, s in enumerate(answer.searches, 1):
            scope = s["specification"] or "toutes"
            print(f"  [{i}] {s['query']!r} | {scope} | "
                  f"{len(s['chunk_ids'])} chunks")
        print("=" * 70)
    print(answer.final_answer)
    print()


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
        agent = build_agent(settings)
    except (FileNotFoundError, LLMError) as exc:
        print(f"Erreur : {exc}")
        return 1

    def ask(question: str) -> None:
        try:
            answer = run_agent(agent, use_case, router, question, args.max_turns)
        except (ValueError, LLMError, AgentsException) as exc:
            print(f"Erreur : {exc}")
            return
        print_answer(answer, args.show_searches)

    try:
        if args.question:
            ask(args.question)
        else:
            print("PaperLens Agent. Spécifications : "
                  + ", ".join(router.available()))
            print("Question vide pour quitter.")
            while True:
                try:
                    question = input("\nQuestion : ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not question:
                    break
                ask(question)
    finally:
        qdrant.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
