# app/application/react_cli.py
"""
Ask questions to the PaperLens ReAct agent from the terminal. Every step
(Thought -> Action -> Observation) is printed as it happens.

One-shot:
    python -m app.application.react_cli "Compare the AMF in 23.501 and 24.501"
    python -m app.application.react_cli "What is the role of the AMF?" --show-observations

Interactive:
    python -m app.application.react_cli
"""

from __future__ import annotations

import argparse
import logging
import sys

from app.application.ask_cli import build_use_case
from app.application.react.react_agent import (
    DEFAULT_MAX_STEPS,
    ReActAgent,
    ReActStep,
)
from app.config.settings import settings
from app.domain.exceptions import LLMError


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask the PaperLens ReAct agent.",
    )
    parser.add_argument("question", nargs="?", default=None,
                        help="Question. If omitted, the interactive mode starts.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS,
                        help=f"Maximum actions before the answer is forced "
                             f"(default: {DEFAULT_MAX_STEPS}).")
    parser.add_argument("--show-observations", action="store_true",
                        help="Print the full text of every observation.")
    return parser.parse_args(argv)


def make_printer(show_observations: bool):
    def print_step(step: ReActStep) -> None:
        print(f"\n[{step.index}] Thought : {step.thought}")
        if step.action == "finish":
            print(f"    Action  : finish")
            return
        print(f"    Action  : {step.action}[{step.action_input}]")
        if show_observations:
            print("    Observation :")
            print("    " + step.observation.replace("\n", "\n    "))
        elif step.ranks:
            print(f"    Observation : {len(step.ranks)} chunks "
                  f"(S{', S'.join(str(r) for r in step.ranks)})")
        else:
            print(f"    Observation : {step.observation[:200]}")
    return print_step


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

    agent = ReActAgent(use_case.llm, use_case, router, args.max_steps)
    printer = make_printer(args.show_observations)

    def ask(question: str) -> None:
        try:
            answer = agent.run(question, on_step=printer)
        except (ValueError, LLMError) as exc:
            print(f"Erreur : {exc}")
            return
        print("\n" + "=" * 70)
        print(answer.final_answer)
        print("=" * 70)

    try:
        if args.question:
            ask(args.question)
        else:
            print("PaperLens ReAct. Spécifications : "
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
