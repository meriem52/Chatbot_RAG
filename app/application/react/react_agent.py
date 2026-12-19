# app/application/react/react_agent.py
"""
ReAct agent for PaperLens (Yao et al., 2022: "ReAct: Synergizing
Reasoning and Acting in Language Models").

The model alternates explicit steps, all written as plain text:

    Thought: what I know, what I still need
    Action: search_specifications[{"query": "...", "specification": "23.501"}]
    Observation: <chunks returned by the tool, written by the application>
    ...
    Thought: I can answer now
    Action: finish[final answer with [S#] markers]

The loop is written by hand on top of LLMPort.generate(), so it works with
every provider (Gemini, Groq, OpenAI, Ollama...) without relying on native
function calling, and every step is kept in a visible trace (CLI, API,
React UI).

Tools reuse the SearchSession of the agentic modes: hybrid retrieval,
routing by specification, and [S#] markers stable across searches, then
replaced by verified sources (citation_formatter.apply_citations).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field

from app.application.answer_question import NOT_FOUND, AnswerQuestionUseCase
from app.application.services.citation_formatter import apply_citations
from app.application.services.retrieved_chunk import RetrievedChunk
from app.application.services.spec_search import SearchSession
from app.application.services.specification_routing import (
    SpecificationRouter,
)
from app.domain.repositories.llm import LLMPort

logger = logging.getLogger("paperlens.application.react")

DEFAULT_MAX_STEPS = 6

SYSTEM_PROMPT = f"""You are PaperLens, a ReAct agent that answers questions about 3GPP technical specifications.

You solve the question with interleaved Thought, Action and Observation steps.
At each turn write EXACTLY two lines and then stop:
Thought: <your reasoning: what you know, what is missing, what to do next>
Action: <one action>

Available actions:
- list_specifications[]
    Lists the specifications available in the index.
- search_specifications[{{"query": "<keywords>", "specification": "<number or empty>"}}]
    Hybrid search (BM25 + dense) in the chunks. "specification" is optional, e.g. "23.501"; leave it empty to search all.
- finish[<final answer>]
    Gives the final answer and ends the task.

The application then writes "Observation: ..." with the result of your action. Never write an Observation yourself.

Rules:
1. Search before answering. For a comparison or a question about several specifications, run one search per specification.
2. If the observation does not answer the question, think about why and search again with other keywords (full names instead of acronyms, other section names).
3. The final answer uses ONLY information written in the observations, never your own knowledge.
4. The final answer has at most 6 short sentences, in English, and answers exactly what was asked.
5. After each sentence of the final answer, cite the supporting chunk(s) with the markers exactly as written, e.g. [S2] or [S1, S3]. Never write document names, section titles or page numbers.
6. If the observations do not contain the answer, use exactly: finish[{NOT_FOUND}]
"""

FORCE_FINISH = (
    "You have reached the maximum number of steps. Write one Thought, then "
    "Action: finish[...] with the best answer the observations support, "
    f"or finish[{NOT_FOUND}]."
)

_THOUGHT = re.compile(r"Thought\s*\d*\s*:\s*(.*?)(?=\n\s*Action\s*\d*\s*:|\Z)",
                      re.IGNORECASE | re.DOTALL)
_ACTION_LINE = re.compile(r"^\s*Action\s*\d*\s*:", re.IGNORECASE | re.MULTILINE)
_ACTION = re.compile(r"Action\s*\d*\s*:\s*([A-Za-z_]+)\s*\[(.*)\]\s*$",
                     re.IGNORECASE | re.DOTALL)
_OBSERVATION = re.compile(r"\n\s*Observation\s*\d*\s*:", re.IGNORECASE)


@dataclass
class ReActStep:
    index: int
    thought: str
    action: str
    action_input: str
    observation: str
    ranks: list[int] = field(default_factory=list)


@dataclass
class ReActAnswer:
    question: str
    steps: list[ReActStep]
    raw_answer: str
    final_answer: str
    cited: list[RetrievedChunk]
    searches: list[dict]
    not_found: bool
    finished: bool

    def trace(self) -> list[dict]:
        return [asdict(step) for step in self.steps]


@dataclass(frozen=True)
class ParsedTurn:
    thought: str
    action: str
    action_input: str


def parse_turn(text: str) -> ParsedTurn:
    """Read 'Thought: ... / Action: name[input]' from one model output.

    Anything after a hallucinated 'Observation:' is dropped. A turn
    without a valid Action becomes action 'invalid'.
    """
    text = _OBSERVATION.split("\n" + text.strip(), maxsplit=1)[0].strip()

    thought_match = _THOUGHT.search(text)
    thought = thought_match.group(1).strip() if thought_match else ""

    line = _ACTION_LINE.search(text)
    match = _ACTION.match(text[line.start():].strip()) if line else None
    if not match:
        # The model answered without the format: keep the text as thought.
        return ParsedTurn(thought or text, "invalid", "")
    return ParsedTurn(thought, match.group(1).lower(), match.group(2).strip())


def _parse_search_input(raw: str) -> tuple[str, str | None]:
    """Accept JSON ({"query":..., "specification":...}) or plain text."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw.strip().strip('"'), None
    if isinstance(data, str):
        return data, None
    if not isinstance(data, dict):
        return str(data), None
    spec = data.get("specification") or None
    return str(data.get("query", "")), (str(spec) if spec else None)


class ReActAgent:
    def __init__(
        self,
        llm: LLMPort,
        use_case: AnswerQuestionUseCase,
        router: SpecificationRouter,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        self.llm = llm
        self.use_case = use_case
        self.router = router
        self.max_steps = max_steps

    def run(self, question: str, on_step=None) -> ReActAnswer:
        """Answer one question. on_step(step) is called after every step."""
        question = question.strip()
        if not question:
            raise ValueError("La question est vide.")

        session = SearchSession(use_case=self.use_case, router=self.router)
        steps: list[ReActStep] = []
        transcript = f"Question: {question}\n"

        for index in range(1, self.max_steps + 2):
            forced = index > self.max_steps
            prompt = transcript + (f"\n{FORCE_FINISH}\n" if forced else "")
            output = self.llm.generate(SYSTEM_PROMPT, prompt)
            turn = parse_turn(output)

            if forced and turn.action != "finish":
                # The model kept searching: no reliable answer.
                turn = ParsedTurn(turn.thought, "finish", NOT_FOUND)

            if turn.action == "finish":
                step = ReActStep(index, turn.thought, "finish",
                                 turn.action_input, "")
                steps.append(step)
                if on_step:
                    on_step(step)
                return self._final(question, steps, session,
                                   turn.action_input, finished=not forced)

            observation, ranks = self._act(session, turn)
            step = ReActStep(index, turn.thought, turn.action,
                             turn.action_input, observation, ranks)
            steps.append(step)
            if on_step:
                on_step(step)
            logger.info("ReAct step %d: %s[%s] -> %d chunks",
                        index, turn.action, turn.action_input[:80], len(ranks))

            transcript += (
                f"Thought: {turn.thought}\n"
                f"Action: {turn.action}[{turn.action_input}]\n"
                f"Observation: {observation}\n"
            )

        # Unreachable: the forced turn always finishes.
        return self._final(question, steps, session, NOT_FOUND, finished=False)

    def _act(self, session: SearchSession,
             turn: ParsedTurn) -> tuple[str, list[int]]:
        if turn.action == "list_specifications":
            return session.list_specifications(), []
        if turn.action == "search_specifications":
            query, spec = _parse_search_input(turn.action_input)
            before = len(session.searches)
            observation = session.search(query, spec)
            ranks = (session.searches[-1]["ranks"]
                     if len(session.searches) > before else [])
            return observation, ranks
        return (
            "Invalid action. Answer with one 'Thought:' line and one "
            "'Action:' line using list_specifications[], "
            "search_specifications[{...}] or finish[...].",
            [],
        )

    @staticmethod
    def _final(question: str, steps: list[ReActStep], session: SearchSession,
               raw: str, finished: bool) -> ReActAnswer:
        raw = raw.strip()
        if not raw or NOT_FOUND.lower() in raw.lower():
            return ReActAnswer(question, steps, raw, NOT_FOUND, [],
                               session.searches, True, finished)
        final, cited = apply_citations(raw, session.chunks)
        return ReActAnswer(question, steps, raw, final, cited,
                           session.searches, False, finished)
