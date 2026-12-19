# app/application/agent/paperlens_agent.py
"""
PaperLens agent built with the OpenAI Agents SDK (`openai-agents`).

The classic pipeline (answer_question.py) follows a fixed path:
plan -> retrieve -> answer. In agentic mode the LLM decides itself which
searches to run, on which specification, and how many times, by calling
the tools below. The retrieval stack (BM25 + dense + RRF, routing,
section diversity) and the verified citations are reused unchanged.

    question
      ↓
    Agent (OpenAI Agents SDK)
      ├─ list_specifications()                -> indexed specifications
      └─ search_specifications(query, spec?)  -> chunks with [S#] markers
      ↓  (as many tool calls as needed, max_turns bounded)
    answer with [S#] markers
      ↓
    markers -> verified sources (citation_formatter.apply_citations)

The [S#] numbering is kept in the run context, so a chunk returned by two
different searches keeps the same marker and citations stay valid across
tool calls.

Any OpenAI-compatible provider of api_llm.PROVIDERS works (Gemini, Groq,
OpenAI, OpenRouter, Mistral, custom) as well as Ollama, through
`OpenAIChatCompletionsModel`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from agents import (
    Agent,
    ModelSettings,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

from app.application.answer_question import (
    CANDIDATE_POOL,
    NOT_FOUND,
    AnswerQuestionUseCase,
    expand_query,
)
from app.application.services.citation_formatter import apply_citations
from app.application.services.context_builder import build_context
from app.application.services.retrieved_chunk import RetrievedChunk
from app.application.services.specification_routing import (
    SpecificationRouter,
)
from app.config.settings import Settings
from app.domain.exceptions import LLMError
from app.infrastructure.llm.api_llm import PROVIDERS, _env_value, resolve_model

logger = logging.getLogger("paperlens.application.agent")

TOOL_TOP_K = 6          # chunks returned by one search_specifications call
DEFAULT_MAX_TURNS = 8   # LLM turns allowed per question (tool calls included)
OLLAMA_BASE_URL = "http://localhost:11434/v1"

INSTRUCTIONS = f"""You are PaperLens, an agent that answers questions about 3GPP technical specifications.

Tools:
- list_specifications: the specifications available in the index.
- search_specifications: hybrid search (BM25 + dense) in the chunks, optionally restricted to one specification such as "23.501".

How to work:
1. Search before answering. For a comparison or a question about several specifications, run one search per specification.
2. If the chunks returned do not answer the question, reformulate and search again (other keywords, full names instead of acronyms).
3. Use ONLY the information written in the chunks returned by the tools. Never use your own knowledge.
4. Answer in at most 6 short sentences, in English, exactly what was asked.
5. After each sentence, cite the chunk(s) that support it with the markers exactly as written, for example [S2] or [S1, S3]. Never write document names, section titles or page numbers: the application adds the sources from the markers.
6. If the chunks do not contain the answer, reply with exactly this sentence and nothing else:
{NOT_FOUND}
"""


@dataclass
class AgentRunContext:
    """State shared by the tools during one question."""

    use_case: AnswerQuestionUseCase
    router: SpecificationRouter
    chunks: list[RetrievedChunk] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list)
    _rank_by_id: dict[str, int] = field(default_factory=dict)

    def register(self, items: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Give each chunk a stable [S#] rank for the whole run."""
        out = []
        for item in items:
            chunk_id = item.chunk.chunk_id
            rank = self._rank_by_id.get(chunk_id)
            if rank is None:
                rank = len(self.chunks) + 1
                self._rank_by_id[chunk_id] = rank
                self.chunks.append(
                    RetrievedChunk(rank=rank, score=item.score, chunk=item.chunk)
                )
            out.append(self.chunks[rank - 1])
        return out


@dataclass
class AgentAnswer:
    question: str
    raw_answer: str
    final_answer: str
    cited: list[RetrievedChunk]
    searches: list[dict]
    not_found: bool


# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------


@function_tool
def list_specifications(ctx: RunContextWrapper[AgentRunContext]) -> str:
    """List the 3GPP specifications available in the index."""
    return ", ".join(ctx.context.router.available()) or "(index is empty)"


@function_tool
def search_specifications(
    ctx: RunContextWrapper[AgentRunContext],
    query: str,
    specification: str | None = None,
) -> str:
    """Search the indexed 3GPP specifications and return the best chunks.

    Args:
        query: Keywords or a short question to search for.
        specification: Optional specification number, e.g. "23.501".
            Leave empty to search all specifications.
    """
    run = ctx.context

    try:
        spec = run.router.resolve(specification)
    except ValueError as exc:
        return f"Error: {exc}"

    allowed = run.router.allowed_ids(spec) if spec else None
    search_text = expand_query(query)

    fused = run.use_case.retriever.retrieve(search_text, top_k=CANDIDATE_POOL)
    selected, _scanned, _eligible, _quota = run.use_case._select(
        fused, allowed, spec,
    )
    chunks = run.register(selected[:TOOL_TOP_K])

    run.searches.append({
        "query": query,
        "search_text": search_text,
        "specification": spec,
        "chunk_ids": [item.chunk.chunk_id for item in chunks],
    })
    logger.info("search_specifications(%r, %s) -> %d chunks",
                query, spec or "all", len(chunks))

    if not chunks:
        return "No chunk found for this search."
    return build_context(chunks)


# ----------------------------------------------------------------------
# Model and agent
# ----------------------------------------------------------------------


def build_model(settings: Settings) -> OpenAIChatCompletionsModel:
    """Chat Completions model for the provider chosen in Settings."""
    provider = settings.llm_provider.lower().strip()

    if provider == "ollama":
        base_url = settings.llm_api_base_url or OLLAMA_BASE_URL
        api_key = settings.llm_api_key or "ollama"
        model = settings.llm_model
    else:
        preset = PROVIDERS.get(provider, {})
        base_url = settings.llm_api_base_url or preset.get("base_url")
        if not base_url:
            raise LLMError(
                f"Unknown provider '{provider}' and no "
                "PAPERLENS_LLM_API_BASE_URL given."
            )
        key_env = preset.get("key_env", "")
        api_key = settings.llm_api_key or _env_value(key_env)
        if not api_key:
            raise LLMError(
                f"Missing API key for provider '{provider}': set "
                f"{key_env + ' or ' if key_env else ''}PAPERLENS_LLM_API_KEY"
            )
        model = resolve_model(settings)

    # Traces are sent to the OpenAI platform: only possible with an
    # OpenAI key. Off for every other provider.
    set_tracing_disabled(provider != "openai")

    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=settings.llm_api_timeout,
        max_retries=settings.llm_api_max_retries,
    )
    logger.info("Agent model: provider=%s model=%s", provider, model)
    return OpenAIChatCompletionsModel(model=model, openai_client=client)


def build_agent(settings: Settings) -> Agent[AgentRunContext]:
    model_settings = ModelSettings(temperature=settings.temperature)
    if settings.llm_max_tokens:
        model_settings.max_tokens = settings.llm_max_tokens

    return Agent[AgentRunContext](
        name="PaperLens",
        instructions=INSTRUCTIONS,
        tools=[list_specifications, search_specifications],
        model=build_model(settings),
        model_settings=model_settings,
    )


def run_agent(
    agent: Agent[AgentRunContext],
    use_case: AnswerQuestionUseCase,
    router: SpecificationRouter,
    question: str,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> AgentAnswer:
    question = question.strip()
    if not question:
        raise ValueError("La question est vide.")

    context = AgentRunContext(use_case=use_case, router=router)
    result = Runner.run_sync(
        agent, question, context=context, max_turns=max_turns,
    )
    raw = str(result.final_output or "").strip()

    if not raw or NOT_FOUND.lower() in raw.lower():
        return AgentAnswer(question, raw, NOT_FOUND, [], context.searches, True)

    final, cited = apply_citations(raw, context.chunks)
    return AgentAnswer(question, raw, final, cited, context.searches, False)
