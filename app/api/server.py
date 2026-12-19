# app/api/server.py
"""
HTTP API used by the React frontend (frontend/).

Run from the project root:
    uvicorn app.api.server:app --reload --port 8000

Endpoints:
    GET  /api/health          -> status and LLM label
    GET  /api/specifications  -> indexed specifications
    POST /api/ask             -> {question, mode, specification?}
         mode = "pipeline" (plan -> retrieve -> answer, answer_question.py)
              | "agent"    (OpenAI Agents SDK, agent/paperlens_agent.py)
              | "react"    (ReAct loop, react/react_agent.py)

The answer always has the same shape: final_answer, sources (verified
chunks cited by the answer) and trace (the steps of the chosen mode), so
the frontend renders the three modes with the same components.

If frontend/dist exists (npm run build), it is served at "/".
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.application.answer_question import AnswerQuestionUseCase
from app.application.services.retrieved_chunk import RetrievedChunk
from app.application.services.specification_routing import (
    SpecificationRouter,
)
from app.config.settings import settings
from app.domain.exceptions import LLMError

logger = logging.getLogger("paperlens.api")

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"

Mode = Literal["pipeline", "agent", "react"]


# ----------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Mode = "react"
    specification: str | None = None


class Source(BaseModel):
    rank: int
    specification: str
    pages: list[int]
    section: str
    text: str


class AskResponse(BaseModel):
    question: str
    mode: Mode
    final_answer: str
    not_found: bool
    sources: list[Source]
    trace: list[dict[str, Any]]


# ----------------------------------------------------------------------
# Resources (loaded once, on first request)
# ----------------------------------------------------------------------


class Resources:
    def __init__(self) -> None:
        from app.application.ask_cli import build_use_case

        self.use_case, self.router, self.qdrant = build_use_case()
        self._agent = None

    @property
    def sdk_agent(self):
        if self._agent is None:
            from app.application.agent.paperlens_agent import build_agent
            self._agent = build_agent(settings)
        return self._agent


_resources: Resources | None = None
_lock = threading.Lock()


def get_resources() -> Resources:
    global _resources
    with _lock:
        if _resources is None:
            try:
                _resources = Resources()
            except FileNotFoundError as exc:
                raise HTTPException(503, f"Index not ready: {exc}") from exc
    return _resources


# ----------------------------------------------------------------------
# Mode runners
# ----------------------------------------------------------------------


def _source(item: RetrievedChunk) -> Source:
    c = item.chunk
    return Source(rank=item.rank, specification=c.specification,
                  pages=list(c.pages), section=c.section, text=c.text)


def run_pipeline(use_case: AnswerQuestionUseCase, req: AskRequest) -> AskResponse:
    answer = use_case.run(req.question, req.specification)
    sources: list[Source] = []
    trace: list[dict[str, Any]] = []
    for sa in answer.sub_answers:
        cited = [i for i in sa.chunks if i.rank in sa.cited_ranks]
        sources.extend(_source(i) for i in cited)
        trace.append({
            "type": "sub_question",
            "question": sa.sub.question,
            "query": sa.search_text,
            "specification": sa.routing.specification,
            "chunks": len(sa.chunks),
            "answer": sa.final_answer,
        })
    return AskResponse(
        question=answer.question, mode="pipeline",
        final_answer=answer.final_answer,
        not_found=all(sa.not_found for sa in answer.sub_answers),
        sources=sources, trace=trace,
    )


def run_sdk_agent(res: Resources, req: AskRequest) -> AskResponse:
    from app.application.agent.paperlens_agent import run_agent

    answer = run_agent(res.sdk_agent, res.use_case, res.router, req.question)
    trace = [{"type": "search", **s} for s in answer.searches]
    return AskResponse(
        question=answer.question, mode="agent",
        final_answer=answer.final_answer, not_found=answer.not_found,
        sources=[_source(i) for i in answer.cited], trace=trace,
    )


def run_react(use_case: AnswerQuestionUseCase, router: SpecificationRouter,
              req: AskRequest) -> AskResponse:
    from app.application.react.react_agent import ReActAgent

    answer = ReActAgent(use_case.llm, use_case, router).run(req.question)
    trace = [{"type": "react_step", **step} for step in answer.trace()]
    return AskResponse(
        question=answer.question, mode="react",
        final_answer=answer.final_answer, not_found=answer.not_found,
        sources=[_source(i) for i in answer.cited], trace=trace,
    )


# ----------------------------------------------------------------------
# App
# ----------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    if _resources is not None:
        _resources.qdrant.close()


app = FastAPI(title="PaperLens API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    from app.infrastructure.llm.factory import describe_llm
    return {"status": "ok", "llm": describe_llm(settings)}


@app.get("/api/specifications")
def specifications(res: Resources = Depends(get_resources)) -> list[str]:
    return res.router.available()


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest, res: Resources = Depends(get_resources)) -> AskResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so the blocking
    # retrieval / LLM calls do not freeze the server.
    try:
        if req.mode == "pipeline":
            return run_pipeline(res.use_case, req)
        if req.mode == "agent":
            return run_sdk_agent(res, req)
        return run_react(res.use_case, res.router, req)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(502, f"LLM error: {exc}") from exc
    except Exception as exc:  # Agents SDK errors, unexpected failures
        logger.exception("ask failed")
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="ui")
