"""FastAPI front door for the RAG agent.

Run: uvicorn esg_llm.api:app --port 8000   (LLM backend from LLM_BACKEND; see esg_llm.rag.llm)
Env: ESG_CORPUS (data/processed/corpus.jsonl), ESG_INDEX_DIR (data/index), ESG_EMBEDDER (minilm|hashing)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from esg_llm.rag.agent import ask, build_graph
from esg_llm.rag.llm import make_chat_model
from esg_llm.rag.retrieval import HashingEmbedder, build_retriever

log = logging.getLogger("esg_llm.api")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
LOG_FIELDS = ("event", "run_id", "outcome", "duration_ms", "backend", "route", "n_citations", "error_type")


def emit(**fields) -> None:
    """Allowlisted structured event; never includes questions, passages or answers."""
    log.info(json.dumps({k: fields[k] for k in LOG_FIELDS if k in fields}))


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(4, ge=1, le=10)


class Citation(BaseModel):
    n: int
    passage_id: str
    doc: str
    page: str


class AskResponse(BaseModel):
    run_id: str
    answer: str
    citations: list[Citation]
    grounded: bool
    route: str
    backend: str
    latency_ms: float


def create_app(graph=None, backend: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.graph is None:
            embedder = HashingEmbedder() if os.environ.get("ESG_EMBEDDER") == "hashing" else None
            retriever = build_retriever(
                Path(os.environ.get("ESG_CORPUS", "data/processed/corpus.jsonl")),
                Path(os.environ.get("ESG_INDEX_DIR", "data/index")),
                embedder,
            )
            llm, app.state.backend = make_chat_model()
            app.state.graph = build_graph(retriever, llm)
        yield

    app = FastAPI(title="ESG RAG agent", version="0.1.0", lifespan=lifespan)
    app.state.graph, app.state.backend = graph, backend or "unset"

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "ready": app.state.graph is not None, "backend": app.state.backend}

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(req: AskRequest, request: Request) -> AskResponse:
        rid = request.headers.get("x-run-id", "")
        run_id = rid if _RUN_ID_RE.match(rid) else uuid.uuid4().hex
        t0 = time.perf_counter()
        try:
            state = ask(app.state.graph, req.question, req.top_k, run_id)
        except ValueError as exc:
            emit(event="ask", run_id=run_id, outcome="rejected", error_type=type(exc).__name__)
            raise HTTPException(422, "invalid question") from None
        except Exception as exc:  # upstream LLM/network failure: safe message, typed log
            emit(
                event="ask",
                run_id=run_id,
                outcome="error",
                error_type=type(exc).__name__,
                duration_ms=round((time.perf_counter() - t0) * 1000, 1),
                backend=app.state.backend,
            )
            raise HTTPException(502, "upstream model error") from None
        ms = (time.perf_counter() - t0) * 1000
        emit(
            event="ask",
            run_id=run_id,
            outcome="success",
            duration_ms=round(ms, 1),
            backend=app.state.backend,
            route=state["route"],
            n_citations=len(state["citations"]),
        )
        return AskResponse(
            run_id=run_id,
            answer=state["answer"],
            citations=state["citations"],
            grounded=state["grounded"],
            route=state["route"],
            backend=app.state.backend,
            latency_ms=round(ms, 1),
        )

    return app


app = create_app()
