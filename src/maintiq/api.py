from __future__ import annotations

from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from maintiq.db import init_db, ping_db
from maintiq.ingestion import IngestionService
from maintiq.orchestration import MaintIQOrchestrator
from maintiq.settings import get_settings


class IngestRequest(BaseModel):
    path: str = Field(default="data/sample_corpus")


class AskRequest(BaseModel):
    query: str = Field(min_length=1)
    asset_id: str | None = None


class AskResponse(BaseModel):
    answer: str
    route: str
    citations: list[str]
    confidence: float
    blocked_reason: str | None = None
    retrieved_contexts: list[dict[str, Any]]


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "database": ping_db(settings)}

    @app.post("/ingest")
    def ingest(request: IngestRequest) -> dict[str, Any]:
        source_path = Path(request.path)
        if not source_path.exists():
            raise HTTPException(status_code=404, detail=f"Path not found: {source_path}")
        try:
            init_db(settings)
            report = IngestionService(settings).ingest_directory(source_path)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "documents": report.documents,
            "chunks": report.chunks,
            "source_paths": report.source_paths,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        try:
            init_db(settings)
            state = MaintIQOrchestrator(settings).answer(request.query, request.asset_id)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        decision = state["decision"]
        hits = state.get("hits", [])
        return AskResponse(
            answer=state.get("answer", ""),
            route=decision.route,
            citations=state.get("citations", []),
            confidence=state.get("confidence", 0.0),
            blocked_reason=state.get("blocked_reason"),
            retrieved_contexts=[hit.preview() for hit in hits],
        )

    return app


app = create_app()


def main() -> None:
    uvicorn.run("maintiq.api:app", host="127.0.0.1", port=8717, reload=True)
