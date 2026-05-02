"""FastAPI entry point for MUST Agent.

Run:
    uvicorn backend.main:app --reload
"""
from __future__ import annotations

import logging
import os
import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)
logger = logging.getLogger("must_agent")
ROOT_DIR = _PROJECT_ROOT
_DEBUG_LOG_PATH = _PROJECT_ROOT / "data" / "must-debug.ndjson"
_DEBUG_LOG_ENABLED = os.environ.get("MUST_AGENT_DEBUG_LOG", "").lower() in ("1", "true", "yes")


def _debug_ndjson(location: str, message: str, data: dict[str, Any], run_id: str = "1") -> None:
    """Append one NDJSON line when MUST_AGENT_DEBUG_LOG is enabled (no secrets)."""
    if not _DEBUG_LOG_ENABLED:
        return
    try:
        payload = {
            "runId": run_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(datetime.now(timezone.utc).timestamp() * 1000),
        }
        _DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _DEBUG_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except OSError:
        pass


if not os.environ.get("OPENAI_API_KEY"):
    logger.warning("OPENAI_API_KEY not set — LLM-backed endpoints will return fallback responses.")

from .core.memory import VALID_TYPES  # noqa: E402
from .core.http_security import (  # noqa: E402
    API_KEY_HEADER,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    cors_allowlist,
    expected_api_key,
    require_api_key,
)
from .core.orchestrator import Orchestrator  # noqa: E402
from .agents.rag_agent import RAGAgent  # noqa: E402
from .benchmark.runner import BenchmarkRunner  # noqa: E402

app = FastAPI(title="MUST Agent", version="2.0.0", docs_url=None, redoc_url=None)

app.add_middleware(RateLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_allowlist(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", API_KEY_HEADER],
    expose_headers=[],
)

_orchestrator: Orchestrator | None = None
_rag: RAGAgent | None = None


def get_orchestrator() -> Orchestrator:
    global _orchestrator
    if _orchestrator is None:
        _debug_ndjson("backend/main.py:get_orchestrator", "Creating orchestrator singleton", {})
        _orchestrator = Orchestrator()
    return _orchestrator


def get_rag() -> RAGAgent:
    global _rag
    if _rag is None:
        _rag = RAGAgent()
    return _rag


async def verify_must_api_key(request: Request) -> None:
    require_api_key(request)


api_router = APIRouter(prefix="/api", dependencies=[Depends(verify_must_api_key)])


# ---------- request models ----------


class TaskRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=50_000)
    context: str = Field("", max_length=50_000)


class RecallRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    n: int = Field(5, ge=1, le=100)
    filter_type: str | None = Field(default=None, max_length=200)


class IngestRequest(BaseModel):
    path: str | None = Field(None, max_length=2048)
    github_url: str | None = Field(None, max_length=2048)
    branch: str = Field("main", max_length=200)


# ---------- helpers ----------


def _safe_ingest_folder_path(path: str) -> Path:
    """Reject path traversal; folder must exist under project root."""
    base = ROOT_DIR.resolve()
    candidate = (base / path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Ingest path must stay inside the project directory.") from exc
    if not candidate.exists() or not candidate.is_dir():
        raise HTTPException(status_code=400, detail="Ingest path must be an existing directory under the project.")
    return candidate


# ---------- public routes ----------


@app.get("/")
async def serve_spa() -> FileResponse:
    """Serve the UI from the same origin as the API (avoids file:// and wrong .html handlers)."""
    path = ROOT_DIR / "index.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(
        path,
        media_type="text/html; charset=utf-8",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness only — no configuration or secret hints."""
    return {
        "status": "ok",
    }


# Bump when /api/meta contract or minimum required routes change (SPA enforces via api_revision).
API_META_REVISION = 2


@app.get("/api/meta")
async def api_meta() -> dict[str, Any]:
    """Whether the server has MUST_AGENT_API_KEY configured (SPA uses this before calling /api/*)."""
    return {
        "api_auth_configured": bool(expected_api_key()),
        "api_revision": API_META_REVISION,
    }


# ---------- authenticated API ----------


@api_router.post("/task")
async def run_task(req: TaskRequest) -> dict[str, Any]:
    _debug_ndjson(
        "backend/main.py:run_task:entry",
        "Received /api/task",
        {"task_len": len(req.task), "has_context": bool(req.context)},
    )
    orch = get_orchestrator()
    try:
        result = await orch.run(req.task, context=req.context)
    except Exception as exc:  # noqa: BLE001
        _debug_ndjson(
            "backend/main.py:run_task:error",
            "Orchestrator raised exception",
            {"error": str(exc), "exc_type": type(exc).__name__},
        )
        logger.exception("Orchestrator run failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    _debug_ndjson(
        "backend/main.py:run_task:exit",
        "Completed /api/task",
        {"agent_used": result.agent_used, "latency_ms": result.latency_ms, "score": result.priority_score},
    )
    return result.to_dict()


@api_router.get("/memory")
async def list_memory(limit: int = 50, agent: str | None = None) -> dict[str, Any]:
    orch = get_orchestrator()
    items = orch.memory.recall_recent(n=limit, agent=agent)
    return {
        "stats": orch.memory.stats(),
        "items": [m.to_dict() for m in items],
    }


@api_router.post("/memory/recall")
async def recall_memory(req: RecallRequest) -> dict[str, Any]:
    if req.filter_type is not None and req.filter_type not in VALID_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"filter_type must be one of: {sorted(VALID_TYPES)}",
        )
    orch = get_orchestrator()
    items = orch.memory.recall(req.query, n=req.n, filter_type=req.filter_type)
    return {"items": [m.to_dict() for m in items]}


@api_router.get("/audit")
async def get_audit(limit: int = 50, session: str | None = None) -> dict[str, Any]:
    orch = get_orchestrator()
    rows = orch.audit.query(session_id=session, limit=limit)
    return {"items": rows, "stats": orch.audit.stats()}


@api_router.get("/metrics")
async def get_metrics() -> dict[str, Any]:
    orch = get_orchestrator()
    audit_stats = orch.audit.stats()
    memory_stats = orch.memory.stats()
    return {
        "session_id": orch.session_id,
        "tasks_completed": audit_stats["total"],
        "avg_priority_score": audit_stats["avg_priority_score"],
        "avg_critique_score": audit_stats["avg_critique_score"],
        "avg_latency_ms": audit_stats["avg_latency_ms"],
        "rewrites": audit_stats["rewrites"],
        "memories_total": memory_stats["total"],
        "by_agent": audit_stats["by_agent"],
        "openai_configured": bool(os.environ.get("OPENAI_API_KEY")),
    }


@api_router.post("/benchmark")
async def run_benchmark(limit: int | None = None) -> dict[str, Any]:
    orch = get_orchestrator()
    runner = BenchmarkRunner(orchestrator=orch)
    report = await runner.run(limit=limit)
    return report.to_dict()


def _validate_github_url(url: str) -> str:
    u = (url or "").strip()
    if not u:
        raise HTTPException(status_code=400, detail="github_url is empty.")
    lower = u.lower()
    if "://" in u:
        scheme = u.split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            raise HTTPException(
                status_code=400,
                detail="github_url must use http or https (no file:// or other schemes).",
            )
    if lower.startswith("file:") or lower.startswith("javascript:") or lower.startswith("data:"):
        raise HTTPException(status_code=400, detail="Invalid github_url scheme.")
    return u


@api_router.post("/ingest")
async def ingest(req: IngestRequest) -> dict[str, Any]:
    if not req.path and not req.github_url:
        raise HTTPException(status_code=400, detail="Provide either 'path' or 'github_url'.")
    if req.path and req.github_url:
        raise HTTPException(
            status_code=400,
            detail="Provide only one of 'path' or 'github_url', not both.",
        )
    rag = get_rag()
    if req.github_url:
        safe_url = _validate_github_url(req.github_url)
        report = await rag.ingest_github(safe_url, branch=req.branch)
    else:
        safe = _safe_ingest_folder_path(req.path or "")
        report = await rag.ingest_folder(str(safe))
    return report.to_dict()


app.include_router(api_router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Any, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception")
    return JSONResponse(status_code=500, content={"detail": str(exc)})


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("MUST_BIND_HOST", "127.0.0.1")
    uvicorn.run("backend.main:app", host=host, port=8000, reload=True)
