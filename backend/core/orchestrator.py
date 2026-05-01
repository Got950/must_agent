"""Master orchestrator. Owns the full lifecycle of a single task:

    score → recall → route → execute → critique (and rewrite) → remember → audit
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .audit_log import AuditLog
from .memory import Memory, MemoryStore
from .priority_scorer import PriorityScorer, ScoreResult
from .self_critic import CritiqueResult, SelfCritic
from ..agents.binance_agent import BinanceAgent
from ..agents.code_agent import CodeAgent
from ..agents.rag_agent import RAGAgent
from ..agents.research_agent import ResearchAgent

logger = logging.getLogger(__name__)
_DEBUG_LOG_PATH = Path(__file__).resolve().parents[2] / "data" / "must-debug.ndjson"
_DEBUG_LOG_ENABLED = os.environ.get("MUST_AGENT_DEBUG_LOG", "").lower() in ("1", "true", "yes")


def _debug_ndjson(location: str, message: str, data: dict[str, Any], run_id: str = "1") -> None:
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


BINANCE_KEYWORDS = (
    "btc", "eth", "binance", "trade", "price", "signal",
    "rsi", "crypto", "usdt", "market", "bullish", "bearish",
)
CODE_KEYWORDS = (
    "code", "function", "class", "python", "javascript", "typescript",
    "write", "implement", "bug", "fix", "generate", "refactor",
)
RAG_KEYWORDS = (
    "remember", "recall", "memory", "session", "history",
    "decisions", "what did", "earlier", "previously",
    "what was", "from memory", "last task", "discussed", "covered",
)
RESEARCH_KEYWORDS = (
    "research", "search", "compare", "competitor", "news",
    "what is", "explain", "definition", "trend",
)

_MEMORY_INTENT_RE = re.compile(
    r"\b(remember|recall|memory|session|history|decisions?|earlier|previously|"
    r"from memory|what did|what we|what i|what was|last task|last thing|discussed|covered|asked you)\b",
    re.I,
)


@dataclass
class OrchestratorResult:
    task: str
    session_id: str
    agent_used: str
    priority_score: int
    output: str
    critique_score: float
    critique_passed: bool
    was_rewritten: bool
    memories_injected: int
    latency_ms: int
    score_breakdown: dict[str, Any]
    audit_id: int
    routing_reason: str
    critique_feedback: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "session_id": self.session_id,
            "agent_used": self.agent_used,
            "priority_score": self.priority_score,
            "output": self.output,
            "critique_score": self.critique_score,
            "critique_passed": self.critique_passed,
            "was_rewritten": self.was_rewritten,
            "memories_injected": self.memories_injected,
            "latency_ms": self.latency_ms,
            "score_breakdown": self.score_breakdown,
            "audit_id": self.audit_id,
            "routing_reason": self.routing_reason,
            "critique_feedback": self.critique_feedback,
            "error": self.error,
        }


class Orchestrator:
    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id or f"SES-{uuid.uuid4().hex[:6].upper()}"
        self.memory = MemoryStore()
        self.scorer = PriorityScorer()
        self.critic = SelfCritic()
        self.audit = AuditLog()
        self.agents: dict[str, Any] = {
            "code": CodeAgent(),
            "research": ResearchAgent(),
            "binance": BinanceAgent(),
            "rag": RAGAgent(),
        }

    async def run(self, task: str, context: str = "") -> OrchestratorResult:
        started = time.perf_counter()
        task = (task or "").strip()
        _debug_ndjson(
            "backend/core/orchestrator.py:run:entry",
            "Task run started",
            {"task_len": len(task), "session_id": self.session_id},
        )
        if not task:
            return self._empty_result()

        agent_key, route_reason = self._route(task)
        _debug_ndjson(
            "backend/core/orchestrator.py:run:routing",
            "Route selected",
            {"agent": agent_key, "reason": route_reason},
        )

        score: ScoreResult = await self.scorer.score(task, context=context)
        _debug_ndjson(
            "backend/core/orchestrator.py:run:score",
            "Score completed",
            {"final_score": score.final_score, "score_error": score.error},
        )

        memories = self.memory.recall(task, n=5)
        if not memories and _MEMORY_INTENT_RE.search(task):
            memories = self.memory.recall_recent(n=12)
        memory_count = len(memories)
        _debug_ndjson(
            "backend/core/orchestrator.py:run:memory_recall",
            "Memory recall finished",
            {"memory_count": memory_count},
        )

        agent = self.agents[agent_key]
        try:
            agent_output = await agent.execute(task, memories)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Agent %s failed", agent_key)
            agent_output = f"[agent error: {exc}]"

        critique: CritiqueResult = await self.critic.critique_and_fix(task, agent_output)
        final_output = critique.final_output

        self.memory.remember(
            content=task,
            type="task",
            agent=agent_key,
            session_id=self.session_id,
            importance=min(1.0, score.final_score / 10000),
        )
        self.memory.remember(
            content=final_output[:2000],
            type="result",
            agent=agent_key,
            session_id=self.session_id,
            importance=min(1.0, critique.overall / 10),
        )

        latency_ms = int((time.perf_counter() - started) * 1000)
        _debug_ndjson(
            "backend/core/orchestrator.py:run:exit",
            "Task run completed",
            {"agent": agent_key, "latency_ms": latency_ms, "rewritten": critique.was_rewritten},
        )

        audit_id = self.audit.log(
            session_id=self.session_id,
            agent=agent_key,
            action="run_task",
            input_summary=task,
            output_summary=final_output,
            priority_score=score.final_score,
            critique_score=critique.overall,
            latency_ms=latency_ms,
            was_rewritten=critique.was_rewritten,
            success=True,
        )

        return OrchestratorResult(
            task=task,
            session_id=self.session_id,
            agent_used=agent_key,
            priority_score=score.final_score,
            output=final_output,
            critique_score=round(critique.overall, 2),
            critique_passed=critique.overall >= self.critic.REWRITE_THRESHOLD,
            was_rewritten=critique.was_rewritten,
            memories_injected=memory_count,
            latency_ms=latency_ms,
            score_breakdown=score.to_dict(),
            audit_id=audit_id,
            routing_reason=route_reason,
            critique_feedback=critique.feedback,
            error=critique.error,
        )

    def _route(self, task: str) -> tuple[str, str]:
        t = task.lower()
        for kw in BINANCE_KEYWORDS:
            if kw in t:
                return "binance", f"matched binance keyword: '{kw}'"
        for kw in RAG_KEYWORDS:
            if kw in t:
                return "rag", f"matched memory/rag keyword: '{kw}'"
        for kw in CODE_KEYWORDS:
            if kw in t:
                return "code", f"matched code keyword: '{kw}'"
        for kw in RESEARCH_KEYWORDS:
            if kw in t:
                return "research", f"matched research keyword: '{kw}'"
        return "code", "default route"

    def _empty_result(self) -> OrchestratorResult:
        return OrchestratorResult(
            task="",
            session_id=self.session_id,
            agent_used="none",
            priority_score=0,
            output="(empty task)",
            critique_score=0.0,
            critique_passed=False,
            was_rewritten=False,
            memories_injected=0,
            latency_ms=0,
            score_breakdown={},
            audit_id=0,
            routing_reason="empty task",
            critique_feedback="",
        )
