"""Priority scoring engine.

Maps any task → a single integer in [0, 10000] that the orchestrator and the UI
can sort on. The formula is fixed and visible to the recruiter (see README).

    raw   = (impact * 0.40) + (urgency * 0.25) + (strategic_fit * 0.20)
            - (effort * 0.15)
    final = int(raw * 100)        →  range 0–10,000
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .openai_client import OpenAIClient

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

WEIGHTS: dict[str, float] = {
    "impact": 0.40,
    "urgency": 0.25,
    "strategic_fit": 0.20,
    "effort": 0.15,  # subtracted
}

COMPANY_PRIORITIES: list[str] = [
    "1. Binance integration — highest priority project",
    "2. AI-native workflows and agent tooling",
    "3. Cursor integration and developer experience",
    "4. Vision 2.0 — multi-agent orchestration platform",
]

SCORER_SYSTEM_PROMPT = f"""You are a ruthless task priority engine for an AI-native startup.
Score the task on 4 dimensions (each 0–100) and return ONLY valid JSON — no markdown, no preamble:
{{"impact":85,"urgency":60,"strategic_fit":75,"effort":40,"confidence":0.87,
 "reasoning":{{"impact":"...","urgency":"...","strategic_fit":"...","effort":"..."}}}}

Company priorities (use for strategic_fit):
{chr(10).join(COMPANY_PRIORITIES)}

Be ruthless. High effort should significantly penalize the score.
Output JSON only — no surrounding text or code fences."""


@dataclass
class ScoreResult:
    impact: float
    urgency: float
    strategic_fit: float
    effort: float
    raw_score: float
    final_score: int
    reasoning: dict[str, str]
    confidence: float
    latency_ms: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "impact": self.impact,
            "urgency": self.urgency,
            "strategic_fit": self.strategic_fit,
            "effort": self.effort,
            "raw_score": self.raw_score,
            "final_score": self.final_score,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


class PriorityScorer:
    def __init__(self, client: OpenAIClient | None = None) -> None:
        self._client = client
        self._client_error: str | None = None
        if client is None:
            try:
                self._client = OpenAIClient(model=MODEL)
            except Exception as exc:  # noqa: BLE001
                self._client_error = str(exc)
                logger.warning("OpenAI client init failed: %s", exc)

    async def score(
        self,
        task: str,
        context: str = "",
        deadline_days: int | None = None,
    ) -> ScoreResult:
        started = time.perf_counter()
        if self._client is None:
            return self._fallback(task, self._client_error or "no client", started)
        user_msg = self._build_user_message(task, context, deadline_days)
        try:
            resp = await self._client.generate(
                system=SCORER_SYSTEM_PROMPT,
                user=user_msg,
                max_tokens=600,
            )
            text = resp.text
            data = _safe_json(text)
        except Exception as exc:  # noqa: BLE001 — network/provider surface many errors
            logger.warning("Scorer LLM call failed: %s", exc)
            return self._fallback(task, str(exc), started)

        if not data:
            return self._neutral_malformed_scorer(started)

        impact = _clip(data.get("impact", 50), 0, 100)
        urgency = _clip(data.get("urgency", 50), 0, 100)
        strategic_fit = _clip(data.get("strategic_fit", 50), 0, 100)
        effort = _clip(data.get("effort", 50), 0, 100)

        raw = (
            impact * WEIGHTS["impact"]
            + urgency * WEIGHTS["urgency"]
            + strategic_fit * WEIGHTS["strategic_fit"]
            - effort * WEIGHTS["effort"]
        )
        raw = max(0.0, min(100.0, raw))
        final_score = int(round(raw * 100))

        reasoning = data.get("reasoning") or {}
        if not isinstance(reasoning, dict):
            reasoning = {"summary": str(reasoning)}

        return ScoreResult(
            impact=impact,
            urgency=urgency,
            strategic_fit=strategic_fit,
            effort=effort,
            raw_score=round(raw, 2),
            final_score=final_score,
            reasoning={k: str(v) for k, v in reasoning.items()},
            confidence=float(_clip(data.get("confidence", 0.7), 0, 1)),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def rank(self, tasks: list[str]) -> list[tuple[str, ScoreResult]]:
        ranked: list[tuple[str, ScoreResult]] = []
        for task in tasks:
            r = await self.score(task)
            ranked.append((task, r))
        ranked.sort(key=lambda pair: pair[1].final_score, reverse=True)
        return ranked

    @staticmethod
    def _build_user_message(task: str, context: str, deadline_days: int | None) -> str:
        parts = [f"TASK:\n{task.strip()}"]
        if context:
            parts.append(f"\nCONTEXT:\n{context.strip()}")
        if deadline_days is not None:
            parts.append(f"\nDEADLINE: {deadline_days} day(s) from now")
        parts.append("\nReturn JSON only.")
        return "\n".join(parts)

    def _neutral_malformed_scorer(self, started: float) -> ScoreResult:
        """LLM returned empty or unparseable JSON — neutral band aligned with the SPA (~5000)."""
        impact = urgency = strategic_fit = 66.0
        effort = 41.0
        raw = max(
            0.0,
            min(
                100.0,
                impact * WEIGHTS["impact"]
                + urgency * WEIGHTS["urgency"]
                + strategic_fit * WEIGHTS["strategic_fit"]
                - effort * WEIGHTS["effort"],
            ),
        )
        return ScoreResult(
            impact=impact,
            urgency=urgency,
            strategic_fit=strategic_fit,
            effort=effort,
            raw_score=round(raw, 2),
            final_score=int(round(raw * 100)),
            reasoning={
                "fallback": "Scorer returned empty or unparseable JSON — neutral score for the pipeline.",
            },
            confidence=0.35,
            latency_ms=int((time.perf_counter() - started) * 1000),
            error="scorer_parse",
        )

    def _fallback(self, task: str, err: str, started: float) -> ScoreResult:
        # Heuristic score so the pipeline keeps working even without the LLM.
        t = task.lower()
        impact = 60 + (10 if "binance" in t else 0)
        urgency = 70 if any(w in t for w in ("bug", "blocker", "outage", "fix")) else 40
        fit = 70 if any(w in t for w in ("binance", "agent", "cursor")) else 40
        effort = 60 if any(w in t for w in ("design", "rebuild", "migrate")) else 30
        raw = (
            impact * WEIGHTS["impact"]
            + urgency * WEIGHTS["urgency"]
            + fit * WEIGHTS["strategic_fit"]
            - effort * WEIGHTS["effort"]
        )
        raw = max(0.0, min(100.0, raw))
        return ScoreResult(
            impact=impact,
            urgency=urgency,
            strategic_fit=fit,
            effort=effort,
            raw_score=round(raw, 2),
            final_score=int(round(raw * 100)),
            reasoning={"fallback": "heuristic score — LLM unavailable"},
            confidence=0.3,
            latency_ms=int((time.perf_counter() - started) * 1000),
            error=err,
        )


def _clip(v: Any, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return (lo + hi) / 2


def _extract_text(resp: Any) -> str:
    try:
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                return block.text or ""
        return ""
    except Exception:  # noqa: BLE001
        return ""


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _safe_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    if text and text[0] != "{":
        # Sometimes the model leads with prose — grab the first {...} block.
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        logger.warning("Could not parse scorer JSON: %.120s", text)
        return {}
