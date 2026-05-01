"""Self-critique loop. Score the agent's output, rewrite if it falls short."""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from .openai_client import OpenAIClient

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

CRITIC_SYSTEM_PROMPT = """You are a brutal quality reviewer. Score this AI output and return ONLY valid JSON:
{"accuracy":8.2,"completeness":7.5,"clarity":8.8,"overall":8.1,
 "feedback":"One sentence: the most important improvement needed.",
 "rewrite_needed":false}

overall < 7.0 means rewrite_needed must be true.
Score honestly. Do not be encouraging. Be precise.
Output JSON only — no surrounding text or code fences."""

REWRITER_SYSTEM_PROMPT = """You rewrite AI responses to address specific critic feedback.
Be direct. Improve the weak points. Do not add fluff. Do not apologise.
Return only the improved response — no preamble, no commentary."""


@dataclass
class CritiqueResult:
    accuracy: float
    completeness: float
    clarity: float
    overall: float
    feedback: str
    rewrite_needed: bool
    final_output: str
    was_rewritten: bool
    rewrite_attempts: int
    latency_ms: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "completeness": self.completeness,
            "clarity": self.clarity,
            "overall": self.overall,
            "feedback": self.feedback,
            "rewrite_needed": self.rewrite_needed,
            "final_output": self.final_output,
            "was_rewritten": self.was_rewritten,
            "rewrite_attempts": self.rewrite_attempts,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }


class SelfCritic:
    REWRITE_THRESHOLD: float = 7.0
    MAX_REWRITES: int = 2

    def __init__(self, client: OpenAIClient | None = None) -> None:
        self._client = client
        self._client_error: str | None = None
        if client is None:
            try:
                self._client = OpenAIClient(model=MODEL)
            except Exception as exc:  # noqa: BLE001
                self._client_error = str(exc)
                logger.warning("OpenAI client init failed: %s", exc)

    async def critique_and_fix(self, task: str, output: str) -> CritiqueResult:
        started = time.perf_counter()
        attempts = 0
        current = output
        latest: dict[str, Any] = {}
        was_rewritten = False
        last_error: str | None = None

        if self._client is None:
            return CritiqueResult(
                accuracy=7.0, completeness=7.0, clarity=7.0, overall=7.0,
                feedback=f"Critic disabled: {self._client_error or 'no API key'}",
                rewrite_needed=False, final_output=current,
                was_rewritten=False, rewrite_attempts=0,
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=self._client_error,
            )

        while attempts <= self.MAX_REWRITES:
            try:
                latest = await self._critique(task, current)
                if not latest:
                    latest = {
                        "accuracy": 7.0,
                        "completeness": 7.0,
                        "clarity": 7.0,
                        "overall": 7.0,
                        "feedback": "Critic returned empty or unparseable JSON — neutral 7.0.",
                        "rewrite_needed": False,
                    }
            except Exception as exc:  # noqa: BLE001
                logger.warning("Critic LLM call failed: %s", exc)
                last_error = str(exc)
                latest = {
                    "accuracy": 7.0,
                    "completeness": 7.0,
                    "clarity": 7.0,
                    "overall": 7.0,
                    "feedback": f"Critic unavailable: {str(exc)}",
                    "rewrite_needed": False,
                }
                break

            overall = float(latest.get("overall", 7.0))
            if overall >= self.REWRITE_THRESHOLD or attempts >= self.MAX_REWRITES:
                break

            try:
                current = await self._rewrite(task, current, str(latest.get("feedback", "")))
                was_rewritten = True
                attempts += 1
            except Exception as exc:  # noqa: BLE001
                logger.exception("Rewriter LLM call failed")
                last_error = str(exc)
                break

        return CritiqueResult(
            accuracy=float(latest.get("accuracy", 7.0)),
            completeness=float(latest.get("completeness", 7.0)),
            clarity=float(latest.get("clarity", 7.0)),
            overall=float(latest.get("overall", 7.0)),
            feedback=str(latest.get("feedback", "")),
            rewrite_needed=bool(latest.get("rewrite_needed", False)),
            final_output=current,
            was_rewritten=was_rewritten,
            rewrite_attempts=attempts,
            latency_ms=int((time.perf_counter() - started) * 1000),
            error=last_error,
        )

    async def _critique(self, task: str, output: str) -> dict[str, Any]:
        user_msg = f"TASK:\n{task}\n\nAI OUTPUT:\n{output}\n\nReturn JSON only."
        resp = await self._client.generate(
            system=CRITIC_SYSTEM_PROMPT,
            user=user_msg,
            max_tokens=400,
        )
        text = resp.text
        return _safe_json(text)

    async def _rewrite(self, task: str, output: str, feedback: str) -> str:
        user_msg = (
            f"Task:\n{task}\n\n"
            f"Critic feedback:\n{feedback}\n\n"
            f"Original response:\n{output}\n\n"
            "Rewrite the response. Output only the new response."
        )
        resp = await self._client.generate(
            system=REWRITER_SYSTEM_PROMPT,
            user=user_msg,
            max_tokens=1500,
        )
        return resp.text.strip() or output


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _safe_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    if text and text[0] != "{":
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        logger.warning("Could not parse critic JSON: %.120s", text)
        return {}
