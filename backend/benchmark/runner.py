"""Head-to-head benchmark runner.

For each test case we run:
  1. The full MUST Agent pipeline (orchestrator).
  2. A raw OpenAI chat call — no system prompt, no memory, no critique.

Both outputs are scored by the judge model (OpenAI) using the evaluation criteria.
The runner returns a structured report including routing accuracy and average scores.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..core.orchestrator import Orchestrator
from ..core.openai_client import OpenAIClient
from .test_cases import BENCHMARK_CASES, BenchmarkCase

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

JUDGE_SYSTEM_PROMPT = """You are an objective grading judge. You will read a task,
a candidate AI response, and a list of evaluation criteria. Score the response 0–10
based ONLY on how well it satisfies the criteria. Return ONLY a single number
(possibly with one decimal). No commentary."""


@dataclass
class BenchmarkResult:
    case_id: int
    task: str
    expected_agent: str
    actual_agent: str
    agent_correct: bool
    must_agent_response: str
    raw_claude_response: str
    must_agent_score: float
    raw_claude_score: float
    must_agent_latency_ms: int
    raw_claude_latency_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "task": self.task,
            "expected_agent": self.expected_agent,
            "actual_agent": self.actual_agent,
            "agent_correct": self.agent_correct,
            "must_agent_response": self.must_agent_response,
            "raw_claude_response": self.raw_claude_response,
            "must_agent_score": self.must_agent_score,
            "raw_claude_score": self.raw_claude_score,
            "must_agent_latency_ms": self.must_agent_latency_ms,
            "raw_claude_latency_ms": self.raw_claude_latency_ms,
        }


@dataclass
class BenchmarkReport:
    results: list[BenchmarkResult] = field(default_factory=list)
    must_agent_avg_score: float = 0.0
    raw_claude_avg_score: float = 0.0
    routing_accuracy: float = 0.0
    latency_advantage_ms: int = 0
    overall_winner: str = "tie"
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [r.to_dict() for r in self.results],
            "must_agent_avg_score": self.must_agent_avg_score,
            "raw_claude_avg_score": self.raw_claude_avg_score,
            "routing_accuracy": self.routing_accuracy,
            "latency_advantage_ms": self.latency_advantage_ms,
            "overall_winner": self.overall_winner,
            "summary": self.summary,
        }


class BenchmarkRunner:
    def __init__(
        self,
        orchestrator: Orchestrator | None = None,
        client: OpenAIClient | None = None,
    ) -> None:
        self.orchestrator = orchestrator or Orchestrator()
        self._client = client
        if client is None:
            try:
                self._client = OpenAIClient(model=MODEL)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Benchmark client init failed: %s", exc)
                self._client = None

    async def run(
        self,
        cases: list[BenchmarkCase] | None = None,
        limit: int | None = None,
    ) -> BenchmarkReport:
        cases = list(cases or BENCHMARK_CASES)
        if limit:
            cases = cases[: int(limit)]

        results: list[BenchmarkResult] = []
        for case in cases:
            try:
                results.append(await self._run_case(case))
            except Exception as exc:  # noqa: BLE001
                logger.exception("Case %s failed", case["id"])
                results.append(
                    BenchmarkResult(
                        case_id=case["id"],
                        task=case["task"],
                        expected_agent=case["expected_agent"],
                        actual_agent="error",
                        agent_correct=False,
                        must_agent_response=f"[error: {exc}]",
                        raw_claude_response="",
                        must_agent_score=0.0,
                        raw_claude_score=0.0,
                        must_agent_latency_ms=0,
                        raw_claude_latency_ms=0,
                    )
                )

        return self._aggregate(results)

    async def _run_case(self, case: BenchmarkCase) -> BenchmarkResult:
        must_task = self.orchestrator.run(case["task"])
        raw_task = self._run_raw_openai(case["task"])
        must_result, (raw_text, raw_latency) = await asyncio.gather(must_task, raw_task)

        must_score, raw_score = await asyncio.gather(
            self._score_response(case["task"], must_result.output, case["evaluation_criteria"]),
            self._score_response(case["task"], raw_text, case["evaluation_criteria"]),
        )

        return BenchmarkResult(
            case_id=case["id"],
            task=case["task"],
            expected_agent=case["expected_agent"],
            actual_agent=must_result.agent_used,
            agent_correct=must_result.agent_used == case["expected_agent"],
            must_agent_response=must_result.output,
            raw_claude_response=raw_text,
            must_agent_score=must_score,
            raw_claude_score=raw_score,
            must_agent_latency_ms=must_result.latency_ms,
            raw_claude_latency_ms=raw_latency,
        )

    async def _run_raw_openai(self, task: str) -> tuple[str, int]:
        started = time.perf_counter()
        if self._client is None:
            return "[raw model disabled — set OPENAI_API_KEY]", 0
        try:
            resp = await self._client.generate(
                system="You are a helpful assistant.",
                user=task,
                max_tokens=1000,
            )
            text = resp.text.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Raw OpenAI call failed: %s", exc)
            text = f"[raw OpenAI error: {exc}]"
        return text, int((time.perf_counter() - started) * 1000)

    async def _score_response(self, task: str, response: str, criteria: list[str]) -> float:
        if self._client is None:
            return 0.0
        criteria_block = "\n".join(f"- {c}" for c in criteria)
        prompt = (
            f"TASK:\n{task}\n\n"
            f"CRITERIA:\n{criteria_block}\n\n"
            f"RESPONSE:\n{response}\n\n"
            "Return only a number 0–10."
        )
        try:
            resp = await self._client.generate(
                system=JUDGE_SYSTEM_PROMPT,
                user=prompt,
                max_tokens=10,
            )
            text = resp.text.strip()
            match = re.search(r"\d+(?:\.\d+)?", text)
            if not match:
                return 5.0
            try:
                val = float(match.group())
            except ValueError:
                return 5.0
            return max(0.0, min(10.0, val))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Judge call failed: %s", exc)
            return 5.0

    @staticmethod
    def _aggregate(results: list[BenchmarkResult]) -> BenchmarkReport:
        if not results:
            return BenchmarkReport(summary="No results.")
        n = len(results)
        must_avg = sum(r.must_agent_score for r in results) / n
        raw_avg = sum(r.raw_claude_score for r in results) / n
        routing_acc = sum(1 for r in results if r.agent_correct) / n
        latency_adv = int(
            sum(r.raw_claude_latency_ms - r.must_agent_latency_ms for r in results) / n
        )
        if must_avg - raw_avg > 0.25:
            winner = "must_agent"
        elif raw_avg - must_avg > 0.25:
            winner = "raw_claude"
        else:
            winner = "tie"
        summary = (
            f"MUST Agent avg {must_avg:.2f}/10, raw OpenAI avg {raw_avg:.2f}/10. "
            f"Routing accuracy {routing_acc * 100:.0f}%. Winner: {winner}. "
            f"(Pipeline overhead: {-latency_adv} ms/avg.)"
        )
        return BenchmarkReport(
            results=results,
            must_agent_avg_score=round(must_avg, 2),
            raw_claude_avg_score=round(raw_avg, 2),
            routing_accuracy=round(routing_acc, 3),
            latency_advantage_ms=latency_adv,
            overall_winner=winner,
            summary=summary,
        )

