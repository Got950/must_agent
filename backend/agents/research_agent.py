"""Research agent: web search + competitive analysis."""
from __future__ import annotations

import logging
from typing import Any

from ..core.memory import Memory
from ..core.openai_client import OpenAIClient

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

RESEARCH_SYSTEM_PROMPT = """You are a sharp research analyst. Find signal in noise.
Lead with the most important finding. Use clear structure (short sections, bullets).
Be concise — no filler. Give actionable conclusions.
Cite key facts inline where relevant.
Previous context (may be empty):
{memories}"""

COMPARE_SYSTEM_PROMPT = """Produce a structured side-by-side comparison.
Use this format:

## TL;DR
One sentence verdict.

## Comparison
| Dimension | A | B |
|---|---|---|

## Recommendation
1–2 sentences."""


class ResearchAgent:
    name = "research"
    icon = "◎"

    def __init__(self, client: OpenAIClient | None = None) -> None:
        self._client = client
        self._client_error: str | None = None
        if client is None:
            try:
                self._client = OpenAIClient(model=MODEL)
            except Exception as exc:  # noqa: BLE001
                self._client_error = str(exc)

    async def execute(self, task: str, memories: list[Memory] | None = None) -> str:
        if self._client is None:
            return f"[research agent disabled — set OPENAI_API_KEY ({self._client_error})]"
        return await self._call(
            RESEARCH_SYSTEM_PROMPT.format(memories=_format_memories(memories or [])),
            task,
            try_websearch=True,
        )

    async def search(self, query: str) -> dict[str, Any]:
        if self._client is None:
            return {
                "query": query,
                "answer": f"[research agent disabled — set OPENAI_API_KEY ({self._client_error})]",
            }
        text = await self._call(
            RESEARCH_SYSTEM_PROMPT.format(memories="(none)"),
            query,
            try_websearch=True,
        )
        return {"query": query, "answer": text}

    async def compare(self, topic_a: str, topic_b: str) -> str:
        if self._client is None:
            return f"[research agent disabled — set OPENAI_API_KEY ({self._client_error})]"
        prompt = f"Compare:\nA) {topic_a}\nB) {topic_b}"
        return await self._call(COMPARE_SYSTEM_PROMPT, prompt, try_websearch=False)

    async def _call(self, system: str, user: str, *, try_websearch: bool) -> str:
        kwargs: dict[str, Any] = {
            "system": system,
            "user": user,
            "max_tokens": 1200,
        }
        if try_websearch:
            logger.info("OpenAI provider active: built-in web_search tool not wired; running plain completion.")
        resp = await self._client.generate(**kwargs)
        return resp.text.strip()


def _format_memories(mems: list[Memory]) -> str:
    if not mems:
        return "(none)"
    return "\n".join(f"- [{m.type}] {m.content[:200]}" for m in mems[:5])
