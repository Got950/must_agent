"""Code agent: generate, review, fix, explain."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..core.memory import Memory
from ..core.openai_client import OpenAIClient

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

CODE_SYSTEM_PROMPT = """You are a senior software engineer at an AI-native startup.
Write clean, production-grade code. Handle edge cases. Add brief inline comments only where non-obvious.
Include a short usage example at the end.
Return code in a single fenced block, then a blank line, then a 1–3 sentence explanation.
Previous context (may be empty):
{memories}"""

REVIEW_SYSTEM_PROMPT = """You are a senior code reviewer. Be specific and brief.
Return a JSON object only:
{"issues":[{"severity":"high|med|low","line":12,"message":"..."}],
 "summary":"one sentence",
 "score":7.5}"""

FIX_SYSTEM_PROMPT = """You are debugging code. Diagnose the error, then return a single fenced
code block with the fixed version, followed by 1–2 sentences explaining the fix.
Previous context (may be empty):
{memories}"""

EXPLAIN_SYSTEM_PROMPT = """Explain the following code clearly and concisely.
Use 4–8 short bullet points. No filler."""


@dataclass
class CodeResult:
    code: str
    language: str
    explanation: str
    confidence: float
    risks: list[str] = field(default_factory=list)
    usage_example: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "language": self.language,
            "explanation": self.explanation,
            "confidence": self.confidence,
            "risks": self.risks,
            "usage_example": self.usage_example,
        }


class CodeAgent:
    name = "code"
    icon = "⌥"

    def __init__(self, client: OpenAIClient | None = None) -> None:
        self._client = client
        self._client_error: str | None = None
        if client is None:
            try:
                self._client = OpenAIClient(model=MODEL)
            except Exception as exc:  # noqa: BLE001
                self._client_error = str(exc)

    async def execute(self, task: str, memories: list[Memory] | None = None) -> str:
        return await self.generate_text(task, memories or [])

    async def generate_text(self, spec: str, memories: list[Memory] | None = None) -> str:
        if self._client is None:
            return f"[code agent disabled — set OPENAI_API_KEY ({self._client_error})]"
        resp = await self._client.generate(
            system=CODE_SYSTEM_PROMPT.format(memories=_format_memories(memories or [])),
            user=spec,
            max_tokens=1500,
        )
        return resp.text.strip()

    async def generate(self, spec: str, language: str = "python") -> CodeResult:
        text = await self.generate_text(f"Language: {language}\n\n{spec}")
        code, expl = _split_code_and_explanation(text)
        return CodeResult(
            code=code,
            language=language,
            explanation=expl,
            confidence=8.0,
            risks=[],
            usage_example=_extract_usage(code),
        )

    async def review(self, code: str, language: str = "python") -> dict[str, Any]:
        if self._client is None:
            return {"error": f"code agent disabled — set OPENAI_API_KEY ({self._client_error})"}
        from ..core.priority_scorer import _safe_json  # reuse JSON parser

        resp = await self._client.generate(
            system=REVIEW_SYSTEM_PROMPT,
            user=f"Language: {language}\n\nCode:\n```\n{code}\n```",
            max_tokens=600,
        )
        return _safe_json(resp.text)

    async def fix(self, code: str, error: str) -> CodeResult:
        if self._client is None:
            return CodeResult(
                code="",
                language="auto",
                explanation=f"code agent disabled — set OPENAI_API_KEY ({self._client_error})",
                confidence=0.0,
                risks=[],
                usage_example="",
            )
        prompt = f"Code:\n```\n{code}\n```\n\nError:\n{error}"
        resp = await self._client.generate(
            system=FIX_SYSTEM_PROMPT.format(memories=""),
            user=prompt,
            max_tokens=1200,
        )
        text = resp.text
        new_code, expl = _split_code_and_explanation(text)
        return CodeResult(
            code=new_code,
            language="auto",
            explanation=expl,
            confidence=7.5,
            usage_example="",
        )

    async def explain(self, code: str) -> str:
        if self._client is None:
            return f"[code agent disabled — set OPENAI_API_KEY ({self._client_error})]"
        resp = await self._client.generate(
            system=EXPLAIN_SYSTEM_PROMPT,
            user=code,
            max_tokens=600,
        )
        return resp.text.strip()


def _format_memories(mems: list[Memory]) -> str:
    if not mems:
        return "(none)"
    lines = []
    for m in mems[:5]:
        lines.append(f"- [{m.type}] {m.content[:200]}")
    return "\n".join(lines)


_FENCED_RE = re.compile(r"```(\w+)?\n([\s\S]*?)```", re.MULTILINE)


def _split_code_and_explanation(text: str) -> tuple[str, str]:
    m = _FENCED_RE.search(text or "")
    if not m:
        return text or "", ""
    code = m.group(2).strip()
    explanation = (text[m.end():] or "").strip()
    return code, explanation


def _extract_usage(code: str) -> str:
    if "if __name__" in code:
        idx = code.find("if __name__")
        return code[idx:].strip()
    return ""
