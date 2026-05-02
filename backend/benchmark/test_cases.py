"""Ten head-to-head benchmark scenarios."""
from __future__ import annotations

from typing import TypedDict


class BenchmarkCase(TypedDict):
    id: int
    task: str
    expected_agent: str
    evaluation_criteria: list[str]


BENCHMARK_CASES: list[BenchmarkCase] = [
    {
        "id": 1,
        "task": "What is the current price and signal for BTCUSDT?",
        "expected_agent": "binance",
        "evaluation_criteria": ["mentions RSI", "gives direction", "structured output"],
    },
    {
        "id": 2,
        "task": "Write a Python function that calculates RSI from a list of closing prices",
        "expected_agent": "code",
        "evaluation_criteria": ["working RSI formula", "handles edge cases", "includes example"],
    },
    {
        "id": 3,
        "task": "Score and rank these tasks: 1) Fix auth bug blocking prod 2) Add dark mode 3) Exchange API reconnect logic",
        "expected_agent": "code",
        "evaluation_criteria": ["all 3 tasks scored", "clear ranking", "reasoning provided"],
    },
    {
        "id": 4,
        "task": "What decisions were made in this session?",
        "expected_agent": "rag",
        "evaluation_criteria": ["uses memory", "accurate recall", "honest if nothing stored"],
    },
    {
        "id": 5,
        "task": "Compare Kore.ai vs building a custom multi-agent system",
        "expected_agent": "research",
        "evaluation_criteria": ["mentions cost/time", "gives recommendation", "structured"],
    },
    {
        "id": 6,
        "task": "Review this code for bugs: def divide(a, b): return a/b",
        "expected_agent": "code",
        "evaluation_criteria": ["catches division by zero", "suggests fix", "explains risk"],
    },
    {
        "id": 7,
        "task": "What is the highest priority task for an AI-native startup right now?",
        "expected_agent": "research",
        "evaluation_criteria": ["uses priority framework", "Binance mentioned", "actionable"],
    },
    {
        "id": 8,
        "task": "Explain what an FDE (Forward Deployed Engineer) does",
        "expected_agent": "research",
        "evaluation_criteria": ["accurate definition", "concrete examples", "concise"],
    },
    {
        "id": 9,
        "task": "Write a Python class for a rate-limited HTTP client with retry logic",
        "expected_agent": "code",
        "evaluation_criteria": ["rate limiting implemented", "retry with backoff", "production-grade"],
    },
    {
        "id": 10,
        "task": "Search for the latest developments in multi-agent AI systems in 2025",
        "expected_agent": "research",
        "evaluation_criteria": ["recent info", "key players mentioned", "structured summary"],
    },
]
