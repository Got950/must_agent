"""Binance market signals agent.

Pulls live klines from the public Binance REST API, computes RSI / volume spike /
momentum, and asks Claude for a plain-English read. Falls back to a clearly
labelled mock dataset if the network is unreachable (demo environments, CI).
"""
from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..core.memory import Memory
from ..core.openai_client import OpenAIClient
from ..tools.binance_tool import BinanceTool

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

BINANCE_SYSTEM_PROMPT = """You are an algorithmic trading analyst specialising in crypto market microstructure.
Analyse the supplied indicators and write a tight plain-English read (4–6 sentences max).
Always include: signal direction (BUY / SELL / NEUTRAL), confidence (0–1), RSI value, volume read, and 1h momentum.
Be honest about uncertainty. No hype.
Previous context (may be empty):
{memories}"""

DEFAULT_SYMBOL = "BTCUSDT"


@dataclass
class BinanceAnalysis:
    symbol: str
    interval: str
    last_price: float
    rsi: float
    volume_spike: bool
    volume_ratio: float
    momentum_pct: float
    signal: str  # BUY | SELL | NEUTRAL
    confidence: float
    summary: str
    is_mock: bool = False
    raw_indicators: dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "interval": self.interval,
            "last_price": self.last_price,
            "rsi": self.rsi,
            "volume_spike": self.volume_spike,
            "volume_ratio": self.volume_ratio,
            "momentum_pct": self.momentum_pct,
            "signal": self.signal,
            "confidence": self.confidence,
            "summary": self.summary,
            "is_mock": self.is_mock,
            "raw_indicators": self.raw_indicators,
            "latency_ms": self.latency_ms,
        }


class BinanceAgent:
    name = "binance"
    icon = "⊕"

    def __init__(
        self,
        client: OpenAIClient | None = None,
        tool: BinanceTool | None = None,
    ) -> None:
        self._client = client
        self._client_error: str | None = None
        if client is None:
            try:
                self._client = OpenAIClient(model=MODEL)
            except Exception as exc:  # noqa: BLE001
                self._client_error = str(exc)
        self._tool = tool or BinanceTool()

    async def execute(self, task: str, memories: list[Memory] | None = None) -> str:
        symbol = self._extract_symbol(task)
        analysis = await self.analyze(symbol=symbol, memories=memories or [])
        return self._format(analysis)

    async def analyze(
        self,
        symbol: str = DEFAULT_SYMBOL,
        interval: str = "1h",
        memories: list[Memory] | None = None,
    ) -> BinanceAnalysis:
        started = time.perf_counter()
        is_mock = False
        try:
            klines = await self._tool.klines(symbol=symbol, interval=interval, limit=100)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Binance API unreachable, using mock data: %s", exc)
            klines = _mock_klines()
            is_mock = True

        closes = [float(k[4]) for k in klines]
        volumes = [float(k[5]) for k in klines]
        if len(closes) < 20:
            klines = _mock_klines()
            closes = [float(k[4]) for k in klines]
            volumes = [float(k[5]) for k in klines]
            is_mock = True

        rsi = self._compute_rsi(closes, period=14)
        last_vol = volumes[-1]
        avg_vol_20 = sum(volumes[-21:-1]) / 20 if len(volumes) >= 21 else (sum(volumes) / len(volumes))
        volume_ratio = last_vol / avg_vol_20 if avg_vol_20 else 1.0
        volume_spike = volume_ratio >= 1.5

        prev_close = closes[-2] if len(closes) >= 2 else closes[-1]
        momentum_pct = ((closes[-1] - prev_close) / prev_close * 100) if prev_close else 0.0

        signal, confidence = self._detect_signal(rsi, volume_spike, momentum_pct)

        summary = await self._summarise(
            symbol=symbol,
            interval=interval,
            last_price=closes[-1],
            rsi=rsi,
            volume_spike=volume_spike,
            volume_ratio=volume_ratio,
            momentum_pct=momentum_pct,
            signal=signal,
            confidence=confidence,
            is_mock=is_mock,
            memories=memories or [],
        )

        return BinanceAnalysis(
            symbol=symbol,
            interval=interval,
            last_price=closes[-1],
            rsi=round(rsi, 2),
            volume_spike=volume_spike,
            volume_ratio=round(volume_ratio, 2),
            momentum_pct=round(momentum_pct, 3),
            signal=signal,
            confidence=round(confidence, 2),
            summary=summary,
            is_mock=is_mock,
            raw_indicators={
                "closes_tail": [round(c, 2) for c in closes[-5:]],
                "volumes_tail": [round(v, 2) for v in volumes[-5:]],
                "avg_volume_20": round(avg_vol_20, 2),
            },
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    @staticmethod
    def _compute_rsi(closes: list[float], period: int = 14) -> float:
        if len(closes) < period + 1:
            return 50.0
        gains: list[float] = []
        losses: list[float] = []
        for i in range(1, period + 1):
            diff = closes[i] - closes[i - 1]
            gains.append(max(0.0, diff))
            losses.append(max(0.0, -diff))
        avg_gain = sum(gains) / period
        avg_loss = sum(losses) / period
        for i in range(period + 1, len(closes)):
            diff = closes[i] - closes[i - 1]
            gain = max(0.0, diff)
            loss = max(0.0, -diff)
            avg_gain = (avg_gain * (period - 1) + gain) / period
            avg_loss = (avg_loss * (period - 1) + loss) / period
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _detect_signal(rsi: float, volume_spike: bool, momentum: float) -> tuple[str, float]:
        if rsi <= 30 and momentum > -1.5:
            return "BUY", min(1.0, 0.55 + (0.15 if volume_spike else 0))
        if rsi >= 70 and momentum < 1.5:
            return "SELL", min(1.0, 0.55 + (0.15 if volume_spike else 0))
        if rsi < 45 and momentum > 0.4:
            return "BUY", 0.6 if volume_spike else 0.5
        if rsi > 55 and momentum < -0.4:
            return "SELL", 0.6 if volume_spike else 0.5
        return "NEUTRAL", 0.4

    async def _summarise(
        self,
        *,
        symbol: str,
        interval: str,
        last_price: float,
        rsi: float,
        volume_spike: bool,
        volume_ratio: float,
        momentum_pct: float,
        signal: str,
        confidence: float,
        is_mock: bool,
        memories: list[Memory],
    ) -> str:
        user = (
            f"Symbol: {symbol} ({interval})\n"
            f"Last price: {last_price:.2f}\n"
            f"RSI(14): {rsi:.2f}\n"
            f"Volume ratio (current vs 20-avg): {volume_ratio:.2f} ({'spike' if volume_spike else 'normal'})\n"
            f"1h momentum: {momentum_pct:.2f}%\n"
            f"Computed signal: {signal} (confidence {confidence:.2f})\n"
            + ("Note: live data unavailable — values are demo/mock.\n" if is_mock else "")
            + "Write the analyst note."
        )
        if self._client is None:
            mock_note = " (live API unreachable — values illustrative)" if is_mock else ""
            return (
                f"{symbol} signal: **{signal}** (conf {confidence:.2f}). "
                f"RSI {rsi:.1f}, momentum {momentum_pct:.2f}%, volume "
                f"{'spike' if volume_spike else 'normal'} ({volume_ratio:.2f}×).{mock_note}"
                f" [LLM summary disabled — set OPENAI_API_KEY]"
            )
        try:
            resp = await self._client.generate(
                system=BINANCE_SYSTEM_PROMPT.format(memories=_format_memories(memories)),
                user=user,
                max_tokens=400,
            )
            return resp.text.strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Binance summariser failed: %s", exc)
            mock_note = " (live API unreachable — values illustrative)" if is_mock else ""
            return (
                f"{symbol} signal: **{signal}** (conf {confidence:.2f}). "
                f"RSI {rsi:.1f}, momentum {momentum_pct:.2f}%, volume "
                f"{'spike' if volume_spike else 'normal'} ({volume_ratio:.2f}×).{mock_note}"
            )

    @staticmethod
    def _format(a: BinanceAnalysis) -> str:
        mock = " *(live API unreachable — illustrative values)*" if a.is_mock else ""
        return (
            f"**{a.symbol} · {a.interval}** — Signal: **{a.signal}** "
            f"(confidence {a.confidence:.2f}){mock}\n\n"
            f"- Last price: `{a.last_price:.2f}`\n"
            f"- RSI(14): `{a.rsi:.2f}`\n"
            f"- 1h momentum: `{a.momentum_pct:.2f}%`\n"
            f"- Volume vs 20-avg: `{a.volume_ratio:.2f}×` "
            f"({'spike' if a.volume_spike else 'normal'})\n\n"
            f"{a.summary}"
        )

    @staticmethod
    def _extract_symbol(task: str) -> str:
        # Matches things like BTC, ETH, SOL, BTCUSDT, ETH/USDT.
        m = re.search(r"\b([A-Z]{2,6})(?:[/-]?USDT)?\b", task.upper())
        if not m:
            return DEFAULT_SYMBOL
        base = m.group(1)
        if base.endswith("USDT"):
            return base
        if base in {"BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "AVAX", "DOGE", "MATIC", "LINK"}:
            return base + "USDT"
        return DEFAULT_SYMBOL


def _mock_klines() -> list[list[Any]]:
    """Deterministic-ish mock klines so the demo still tells a coherent story."""
    rng = random.Random(42)
    base = 67_000.0
    out: list[list[Any]] = []
    for _ in range(100):
        o = base
        c = base * (1 + rng.uniform(-0.004, 0.004))
        h = max(o, c) * (1 + rng.uniform(0, 0.002))
        l = min(o, c) * (1 - rng.uniform(0, 0.002))  # noqa: E741
        v = rng.uniform(800, 1800)
        out.append([0, str(o), str(h), str(l), str(c), str(v), 0, "0", 0, "0", "0", "0"])
        base = c
    return out

def _format_memories(mems: list[Memory]) -> str:
    if not mems:
        return "(none)"
    return "\n".join(f"- [{m.type}] {m.content[:200]}" for m in mems[:5])
