"""Binance public market-data client (no auth required)."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

BINANCE_BASE = "https://api.binance.com/api/v3"
TIMEOUT = 10.0
MAX_RETRIES = 3


@dataclass
class Ticker:
    symbol: str
    price: float
    change_pct_24h: float
    volume_24h: float


class BinanceTool:
    async def klines(
        self, symbol: str = "BTCUSDT", interval: str = "1h", limit: int = 100
    ) -> list[list[Any]]:
        return await self._get(
            "/klines",
            {"symbol": symbol.upper(), "interval": interval, "limit": int(limit)},
        )

    async def ticker(self, symbol: str = "BTCUSDT") -> Ticker:
        data = await self._get("/ticker/24hr", {"symbol": symbol.upper()})
        return Ticker(
            symbol=str(data.get("symbol", symbol.upper())),
            price=float(data.get("lastPrice") or 0.0),
            change_pct_24h=float(data.get("priceChangePercent") or 0.0),
            volume_24h=float(data.get("volume") or 0.0),
        )

    async def _get(self, path: str, params: dict[str, Any]) -> Any:
        url = f"{BINANCE_BASE}{path}"
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            for attempt in range(MAX_RETRIES):
                try:
                    r = await client.get(url, params=params)
                    if r.status_code == 200:
                        return r.json()
                    if r.status_code in (418, 429):
                        wait = 2 ** attempt
                        logger.warning("Binance rate-limit, sleeping %ss", wait)
                        await asyncio.sleep(wait)
                        continue
                    r.raise_for_status()
                except httpx.RequestError as exc:
                    logger.warning(
                        "Binance request failed (%s/%s): %s", attempt + 1, MAX_RETRIES, exc
                    )
                    if attempt == MAX_RETRIES - 1:
                        raise
                    await asyncio.sleep(2 ** attempt)
        raise RuntimeError(f"Binance request exhausted retries: {path}")
