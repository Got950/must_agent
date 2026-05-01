"""Minimal GitHub REST helper. Optional auth via GITHUB_TOKEN."""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"
TIMEOUT = 10.0
MAX_RETRIES = 3

_REPO_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?/?$"
)


@dataclass
class RepoInfo:
    owner: str
    name: str
    description: str
    stars: int
    language: str
    default_branch: str
    url: str


class GitHubTool:
    def __init__(self, token: str | None = None) -> None:
        self.token = token or os.environ.get("GITHUB_TOKEN")

    @staticmethod
    def parse_repo_url(url: str) -> tuple[str, str]:
        m = _REPO_RE.match(url.strip())
        if not m:
            raise ValueError(f"Not a GitHub URL: {url}")
        return m.group("owner"), m.group("repo")

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "application/vnd.github+json", "User-Agent": "must-agent/2.0"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    async def _get(self, path: str) -> dict[str, Any]:
        url = f"{GITHUB_API}{path}"
        async with httpx.AsyncClient(timeout=TIMEOUT, headers=self._headers()) as client:
            for attempt in range(MAX_RETRIES):
                try:
                    r = await client.get(url)
                    if r.status_code == 200:
                        return r.json()
                    if r.status_code in (403, 429):
                        # Rate-limited — back off.
                        wait = 2 ** attempt
                        logger.warning("GitHub rate-limited, waiting %ss", wait)
                        await _sleep(wait)
                        continue
                    if r.status_code == 404:
                        raise FileNotFoundError(f"GitHub 404: {path}")
                    r.raise_for_status()
                except httpx.RequestError as exc:
                    logger.warning("GitHub request failed (%s/%s): %s", attempt + 1, MAX_RETRIES, exc)
                    if attempt == MAX_RETRIES - 1:
                        raise
                    await _sleep(2 ** attempt)
        raise RuntimeError(f"GitHub request exhausted retries: {path}")

    async def repo_info(self, url: str) -> RepoInfo:
        owner, repo = self.parse_repo_url(url)
        data = await self._get(f"/repos/{owner}/{repo}")
        return RepoInfo(
            owner=owner,
            name=repo,
            description=str(data.get("description") or ""),
            stars=int(data.get("stargazers_count") or 0),
            language=str(data.get("language") or ""),
            default_branch=str(data.get("default_branch") or "main"),
            url=str(data.get("html_url") or url),
        )


async def _sleep(seconds: float) -> None:
    import asyncio

    await asyncio.sleep(seconds)
