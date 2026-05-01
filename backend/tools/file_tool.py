"""Filesystem helpers with path-traversal guards.

All read/write operations are sandboxed under a configurable root.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_ROOT = Path.cwd()
MAX_READ_BYTES = 2 * 1024 * 1024  # 2 MB


@dataclass
class FileInfo:
    path: str
    size_bytes: int
    is_dir: bool
    extension: str


class FileTool:
    """Safe file operations confined to a root directory."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root).resolve() if root else DEFAULT_ROOT.resolve()

    def _safe(self, rel: str | Path) -> Path:
        candidate = (self.root / rel).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise PermissionError(f"Path escapes root: {rel}") from exc
        return candidate

    def read_text(self, rel: str | Path, *, max_bytes: int = MAX_READ_BYTES) -> str:
        p = self._safe(rel)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Not a file: {rel}")
        size = p.stat().st_size
        if size > max_bytes:
            raise ValueError(f"File too large ({size} > {max_bytes} bytes)")
        return p.read_text(encoding="utf-8", errors="replace")

    def write_text(self, rel: str | Path, content: str) -> int:
        p = self._safe(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p.write_text(content, encoding="utf-8")

    def list_dir(self, rel: str | Path = ".") -> list[FileInfo]:
        p = self._safe(rel)
        if not p.exists() or not p.is_dir():
            raise NotADirectoryError(f"Not a directory: {rel}")
        out: list[FileInfo] = []
        for child in sorted(p.iterdir(), key=lambda c: (c.is_file(), c.name.lower())):
            try:
                stat = child.stat()
            except OSError:
                continue
            out.append(
                FileInfo(
                    path=str(child.relative_to(self.root)).replace("\\", "/"),
                    size_bytes=stat.st_size,
                    is_dir=child.is_dir(),
                    extension=child.suffix.lower(),
                )
            )
        return out

    def exists(self, rel: str | Path) -> bool:
        try:
            return self._safe(rel).exists()
        except PermissionError:
            return False
