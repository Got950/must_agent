"""RAG agent. Ingests folders or GitHub repos into a Chroma collection,
answers questions strictly grounded in retrieved chunks.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.memory import CHROMA_PATH, RAG_COLLECTION_NAME, Memory
from ..core.openai_client import OpenAIClient

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

RAG_SYSTEM_PROMPT = """You are the memory and context agent. Surface relevant information from past
interactions and stored documents.

Stored memories (authoritative when non-empty):
{memories}

Retrieved document chunks (may be empty):
{chunks}

Rules:
- If the Stored memories block contains any substantive lines (not "(none)" only), you MUST ground
  your answer in them. For "last coding task" style questions, prefer the most recent task-like line
  that mentions code or implementation.
- Cite document facts as (file/path) from the chunks block when using chunks.
- Say exactly: No relevant memories found for this query. — ONLY when both memories and chunks
  are empty or useless for the question.
- Never hallucinate facts. Never use bracket placeholders like [insert ...]."""

SUPPORTED_EXTENSIONS = {
    ".py", ".md", ".txt", ".json", ".yaml", ".yml",
    ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".html", ".css",
}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".idea", ".vscode"}
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MAX_FILE_BYTES = 1_000_000


@dataclass
class IngestReport:
    files_processed: int
    chunks_stored: int
    skipped: int
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_processed": self.files_processed,
            "chunks_stored": self.chunks_stored,
            "skipped": self.skipped,
            "errors": self.errors,
        }


class RAGAgent:
    name = "rag"
    icon = "◈"

    def __init__(self, client: OpenAIClient | None = None) -> None:
        self._client = client
        self._client_error: str | None = None
        if client is None:
            try:
                self._client = OpenAIClient(model=MODEL)
            except Exception as exc:  # noqa: BLE001
                self._client_error = str(exc)
        self._collection = self._open_collection()
        self._encoder = self._load_encoder()

    @staticmethod
    def _open_collection() -> Any:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(
            path=str(CHROMA_PATH),
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )
        return client.get_or_create_collection(
            name=RAG_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _load_encoder() -> Any:
        try:
            import tiktoken

            return tiktoken.get_encoding("cl100k_base")
        except Exception as exc:  # noqa: BLE001
            logger.warning("tiktoken unavailable, falling back to char-based chunking: %s", exc)
            return None

    async def execute(
        self,
        task: str,
        memories: list[Memory] | None = None,
    ) -> str:
        result = await self.query(task, memories=memories or [])
        return result["answer"]

    async def ingest_folder(self, path: str) -> IngestReport:
        root = Path(path).resolve()
        if not root.exists():
            return IngestReport(0, 0, 0, [f"Path not found: {path}"])

        files_processed = 0
        chunks_stored = 0
        skipped = 0
        errors: list[str] = []

        for file_path in self._walk(root):
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                skipped += 1
                continue
            try:
                if file_path.stat().st_size > MAX_FILE_BYTES:
                    skipped += 1
                    continue
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                errors.append(f"{file_path}: {exc}")
                continue

            chunks = self._chunk_text(text)
            if not chunks:
                continue

            ids = [str(uuid.uuid4()) for _ in chunks]
            metadatas = [
                {
                    "file": str(file_path.relative_to(root)).replace("\\", "/"),
                    "chunk_index": i,
                    "source_root": str(root),
                }
                for i in range(len(chunks))
            ]
            try:
                self._collection.add(ids=ids, documents=chunks, metadatas=metadatas)
                chunks_stored += len(chunks)
                files_processed += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{file_path}: {exc}")

        return IngestReport(files_processed, chunks_stored, skipped, errors)

    async def ingest_github(self, repo_url: str, branch: str = "main") -> IngestReport:
        try:
            from git import Repo  # type: ignore[import-untyped]
        except Exception as exc:  # noqa: BLE001
            return IngestReport(0, 0, 0, [f"GitPython not installed: {exc}"])

        repo_name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
        target = Path(tempfile.gettempdir()) / f"must_rag_{repo_name}_{uuid.uuid4().hex[:6]}"
        try:
            Repo.clone_from(repo_url, str(target), branch=branch, depth=1)
        except Exception as exc:  # noqa: BLE001
            return IngestReport(0, 0, 0, [f"Clone failed: {exc}"])

        try:
            return await self.ingest_folder(str(target))
        finally:
            shutil.rmtree(target, ignore_errors=True)

    async def query(
        self,
        question: str,
        n_results: int = 5,
        memories: list[Memory] | None = None,
    ) -> dict[str, Any]:
        chunks_used: list[dict[str, Any]] = []
        try:
            res = self._collection.query(
                query_texts=[question],
                n_results=max(1, int(n_results)),
            )
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            for i, _ in enumerate(ids):
                meta = metas[i] if i < len(metas) else {}
                chunks_used.append(
                    {
                        "file": str(meta.get("file", "")),
                        "chunk_preview": (docs[i] if i < len(docs) else "")[:280],
                        "full_chunk": docs[i] if i < len(docs) else "",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAG retrieval failed: %s", exc)

        chunks_block = (
            "\n\n".join(
                f"[{c['file']}]\n{c['full_chunk']}" for c in chunks_used
            )
            or "(no document chunks retrieved)"
        )
        memory_block = _format_memories(memories or [])

        if self._client is None:
            answer = (
                "[RAG LLM disabled — set OPENAI_API_KEY] "
                + (f"Retrieved {len(chunks_used)} document chunk(s); see sources below."
                   if chunks_used else "No memories or chunks matched.")
            )
        else:
            try:
                resp = await self._client.generate(
                    system=RAG_SYSTEM_PROMPT.format(memories=memory_block, chunks=chunks_block),
                    user=question,
                    max_tokens=900,
                )
                answer = resp.text.strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning("RAG LLM call failed: %s", exc)
                answer = (
                    "I couldn't reach the language model just now. "
                    "Retrieved chunks are still available below. "
                    f"(error: {exc})"
                )

        return {
            "answer": answer or "No relevant memories found for this query.",
            "sources": [
                {"file": c["file"], "chunk_preview": c["chunk_preview"]} for c in chunks_used
            ],
            "chunks_used": len(chunks_used),
        }

    def _chunk_text(self, text: str) -> list[str]:
        text = (text or "").strip()
        if not text:
            return []
        if self._encoder is None:
            return self._chunk_by_chars(text)
        try:
            tokens = self._encoder.encode(text)
        except Exception:  # noqa: BLE001
            return self._chunk_by_chars(text)
        chunks: list[str] = []
        step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
        for start in range(0, len(tokens), step):
            piece = tokens[start : start + CHUNK_SIZE]
            if not piece:
                break
            try:
                chunks.append(self._encoder.decode(piece))
            except Exception:  # noqa: BLE001
                continue
            if start + CHUNK_SIZE >= len(tokens):
                break
        return chunks

    @staticmethod
    def _chunk_by_chars(text: str) -> list[str]:
        size = CHUNK_SIZE * 4  # rough token→char approximation
        overlap = CHUNK_OVERLAP * 4
        out: list[str] = []
        i = 0
        step = max(1, size - overlap)
        while i < len(text):
            out.append(text[i : i + size])
            if i + size >= len(text):
                break
            i += step
        return out

    @staticmethod
    def _walk(root: Path) -> list[Path]:
        results: list[Path] = []
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            results.append(p)
        return results


def _format_memories(mems: list[Memory]) -> str:
    if not mems:
        return "(none)"
    return "\n".join(
        f"- [{m.type} · {m.agent}] {m.content[:240]}" for m in mems[:8]
    )

