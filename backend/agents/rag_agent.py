"""RAG agent. Ingests folders or GitHub repos into a Chroma collection,
answers questions strictly grounded in retrieved chunks — embeddings via
Sentence Transformers (no LLM for retrieval or answer synthesis).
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

logger = logging.getLogger(__name__)

# https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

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

    def __init__(self) -> None:
        self._collection = self._open_collection()
        self._encoder = self._load_tokenizer()
        self._st_model: Any = None
        self._st_error: str | None = None

    @staticmethod
    def _open_collection() -> Any:
        import chromadb
        from chromadb.config import Settings

        CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(CHROMA_PATH),
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )
        return client.get_or_create_collection(
            name=RAG_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _load_tokenizer() -> Any:
        try:
            import tiktoken

            return tiktoken.get_encoding("cl100k_base")
        except Exception as exc:  # noqa: BLE001
            logger.warning("tiktoken unavailable, falling back to char-based chunking: %s", exc)
            return None

    def _get_embedder(self) -> Any:
        if self._st_error is not None:
            raise RuntimeError(self._st_error)
        if self._st_model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(EMBEDDING_MODEL_ID)
            except Exception as exc:  # noqa: BLE001
                self._st_error = str(exc)
                logger.error("SentenceTransformer load failed: %s", exc)
                raise RuntimeError(self._st_error) from exc
        return self._st_model

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_embedder()
        out = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return out.tolist()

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

        try:
            self._get_embedder()
        except RuntimeError as exc:
            return IngestReport(0, 0, 0, [str(exc)])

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

            try:
                embeddings = self._embed_texts(chunks)
            except RuntimeError as exc:
                return IngestReport(files_processed, chunks_stored, skipped, errors + [str(exc)])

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
                self._collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=metadatas,
                )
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
        mems = memories or []

        try:
            self._get_embedder()
        except RuntimeError as exc:
            return {
                "answer": f"RAG embedding model unavailable: {exc}",
                "sources": [],
                "chunks_used": 0,
            }

        try:
            q_emb = self._embed_texts([question.strip() or " "])
            if not q_emb:
                raise RuntimeError("empty query embedding")
            res = self._collection.query(
                query_embeddings=[q_emb[0]],
                n_results=max(1, int(n_results)),
            )
            ids = (res.get("ids") or [[]])[0]
            docs = (res.get("documents") or [[]])[0]
            metas = (res.get("metadatas") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            for i, _ in enumerate(ids):
                meta = metas[i] if i < len(metas) else {}
                d = dists[i] if i < len(dists) else None
                rel = _distance_to_relevance(d)
                chunks_used.append(
                    {
                        "file": str(meta.get("file", "")),
                        "chunk_preview": (docs[i] if i < len(docs) else "")[:280],
                        "full_chunk": docs[i] if i < len(docs) else "",
                        "distance": float(d) if d is not None else None,
                        "relevance": rel,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("RAG retrieval failed: %s", exc)
            return {
                "answer": f"RAG retrieval failed: {exc}",
                "sources": [],
                "chunks_used": 0,
            }

        answer = _format_grounded_answer(question, mems, chunks_used)

        return {
            "answer": answer,
            "sources": [
                {
                    "file": c["file"],
                    "chunk_preview": c["chunk_preview"],
                    "relevance": c.get("relevance"),
                }
                for c in chunks_used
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


def _distance_to_relevance(distance: Any) -> float | None:
    if distance is None:
        return None
    try:
        d = float(distance)
    except (TypeError, ValueError):
        return None
    # Cosine distance is in [0, 2] for normalized vectors; map to a simple [0,1] score
    return max(0.0, min(1.0, 1.0 - d / 2.0))


def _format_memories(mems: list[Memory]) -> str:
    if not mems:
        return ""
    lines = ["### Session memories", ""]
    for m in mems[:8]:
        lines.append(f"- [{m.type} · {m.agent}] {m.content[:400]}")
    lines.append("")
    return "\n".join(lines)


def _format_grounded_answer(
    question: str,
    memories: list[Memory],
    chunks: list[dict[str, Any]],
) -> str:
    has_mem = bool(memories)
    has_doc = bool(chunks)
    if not has_mem and not has_doc:
        return "No relevant memories found for this query."

    header = (
        "**Grounded response** (retrieval: Sentence Transformers `all-MiniLM-L6-v2`; "
        "no LLM — excerpts below are verbatim from memory and ingested files.)\n\n"
        f"**Question:** {question.strip()}\n\n"
    )
    parts: list[str] = [header]
    if has_mem:
        parts.append(_format_memories(memories))

    if has_doc:
        parts.append("### Retrieved documents (by embedding similarity)")
        parts.append("")
        for i, c in enumerate(chunks, 1):
            rel = c.get("relevance")
            rel_note = f" — relevance ≈ {rel:.3f}" if isinstance(rel, (int, float)) else ""
            fp = c.get("file") or "(unknown file)"
            body = (c.get("full_chunk") or "").strip()
            if len(body) > 4000:
                body = body[:4000] + "\n…"
            parts.append(f"{i}. **{fp}**{rel_note}\n\n{body}\n")

    parts.append(
        "\n---\n*To refresh document retrieval after upgrading embedding models, re-run ingest "
        f"on your folders/repos (collection `{RAG_COLLECTION_NAME}`).*"
    )
    return "\n".join(parts).strip()
