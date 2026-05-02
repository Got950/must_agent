"""ChromaDB-backed persistent vector memory.

Memories survive process restarts. Recall is semantic (embedding similarity)
with optional metadata filtering by `type`.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

CHROMA_PATH = Path(__file__).resolve().parents[2] / "data" / "chroma_db"
COLLECTION_NAME = "agent_memory"
# RAG uses sentence-transformers (all-MiniLM-L6-v2) — not Chroma's default embedder
RAG_COLLECTION_NAME = "rag_docs_minilm"

VALID_TYPES = {"task", "result", "decision", "preference", "fact"}


@dataclass
class Memory:
    id: str
    content: str
    type: str
    agent: str
    session_id: str
    timestamp: str
    importance: float
    score: float | None = None  # populated by recall() — distance-derived

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "type": self.type,
            "agent": self.agent,
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "importance": self.importance,
            "score": self.score,
        }


class MemoryStore:
    """Thin wrapper around a ChromaDB persistent collection."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else CHROMA_PATH
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def remember(
        self,
        content: str,
        type: str,
        agent: str,
        session_id: str,
        importance: float = 0.5,
    ) -> str:
        if type not in VALID_TYPES:
            logger.warning("Unknown memory type %s — coercing to 'fact'", type)
            type = "fact"
        mem_id = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        self._collection.add(
            ids=[mem_id],
            documents=[content],
            metadatas=[
                {
                    "type": type,
                    "agent": agent,
                    "session_id": session_id,
                    "timestamp": ts,
                    "importance": float(importance),
                }
            ],
        )
        return mem_id

    def recall(
        self,
        query: str,
        n: int = 5,
        filter_type: str | None = None,
    ) -> list[Memory]:
        if not query.strip():
            return []
        where = {"type": filter_type} if filter_type else None
        try:
            res = self._collection.query(
                query_texts=[query],
                n_results=max(1, int(n)),
                where=where,
            )
        except Exception as exc:  # noqa: BLE001 — chroma surfaces multiple types
            logger.error("Chroma query failed: %s", exc)
            return []
        return self._rows_to_memories(res)

    def recall_recent(self, n: int = 10, agent: str | None = None) -> list[Memory]:
        try:
            res = self._collection.get(
                where={"agent": agent} if agent else None,
                limit=1000,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Chroma get failed: %s", exc)
            return []
        items: list[Memory] = []
        ids = res.get("ids", []) or []
        docs = res.get("documents", []) or []
        metas = res.get("metadatas", []) or []
        for i, mid in enumerate(ids):
            meta = metas[i] if i < len(metas) else {}
            items.append(
                Memory(
                    id=mid,
                    content=docs[i] if i < len(docs) else "",
                    type=str(meta.get("type", "fact")),
                    agent=str(meta.get("agent", "unknown")),
                    session_id=str(meta.get("session_id", "")),
                    timestamp=str(meta.get("timestamp", "")),
                    importance=float(meta.get("importance", 0.5)),
                )
            )
        items.sort(key=lambda m: m.timestamp, reverse=True)
        return items[: max(1, int(n))]

    def stats(self) -> dict[str, Any]:
        try:
            count = self._collection.count()
            res = self._collection.get(limit=10000)
        except Exception as exc:  # noqa: BLE001
            logger.error("Chroma stats failed: %s", exc)
            return {"total": 0, "by_type": {}, "by_agent": {}}
        by_type: dict[str, int] = {}
        by_agent: dict[str, int] = {}
        for meta in res.get("metadatas", []) or []:
            t = str(meta.get("type", "unknown"))
            a = str(meta.get("agent", "unknown"))
            by_type[t] = by_type.get(t, 0) + 1
            by_agent[a] = by_agent.get(a, 0) + 1
        return {"total": int(count), "by_type": by_type, "by_agent": by_agent}

    def forget(self, memory_id: str) -> bool:
        try:
            self._collection.delete(ids=[memory_id])
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("Chroma delete failed: %s", exc)
            return False

    @staticmethod
    def _rows_to_memories(res: dict[str, Any]) -> list[Memory]:
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[Memory] = []
        for i, mid in enumerate(ids):
            meta = metas[i] if i < len(metas) else {}
            dist = dists[i] if i < len(dists) else None
            score = (1.0 - float(dist)) if dist is not None else None
            out.append(
                Memory(
                    id=mid,
                    content=docs[i] if i < len(docs) else "",
                    type=str(meta.get("type", "fact")),
                    agent=str(meta.get("agent", "unknown")),
                    session_id=str(meta.get("session_id", "")),
                    timestamp=str(meta.get("timestamp", "")),
                    importance=float(meta.get("importance", 0.5)),
                    score=score,
                )
            )
        return out
