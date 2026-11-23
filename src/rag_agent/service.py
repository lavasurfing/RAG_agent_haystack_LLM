from __future__ import annotations

import threading
import time
from typing import Any

from rag_agent.agent import ask as ask_agent
from rag_agent.agent import build_agent
from rag_agent.config import Settings, load_settings
from rag_agent.indexing import collect_files, ingest
from rag_agent.production import ask_production
from rag_agent.store import index_exists, load_store


def _serialize_retrieved(items: list[dict]) -> list[dict]:
    out = []
    for item in items:
        content = item.get("content") or ""
        out.append(
            {
                "source": item.get("source") or "unknown",
                "score": item.get("score"),
                "chunk_id": item.get("chunk_id"),
                "snippet": content[:400],
            }
        )
    return out


class RagService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._settings: Settings | None = None
        self._store = None
        self._agent = None
        self._retriever = None
        self._sessions: dict[str, list] = {}

    def settings(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    def status(self) -> dict[str, Any]:
        settings = self.settings()
        files = collect_files(settings.data_dir) if settings.data_dir.exists() else []
        chunks = 0
        ready = index_exists(settings.index_path)
        if ready:
            store = load_store(settings.index_path)
            chunks = store.count_documents()
        return {
            "ready": ready,
            "files": [p.name for p in files],
            "file_count": len(files),
            "chunks": chunks,
            "chat_model": settings.chat_model,
            "embed_model": settings.embed_model,
        }

    def reindex(self) -> dict[str, Any]:
        with self._lock:
            result = ingest(self.settings())
            self._store = None
            self._agent = None
            self._retriever = None
            self._sessions.clear()
        return result

    def _ensure_agent(self) -> None:
        settings = self.settings()
        if not index_exists(settings.index_path):
            raise FileNotFoundError("No index yet. Ingest documents first.")
        if self._agent is None:
            self._store = load_store(settings.index_path)
            self._agent, self._retriever = build_agent(self._store, settings)

    def ask(self, question: str, session_id: str, agent: bool = False) -> dict[str, Any]:
        settings = self.settings()
        started = time.perf_counter()
        with self._lock:
            if agent:
                self._ensure_agent()
                history = self._sessions.setdefault(session_id, [])
                result = ask_agent(
                    question,
                    settings,
                    history=history,
                    store=self._store,
                    agent=self._agent,
                    doc_retriever=self._retriever,
                )
                history[:] = result.get("messages") or []
                mode = "agent"
            else:
                result = ask_production(question, settings)
                mode = "production"
        return {
            "answer": result.get("answer") or "",
            "retrieved": _serialize_retrieved(result.get("retrieved") or []),
            "mode": mode,
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


service = RagService()
