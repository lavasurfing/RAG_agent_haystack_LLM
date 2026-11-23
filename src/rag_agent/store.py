from __future__ import annotations

from pathlib import Path

from haystack.document_stores.in_memory import InMemoryDocumentStore

STORE_FILENAME = "document_store.pkl"


def new_store() -> InMemoryDocumentStore:
    return InMemoryDocumentStore()


def store_file(index_path: Path) -> Path:
    return index_path / STORE_FILENAME


def save_store(store: InMemoryDocumentStore, index_path: Path) -> Path:
    index_path.mkdir(parents=True, exist_ok=True)
    path = store_file(index_path)
    store.save_to_disk(str(path))
    return path


def index_exists(index_path: Path) -> bool:
    return store_file(index_path).exists()


def load_store(index_path: Path) -> InMemoryDocumentStore:
    path = store_file(index_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {path}. Run: python -m rag_agent ingest"
        )
    return InMemoryDocumentStore.load_from_disk(str(path))
