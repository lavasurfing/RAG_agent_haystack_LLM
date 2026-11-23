from __future__ import annotations

from pathlib import Path

from haystack import Pipeline
from haystack.components.converters import (
    MarkdownToDocument,
    PyPDFToDocument,
    TextFileToDocument,
)
from haystack.components.joiners import DocumentJoiner
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.routers import FileTypeRouter
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack_integrations.components.embedders.cohere import CohereDocumentEmbedder

from rag_agent.config import Settings
from rag_agent.store import new_store, save_store

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


def collect_files(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    files = [
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    files.sort()
    return files


def build_indexing_pipeline(store: InMemoryDocumentStore, settings: Settings) -> Pipeline:
    pipe = Pipeline()
    pipe.add_component(
        "router",
        FileTypeRouter(
            mime_types=["text/plain", "application/pdf", "text/markdown"],
            additional_mimetypes={"text/markdown": ".md"},
        ),
    )
    pipe.add_component("pdf", PyPDFToDocument())
    pipe.add_component("md", MarkdownToDocument())
    pipe.add_component("txt", TextFileToDocument())
    pipe.add_component("joiner", DocumentJoiner())
    pipe.add_component(
        "splitter",
        DocumentSplitter(
            split_by="word",
            split_length=settings.split_length,
            split_overlap=settings.split_overlap,
        ),
    )
    pipe.add_component(
        "embedder",
        CohereDocumentEmbedder(
            api_key=Secret.from_token(settings.api_key),
            model=settings.embed_model,
            input_type="search_document",
        ),
    )
    pipe.add_component(
        "writer",
        DocumentWriter(document_store=store, policy=DuplicatePolicy.OVERWRITE),
    )
    pipe.connect("router.application/pdf", "pdf.sources")
    pipe.connect("router.text/markdown", "md.sources")
    pipe.connect("router.text/plain", "txt.sources")
    pipe.connect("pdf", "joiner")
    pipe.connect("md", "joiner")
    pipe.connect("txt", "joiner")
    pipe.connect("joiner", "splitter")
    pipe.connect("splitter", "embedder")
    pipe.connect("embedder", "writer")
    return pipe


def ingest(settings: Settings) -> dict:
    files = collect_files(settings.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No .md/.txt/.pdf files under {settings.data_dir}"
        )
    store = new_store()
    pipe = build_indexing_pipeline(store, settings)
    pipe.run({"router": {"sources": [str(p) for p in files]}})
    snapshot = save_store(store, settings.index_path)
    return {
        "files": len(files),
        "chunks": store.count_documents(),
        "snapshot": str(snapshot),
    }
