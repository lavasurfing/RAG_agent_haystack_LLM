from __future__ import annotations

from pathlib import Path

from haystack import Pipeline
from haystack.components.joiners import DocumentJoiner
from haystack.components.retrievers.in_memory import (
    InMemoryBM25Retriever,
    InMemoryEmbeddingRetriever,
)
from haystack.dataclasses import Document
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.tools import Tool
from haystack.utils import Secret
from haystack_integrations.components.embedders.cohere import CohereTextEmbedder
from haystack_integrations.components.rankers.cohere import CohereRanker

from rag_agent.config import Settings

PROMPT_WORD_CAP = 800


def source_label(meta: dict) -> str:
    for key in ("file_path", "source_id", "name"):
        value = meta.get(key)
        if value:
            return Path(str(value)).name
    return "unknown"


def cap_words(text: str, limit: int = PROMPT_WORD_CAP) -> str:
    words = text.split()
    if len(words) <= limit:
        return text
    return " ".join(words[:limit])


def hits_from_documents(documents: list[Document]) -> list[dict]:
    hits = []
    for doc in documents:
        hits.append(
            {
                "content": doc.content or "",
                "source": source_label(doc.meta or {}),
                "score": getattr(doc, "score", None),
                "chunk_id": doc.id,
            }
        )
    return hits


def build_retriever(store: InMemoryDocumentStore, settings: Settings) -> Pipeline:
    pipe = Pipeline()
    pipe.add_component(
        "embedder",
        CohereTextEmbedder(
            api_key=Secret.from_token(settings.api_key),
            model=settings.embed_model,
            input_type="search_query",
        ),
    )
    pipe.add_component(
        "dense",
        InMemoryEmbeddingRetriever(document_store=store, top_k=settings.retrieve_k),
    )
    pipe.add_component(
        "bm25",
        InMemoryBM25Retriever(document_store=store, top_k=settings.retrieve_k),
    )
    pipe.add_component(
        "joiner",
        DocumentJoiner(join_mode="reciprocal_rank_fusion"),
    )
    pipe.add_component(
        "ranker",
        CohereRanker(
            api_key=Secret.from_token(settings.api_key),
            model=settings.rerank_model,
            top_k=settings.top_k,
        ),
    )
    pipe.connect("embedder.embedding", "dense.query_embedding")
    pipe.connect("dense.documents", "joiner.documents")
    pipe.connect("bm25.documents", "joiner.documents")
    pipe.connect("joiner.documents", "ranker.documents")
    return pipe


def search(store: InMemoryDocumentStore, settings: Settings, query: str) -> list[Document]:
    pipe = build_retriever(store, settings)
    result = pipe.run(
        {
            "embedder": {"text": query},
            "bm25": {"query": query},
            "ranker": {"query": query},
        },
        include_outputs_from={"ranker"},
    )
    return result["ranker"]["documents"]


class DocRetriever:
    """Tool wrapper so the agent uses the same hybrid + rerank path."""

    def __init__(self, store: InMemoryDocumentStore, settings: Settings) -> None:
        self.settings = settings
        self.store = store
        self.last_retrieved: list[dict] = []

    def retrieve(self, query: str) -> str:
        documents = search(self.store, self.settings, query)
        self.last_retrieved = hits_from_documents(documents)
        if not documents:
            return "No documents were retrieved."
        parts = []
        for hit in self.last_retrieved:
            parts.append(f"[{hit['source']}]\n{cap_words(hit['content'])}")
        return "\n\n".join(parts)


def make_retrieve_tool(doc_retriever: DocRetriever) -> Tool:
    return Tool(
        name="retrieve_docs",
        description=(
            "Search the local knowledge base for passages relevant to the user "
            "question. Always call this before answering questions about the corpus."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query derived from the user question",
                }
            },
            "required": ["query"],
        },
        function=doc_retriever.retrieve,
    )
