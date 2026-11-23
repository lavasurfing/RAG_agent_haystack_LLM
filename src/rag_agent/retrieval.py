from __future__ import annotations

from pathlib import Path

from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.tools import Tool
from haystack.utils import Secret
from haystack_integrations.components.embedders.cohere import CohereTextEmbedder

from rag_agent.config import Settings


def _source_label(meta: dict) -> str:
    for key in ("file_path", "source_id", "name"):
        value = meta.get(key)
        if value:
            return Path(str(value)).name
    return "unknown"


class DocRetriever:
    def __init__(self, store: InMemoryDocumentStore, settings: Settings) -> None:
        self.settings = settings
        self.last_retrieved: list[dict] = []
        self.embedder = CohereTextEmbedder(
            api_key=Secret.from_token(settings.api_key),
            model=settings.embed_model,
            input_type="search_query",
        )
        self.retriever = InMemoryEmbeddingRetriever(
            document_store=store, top_k=settings.top_k
        )

    def retrieve(self, query: str) -> str:
        embedding = self.embedder.run(text=query)["embedding"]
        documents = self.retriever.run(query_embedding=embedding)["documents"]
        self.last_retrieved = []
        if not documents:
            return "No documents were retrieved."
        parts: list[str] = []
        for doc in documents:
            source = _source_label(doc.meta or {})
            self.last_retrieved.append(
                {
                    "content": doc.content or "",
                    "source": source,
                    "score": getattr(doc, "score", None),
                }
            )
            parts.append(f"[{source}]\n{doc.content}")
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
