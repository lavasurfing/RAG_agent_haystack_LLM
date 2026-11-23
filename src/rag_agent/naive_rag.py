from __future__ import annotations

from haystack import Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.retrievers.in_memory import InMemoryEmbeddingRetriever
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from haystack_integrations.components.embedders.cohere import CohereTextEmbedder
from haystack_integrations.components.generators.cohere import CohereChatGenerator

from rag_agent.config import Settings
from rag_agent.retrieval import _source_label
from rag_agent.store import load_store

TEMPLATE = [
    ChatMessage.from_system(
        "Answer only from the provided context. Cite sources as [filename]. "
        "If the context is insufficient, say you do not know."
    ),
    ChatMessage.from_user(
        "Context:\n"
        "{% for document in documents %}"
        "[{{ document.meta.file_path }}]\n{{ document.content }}\n\n"
        "{% endfor %}"
        "Question: {{ query }}"
    ),
]


def ask_naive(question: str, settings: Settings) -> dict:
    store = load_store(settings.index_path)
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
        "retriever", InMemoryEmbeddingRetriever(document_store=store, top_k=settings.top_k)
    )
    pipe.add_component(
        "prompt",
        ChatPromptBuilder(template=TEMPLATE, required_variables=["query", "documents"]),
    )
    pipe.add_component(
        "llm",
        CohereChatGenerator(
            api_key=Secret.from_token(settings.api_key),
            model=settings.chat_model,
            generation_kwargs={"temperature": 0.3},
        ),
    )
    pipe.connect("embedder.embedding", "retriever.query_embedding")
    pipe.connect("retriever.documents", "prompt.documents")
    pipe.connect("prompt.prompt", "llm.messages")
    result = pipe.run(
        {
            "embedder": {"text": question},
            "prompt": {"query": question},
        },
        include_outputs_from={"retriever", "llm"},
    )
    documents = result["retriever"]["documents"]
    replies = result["llm"]["replies"]
    answer = replies[0].text if replies else ""
    retrieved = [
        {
            "content": doc.content or "",
            "source": _source_label(doc.meta or {}),
            "score": getattr(doc, "score", None),
        }
        for doc in documents
    ]
    return {"answer": answer, "messages": replies, "retrieved": retrieved}
