from __future__ import annotations

from haystack.dataclasses import ChatMessage
from haystack.utils import Secret
from haystack_integrations.components.generators.cohere import CohereChatGenerator

from rag_agent.config import Settings
from rag_agent.retrieval import cap_words, hits_from_documents, search
from rag_agent.store import load_store

SYSTEM = (
    "Answer only from the provided context. Cite sources as [filename]. "
    "If the context does not contain the fact, say you do not know. Do not invent facts."
)


def _prompt(question: str, hits: list[dict]) -> list[ChatMessage]:
    if not hits:
        context = "(no context retrieved)"
    else:
        blocks = [
            f"[{hit['source']}]\n{cap_words(hit['content'])}" for hit in hits
        ]
        context = "\n\n".join(blocks)
    return [
        ChatMessage.from_system(SYSTEM),
        ChatMessage.from_user(f"Context:\n{context}\n\nQuestion: {question}"),
    ]


def ask_production(question: str, settings: Settings) -> dict:
    store = load_store(settings.index_path)
    documents = search(store, settings, question)
    hits = hits_from_documents(documents)
    generator = CohereChatGenerator(
        api_key=Secret.from_token(settings.api_key),
        model=settings.chat_model,
        generation_kwargs={"temperature": 0.2},
    )
    result = generator.run(_prompt(question, hits))
    replies = result["replies"]
    answer = replies[0].text if replies else ""
    return {
        "answer": answer,
        "messages": replies,
        "retrieved": hits,
        "mode": "production",
    }

