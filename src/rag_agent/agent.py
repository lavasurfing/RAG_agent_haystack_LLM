from __future__ import annotations

from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.utils import Secret
from haystack_integrations.components.generators.cohere import CohereChatGenerator

from rag_agent.config import Settings
from rag_agent.retrieval import DocRetriever, make_retrieve_tool
from rag_agent.store import load_store

SYSTEM_PROMPT = """You are a RAG assistant over a local document corpus.
For any question that might be answered by the corpus, call retrieve_docs first.
Answer only using retrieved text. Cite sources as [filename].
If retrieval is empty or irrelevant, say you do not know. Do not invent facts."""


def build_agent(store: InMemoryDocumentStore, settings: Settings) -> tuple[Agent, DocRetriever]:
    doc_retriever = DocRetriever(store, settings)
    chat_generator = CohereChatGenerator(
        api_key=Secret.from_token(settings.api_key),
        model=settings.chat_model,
        generation_kwargs={"temperature": 0.3},
    )
    agent = Agent(
        chat_generator=chat_generator,
        tools=[make_retrieve_tool(doc_retriever)],
        system_prompt=SYSTEM_PROMPT,
        max_agent_steps=5,
    )
    agent.warm_up()
    return agent, doc_retriever


def ask(
    question: str,
    settings: Settings,
    history: list[ChatMessage] | None = None,
    store: InMemoryDocumentStore | None = None,
    agent: Agent | None = None,
    doc_retriever: DocRetriever | None = None,
) -> dict:
    if store is None:
        store = load_store(settings.index_path)
    if agent is None or doc_retriever is None:
        agent, doc_retriever = build_agent(store, settings)
    doc_retriever.last_retrieved = []
    messages = list(history or [])
    messages.append(ChatMessage.from_user(question))
    result = agent.run(messages=messages)
    last = result.get("last_message")
    answer = last.text if last is not None else ""
    return {
        "answer": answer,
        "messages": result.get("messages", []),
        "retrieved": doc_retriever.last_retrieved,
    }
