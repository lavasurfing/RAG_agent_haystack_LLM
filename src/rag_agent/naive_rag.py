"""Backward-compatible import path. Naive RAG is now the production pipeline."""

from rag_agent.production import ask_production as ask_naive

__all__ = ["ask_naive"]
