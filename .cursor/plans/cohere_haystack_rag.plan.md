# Plan: Haystack RAG agent with Cohere API

Build a RAG agent in this repo using **Haystack 2** and **Cohere** (chat + embeddings). Local files are the knowledge base. The Cohere API key lives in `.env` only — never in source.

You already have a Cohere SDK smoke test in `rag_agent/coherellm.py` using `command-a-plus-05-2026`. This plan turns that into a full ingest + retrieve + agent CLI.

## Goal

A user can:

1. Put PDF / Markdown / TXT files in `data/raw/`.
2. Run `python -m rag_agent ingest`.
3. Run `python -m rag_agent chat` and get answers **only from those files**, with `[filename]` citations.

## Models (Cohere)

| Role | Model | Haystack component |
|------|--------|-------------------|
| Chat / tool-calling agent | `command-a-plus-05-2026` | `CohereChatGenerator` |
| Document embeddings | `embed-english-v3.0` | `CohereDocumentEmbedder` (`input_type=search_document`) |
| Query embeddings | same as documents | `CohereTextEmbedder` (`input_type=search_query`) |

Keep **one** embed model for index and query. Changing it requires a full re-ingest.

Env vars:

- `COHERE_API_KEY` (required; Haystack also reads `CO_API_KEY`)
- `COHERE_CHAT_MODEL` (default `command-a-plus-05-2026`)
- `COHERE_EMBED_MODEL` (default `embed-english-v3.0`)
- `DATA_DIR` (default `data/raw`)
- `INDEX_PATH` (default `data/index`)
- `TOP_K` (default `5`)

## Architecture

```mermaid
flowchart LR
  files[data/raw files] --> indexPipe[Index pipeline]
  indexPipe --> store[InMemoryDocumentStore snapshot]
  question[User question] --> agent[Haystack Agent]
  agent --> chat[CohereChatGenerator]
  agent --> tool[retrieve_docs]
  tool --> qembed[CohereTextEmbedder]
  qembed --> retriever[InMemoryEmbeddingRetriever]
  retriever --> store
  agent --> cited[Cited answer]
```

- **Index:** FileTypeRouter → PDF / MD / TXT converters → DocumentSplitter (~400 tokens, 50 overlap) → CohereDocumentEmbedder → DocumentWriter → save snapshot under `data/index/`.
- **Retrieve tool:** embed the query → top-k chunks + source metadata.
- **Agent:** Cohere Command decides when to call `retrieve_docs`, then answers from tool output only.
- **Naive RAG (optional flag):** always retrieve then generate. Useful as an eval baseline if we skip the agent loop.

## Security first

`rag_agent/coherellm.py` currently has a **hardcoded API key**. Before any commit:

1. Create `.env` with `COHERE_API_KEY=...` (gitignored).
2. Add root `.gitignore`: `.env`, `venv/`, `data/index/`, `__pycache__/`, `*.pyc`.
3. Load the key via `python-dotenv` / Haystack `Secret.from_env_var`.
4. **Rotate the Cohere key** in the dashboard if this file was shared or committed.
5. Ship `.env.example` with empty placeholders only.

## Layout to create

```
pyproject.toml
.env.example
.gitignore
README.md
src/rag_agent/
  __init__.py
  __main__.py
  config.py
  store.py
  indexing.py
  retrieval.py
  agent.py
  naive_rag.py
  cli.py
data/raw/                 # 2–3 sample .md files with unique facts
data/index/               # gitignored snapshot
rag_agent/coherellm.py    # rewrite: env-based ping, no secret in code
```

Dependencies: `haystack-ai`, `cohere-haystack`, `cohere`, `pypdf`, `python-dotenv`. Reuse the existing `venv`.

## Agent contract (for later evals)

```python
ask(question: str, history=None) -> dict
# { "answer": str, "messages": list, "retrieved": list[dict] }
```

System prompt: call `retrieve_docs` for corpus questions; answer only from retrieved text; cite `[filename]`; say you do not know if nothing relevant is found. `max_agent_steps=5`.

## Implementation order

1. Gitignore + `.env` / `.env.example` + strip the key from `coherellm.py`.
2. `pyproject.toml` and `src/rag_agent/config.py`.
3. Indexing pipeline + store snapshot + sample docs.
4. Retrieval tool + `CohereChatGenerator` Agent + CLI (`ingest`, `chat`, `--naive`).
5. Smoke: ingest samples → in-corpus cited answer → out-of-corpus refusal.

## Out of scope for v1

Ollama, Qdrant/Postgres, FastAPI, automated eval harness (repo name allows a later `evals/` slice).

## Verify when built

- Smoke script works with env key only.
- Ingest writes a snapshot and a non-zero chunk count.
- Question whose answer exists only in a sample file returns that fact plus `[filename]`.
- Unrelated question does not invent corpus facts.
