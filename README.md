# RAG agent (Haystack + Cohere)

Local-file RAG agent: index PDF/Markdown/TXT, retrieve with Cohere embeddings, answer with Cohere Command via a Haystack tool-calling agent.

## Setup

Python 3.11+ and a Cohere API key.

```bash
python -m venv venv
venv\Scripts\activate
pip install -e .
copy .env.example .env
```

Put your key in `.env`:

```
COHERE_API_KEY=your_key_here
```

Do not commit `.env`. If a key was ever pasted into source, rotate it in the Cohere dashboard.

## Run

```bash
python -m rag_agent ingest
python -m rag_agent serve
```

Open http://127.0.0.1:8000 for the chat UI (ask questions, re-index, upload `.md` / `.txt` / `.pdf`).

CLI is still available:

```bash
python -m rag_agent chat
python -m rag_agent chat -q "What is the Aurora Protocol handshake?"
python -m rag_agent chat --naive -q "What is Cape Meridian's lamp color?"
python -m rag_agent ping
```

Add files under `data/raw/` (`.md`, `.txt`, `.pdf`) and run `ingest` again.

## Models

| Role | Default |
|------|---------|
| Chat (agent / tools) | `command-a-03-2025` |
| Chat (optional, `--naive` only) | `command-a-plus-05-2026` |
| Embeddings | `embed-english-v3.0` |

Override with `COHERE_CHAT_MODEL` and `COHERE_EMBED_MODEL`. Re-ingest after changing the embed model.

`command-a-plus-05-2026` is a valid Cohere chat model but rejects Haystack's tool-calling format (`tool_plan`). Keep `command-a-03-2025` (or `command-r-plus-08-2024`) for `python -m rag_agent chat`. Use `--naive` if you want Plus without tools.

## Layout

- `src/rag_agent/` — config, indexing, retrieval tool, agent, naive RAG, CLI, FastAPI UI
- `data/raw/` — corpus (sample facts included)
- `data/index/` — embedding snapshot (gitignored)
