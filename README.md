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
python -m rag_agent chat --agent -q "What is Cape Meridian's lamp color?"
python -m rag_agent eval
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

Default chat is the production pipeline: BM25 plus embeddings, reciprocal rank fusion, then Cohere rerank. `--agent` keeps the tool-calling loop. `python -m rag_agent eval` scores `evals/cases.jsonl` and exits 1 if hit rate or answer rate is below 0.8. Re-ingest after changing chunk size or the embed model.

`command-a-plus-05-2026` rejects Haystack tool calling. Use `command-a-03-2025` for `--agent`. The production path can use either chat model.

## Layout

- `src/rag_agent/` — config, indexing, retrieval tool, agent, naive RAG, CLI, FastAPI UI
- `data/raw/` — corpus (sample facts included)
- `data/index/` — embedding snapshot (gitignored)

## Deploy on Render

The index pickle is gitignored, so the service **ingests `data/raw/` on every boot**. Set secrets in the Render dashboard, not in git.

1. Push this repo to GitHub.
2. [Render Dashboard](https://dashboard.render.com) → **New** → **Blueprint** and select the repo (uses [render.yaml](render.yaml)), **or** **New** → **Web Service** and paste:

   - **Runtime:** Python 3 (3.11+)
   - **Build:** `pip install -e .`
   - **Start:** `python -m rag_agent ingest && python -m rag_agent serve`

3. Add environment variable **`COHERE_API_KEY`** (required). Other vars in `render.yaml` have defaults.
4. Deploy. Open the `*.onrender.com` URL when the service is Live.

When `PORT` is set (Render does this), the app binds `0.0.0.0` and that port automatically. Local `python -m rag_agent serve` still uses `127.0.0.1:8000`.

`DISABLE_UPLOADS=1` is on in the Blueprint so strangers cannot upload files and spend embed quota. Uploads via the UI still work locally.

Free/starter instances sleep after idle; the next visit waits for boot plus ingest (Cohere trial keys are rate-limited). Disk is empty after each deploy, so files added in the UI are lost unless you commit them under `data/raw/`.
