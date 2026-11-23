---
name: Production RAG evals
overview: Upgrade the existing Cohere Haystack RAG from dense-only retrieval to a production pattern (hybrid search, Cohere rerank, grounded answers, traces) and add a golden-set eval CLI that scores retrieval, citations, and answer quality.
todos:
  - id: hybrid-rerank
    content: Hybrid BM25+dense retrieval, Cohere rerank, tighter chunks, grounded prompt
    status: completed
  - id: api-default
    content: Make production pipeline the default chat path; return latency and scores
    status: completed
  - id: eval-suite
    content: Golden JSONL, eval CLI, report JSON, 0.8 pass gate
    status: completed
isProject: false
---

# Production RAG and evals

The app in [src/rag_agent](src/rag_agent) already indexes local files with Cohere embeddings and answers via a tool-calling agent. Gaps versus a production RAG standard:

- [retrieval.py](src/rag_agent/retrieval.py) is **dense-only** (`InMemoryEmbeddingRetriever`, `top_k=5`). No keyword retrieval, no rerank.
- The agent can skip tools or dump every file into context (observed on the handshake question).
- There is no golden set, no scores, and no latency/trace on `/api/chat`.

This slice stays on **Cohere + Haystack + the existing snapshot store**. No new database. The retriever interface stays swappable if you add Qdrant later.

## Target flow

```mermaid
flowchart LR
  q[Question] --> bm25[BM25 top 20]
  q --> dense[Embedding top 20]
  bm25 --> join[Reciprocal rank fusion]
  dense --> join
  join --> rerank[CohereRanker top 5]
  rerank --> gen[Grounded Cohere chat]
  gen --> out["Answer plus citations plus trace"]
```

Default chat path becomes this **fixed pipeline** (the production path). Keep the current agent behind `--agent` / a UI toggle so evals can compare both.

## Retrieval changes

In [src/rag_agent/retrieval.py](src/rag_agent/retrieval.py) and [src/rag_agent/naive_rag.py](src/rag_agent/naive_rag.py):

- `InMemoryBM25Retriever` and `InMemoryEmbeddingRetriever`, each `top_k=20`.
- Merge with Haystack `DocumentJoiner` using reciprocal rank fusion.
- `CohereRanker` (`rerank-v3.5`, already in `cohere-haystack`) down to `TOP_K` (default 5).
- Return structured hits: `source`, `score`, `content`, `chunk_id`. Cap each chunk in the prompt (~800 words) so one long file cannot crowd out others.
- System/user prompt: answer only from context, cite `[filename]`, refuse if context does not contain the fact.

Config additions in [src/rag_agent/config.py](src/rag_agent/config.py): `COHERE_RERANK_MODEL` (default `rerank-v3.5`), `RETRIEVE_K=20`, `TOP_K=5`.

Chunking in [src/rag_agent/indexing.py](src/rag_agent/indexing.py): split by **sentence** with ~200-word windows and ~40-word overlap (better than 400-word blocks on the long Himalayas doc). Re-ingest is required after this change.

## API and UI traces

[src/rag_agent/service.py](src/rag_agent/service.py) and [src/rag_agent/api.py](src/rag_agent/api.py):

- Chat response adds `latency_ms`, `mode` (`production` | `agent`), and retrieved items with rerank scores.
- Default `naive=false` means the production pipeline, not the agent. Add `mode=agent` when the UI "agent" option is on.
- [src/rag_agent/static/app.js](src/rag_agent/static/app.js): show mode and source chips (already present); label the checkbox as Agent vs production RAG.

## Eval harness

New files:

- [evals/cases.jsonl](evals/cases.jsonl) — 12–16 cases drawn from existing corpus:
  - Facts: `glacier-nine` / `aurora_protocol.md`, `Pebble` / `nebula_lab.md`, `cobalt-blue` / `lighthouse_manual.md`.
  - Himalayas: Everest 1953 Tenzing/Hillary, Bhutan high-value low-volume, Kedarnath 2013 flood, `himalayas_history_and_tourism.md`.
  - Refusal: a question with no support in the corpus (`expect_refusal: true`).
- [src/rag_agent/evals.py](src/rag_agent/evals.py) — load cases, call the production `ask`, score:
  - **hit@k**: expected filename in retrieved sources.
  - **citation**: expected filename appears in the answer.
  - **contains**: all `expected_substrings` (case-insensitive) appear in the answer.
  - **refusal**: answer does not invent the planted fact and matches a short "do not know" check.
- CLI: `python -m rag_agent eval` prints a table and writes `evals/last_report.json`. Exit code 1 if hit rate or answer rate is below **0.8**.
- Optional `--agent` flag runs the same cases through the tool agent for a side-by-side report. Do not fail CI on the agent score.

No LLM-as-judge in v1 (extra cost and flaky thresholds). Substring + source checks are deterministic against this corpus.

## Verification

- Re-ingest sample docs plus the Himalayas file.
- `python -m rag_agent eval` passes the 0.8 gates on the production path.
- One refusal case does not cite a fake fact.
- UI production mode returns the handshake answer with `aurora_protocol.md` and a latency field.
