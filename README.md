# MaintIQ RAG Eval Lab

MaintIQ is a production-shaped RAG backend for industrial maintenance teams. The user asks a question about an asset, the backend retrieves the right SOP/manual chunks with hybrid retrieval, generates a grounded answer, blocks unsafe requests, traces model calls with Langfuse when configured, and gives you offline evals through deterministic metrics plus optional Ragas and DeepEval adapters.

This is built to answer the exact technical gaps from the Mechademy mock interview: RAG metrics, ingestion, procedure preservation, asset-specific retrieval, BM25 plus dense retrieval, RRF, guarded orchestration, vector DB selection, and rollout evaluation.

## The Product Idea

Maintenance teams lose time searching manuals, SOPs, and troubleshooting guides. A generic chatbot is risky because it can hallucinate or suggest unsafe shortcuts. MaintIQ is a backend that only answers from approved documents, prefers asset-specific evidence, cites every source, and refuses requests that try to bypass safety controls.

The learning goal is not to memorize RAG definitions. The goal is to build the mechanics you can defend in a deep technical round.

## Architecture

```text
Markdown SOPs/manuals
    -> parser + structure-aware chunker
    -> embeddings + Postgres FTS
    -> pgvector chunks table

Ask API
    -> deterministic route guardrail
    -> dense retrieval + sparse retrieval
    -> reciprocal rank fusion
    -> grounded generation
    -> citation validation
    -> FastAPI response

Evaluation
    -> golden query dataset
    -> context precision, context recall, MRR
    -> optional Ragas and DeepEval judge metrics
```

See [docs/system-design.md](docs/system-design.md) for the full design.

## Quickstart

Use Python 3.11. The default `python` on this PC is currently 3.14, so use `uv`.

```powershell
uv sync --extra dev
docker compose up -d postgres
uv run maintiq-ingest data/sample_corpus
uv run maintiq-eval
uv run maintiq-api
```

In a second terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8717/health

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8717/ask `
  -ContentType 'application/json' `
  -Body '{"query":"For PUMP-101 alarm E05, what should I check first?","asset_id":"PUMP-101"}'
```

## Modes

Local deterministic mode needs no paid keys:

```env
EMBEDDING_PROVIDER=hash
CHAT_PROVIDER=extractive
```

Real model mode:

```env
EMBEDDING_PROVIDER=openai
CHAT_PROVIDER=openai
OPENAI_API_KEY=...
```

Langfuse tracing is optional. Add `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` to `.env` when you want hosted traces.

## Evaluation

Deterministic retrieval eval:

```powershell
uv run maintiq-eval
```

Optional LLM-judge evals:

```powershell
uv sync --extra eval
uv run python -m maintiq.evals.ragas_eval
uv run python -m maintiq.evals.deepeval_eval
```

Run tests:

```powershell
uv run pytest
```
