# MaintIQ System Design

## Use Case

MaintIQ is an industrial maintenance RAG backend. A technician or operations user asks a question such as:

- "For PUMP-101 alarm E05, what should I check first?"
- "What is the restart verification for the PUMP-101 seal replacement SOP?"
- "What torque sequence is required on CONV-22?"

The backend must answer only from approved SOPs, manuals, and troubleshooting guides. It must preserve procedure order, prefer asset-specific documents, cite sources, and refuse safety-bypass requests.

## Non-Negotiables

- Retrieval before generation.
- Permissions and routing before retrieval in a real multi-tenant version.
- Asset metadata filters when available.
- Hybrid retrieval when metadata is missing or query wording differs.
- Deterministic orchestration. Do not let a free-form agent choose arbitrary tools.
- Offline evals before rollout.
- Observability for each model/retrieval path.

## Components

### API

FastAPI exposes:

- `GET /health`: checks service and database availability.
- `POST /ingest`: ingests markdown SOP/manual files.
- `POST /ask`: runs guarded RAG orchestration.

### Ingestion

The ingestion path is:

1. Parse markdown frontmatter.
2. Preserve title, asset id, document type, and source path.
3. Split with structure-aware chunking.
4. Attach section path to every chunk.
5. Embed each chunk.
6. Store chunk text, metadata, Postgres full-text vector, and pgvector embedding.

This is where procedure preservation happens. A naive fixed-window splitter can separate warnings from steps. MaintIQ keeps section paths and chunk overlap so the retriever can recover procedural context.

### Storage

Local prototype:

- Postgres 16.
- `pgvector` extension.
- `documents` table for source metadata.
- `chunks` table for text, metadata, full-text search, and dense vector search.

This is a better learning choice than Chroma because it forces you to understand vector search, metadata filters, SQL, indexes, and hybrid retrieval in one backend.

### Retrieval

MaintIQ uses two retrievers:

- Dense retrieval: cosine distance over `pgvector`.
- Sparse retrieval: Postgres full-text search with `websearch_to_tsquery`.

Results are merged with reciprocal rank fusion:

```text
rrf_score(document) = sum(1 / (k + rank_i))
```

This avoids fragile score normalization between dense and sparse systems. The implementation lives in [src/maintiq/retrieval.py](../src/maintiq/retrieval.py).

### Orchestration

The workflow is intentionally controlled:

```text
route -> retrieve -> generate -> validate
```

Routing blocks empty, out-of-domain, and safety-bypass queries before retrieval. Retrieval returns bounded evidence. Generation is either local extractive mode or OpenAI mode. Validation blocks unsupported citations.

This is the interview answer in code: Claude or any LLM can reason, but the backend validates and orchestrates.

### Guardrails

Current MVP guardrails:

- Reject attempts to bypass, disable, override, or ignore safety controls.
- Reject non-maintenance questions.
- Refuse answers when retrieval evidence is insufficient.
- Validate generated citations against retrieved context IDs.

Production guardrails to add:

- Tenant and permission filters before retrieval.
- Asset criticality policy.
- Human approval for high-risk maintenance actions.
- Tool schemas with strict input validation.
- Post-answer claim checking.

### Evaluation

The deterministic eval computes:

- Context precision.
- Context recall.
- Mean reciprocal rank.

Optional adapters run:

- Ragas: faithfulness, response relevancy, context precision, context recall.
- DeepEval: contextual precision, contextual recall, faithfulness, answer relevancy.

The rollout rule is simple: any retrieval, chunking, embedding, or prompt change must beat or match the golden dataset before it ships.

## Production Extensions

### Async Ingestion

For 500 documents or larger:

- API accepts upload and returns a job id.
- Redis queues ingestion work.
- Celery workers parse, chunk, embed, and upsert.
- Job state tracks pending, running, failed, complete.
- Failed files retry independently.

### Multi-Tenant SaaS

Add:

- `tenant_id` on documents and chunks.
- Authorization middleware.
- Tenant-scoped metadata filters before retrieval.
- Per-tenant Langfuse sessions and eval slices.

### Reranking

After RRF, add a cross-encoder or LLM reranker for the top 20 chunks. Keep RRF because rerankers are slower and should only see a small candidate set.

## Why This Project Builds Real Skill

This project forces the details that interviews test:

- How ingestion choices affect retrieval.
- Why query and document embeddings need the same embedding space.
- How metadata filters, BM25/FTS, dense retrieval, and RRF fit together.
- Why evaluation must be offline first and production second.
- Why agents need bounded workflows in industrial systems.
