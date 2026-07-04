# Interview Mapping

This maps the Mechademy mock interview memo to the repo.

| Interview topic | Where it appears |
| --- | --- |
| RAG evaluation metrics | `src/maintiq/evals/offline.py`, `src/maintiq/evals/ragas_eval.py`, `src/maintiq/evals/deepeval_eval.py` |
| Ingestion pipeline | `src/maintiq/ingestion.py`, `src/maintiq/chunking.py` |
| Procedure and step preservation | section paths in `src/maintiq/chunking.py` |
| RAG over hundreds of documents | `POST /ingest`, Postgres tables, planned Redis/Celery extension |
| Asset-specific retrieval | `asset_id` filters in `src/maintiq/retrieval.py` |
| BM25 plus dense retrieval | Postgres FTS plus pgvector in `src/maintiq/retrieval.py` |
| RRF merge | `reciprocal_rank_fusion` in `src/maintiq/retrieval.py` |
| Tool choice guardrails | `src/maintiq/guardrails.py`, `src/maintiq/orchestration.py` |
| Controlled workflow vs free agent | LangGraph workflow in `src/maintiq/orchestration.py` |
| Same embedding space | fixed `EMBEDDING_DIMENSIONS=384` and single embedding provider in ingestion/query |
| Evaluation before rollout | golden dataset in `data/eval/golden.jsonl` |
| Vector DB choice | Postgres plus pgvector in `docker-compose.yml` |
| Langfuse | optional callback handler in `src/maintiq/observability.py` |
| Redis/Celery architecture | async extension described in `docs/system-design.md` |

## Spoken Answer Spine

Use this when explaining the project:

"I built an industrial maintenance RAG backend where the hard part is not the chat UI. The hard part is ingestion, retrieval, evaluation, and safety. I parse SOPs with asset metadata, preserve section structure during chunking, store chunks in Postgres with pgvector and full-text search, retrieve with both dense and sparse methods, merge them using reciprocal rank fusion, and only then generate a grounded answer with citations. The workflow is controlled with route, retrieve, generate, validate steps, so the model does not freely choose unsafe tools. Every retrieval change is checked against a golden eval set with context precision, recall, and MRR, with optional Ragas and DeepEval judge metrics."
