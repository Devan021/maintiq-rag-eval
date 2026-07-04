from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from maintiq.db import get_pool
from maintiq.embeddings import get_embeddings
from maintiq.settings import Settings, get_settings
from maintiq.utils import compact_text, normalize_asset_id, vector_literal


@dataclass
class RetrievalHit:
    id: str
    document_id: str
    asset_id: str | None
    doc_type: str
    section_path: str
    content: str
    metadata: dict[str, Any]
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0

    @property
    def citation(self) -> str:
        asset = self.asset_id or "GENERAL"
        return f"{asset}:{self.document_id}:{self.id[:8]}"

    def preview(self, limit: int = 320) -> dict[str, Any]:
        return {
            "id": self.id,
            "citation": self.citation,
            "document_id": self.document_id,
            "asset_id": self.asset_id,
            "doc_type": self.doc_type,
            "section_path": self.section_path,
            "rrf_score": round(self.rrf_score, 5),
            "dense_score": None if self.dense_score is None else round(self.dense_score, 5),
            "sparse_score": None if self.sparse_score is None else round(self.sparse_score, 5),
            "content": compact_text(self.content, limit=limit),
        }


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievalHit]],
    rrf_k: int = 60,
) -> list[RetrievalHit]:
    merged: dict[str, RetrievalHit] = {}
    for channel, hits in ranked_lists.items():
        for rank, hit in enumerate(hits, start=1):
            existing = merged.setdefault(hit.id, hit)
            existing.rrf_score += 1.0 / (rrf_k + rank)
            if channel == "dense":
                existing.dense_rank = rank
                existing.dense_score = hit.dense_score
            elif channel == "sparse":
                existing.sparse_rank = rank
                existing.sparse_score = hit.sparse_score
    return sorted(merged.values(), key=lambda hit: hit.rrf_score, reverse=True)


class HybridRetriever:
    def __init__(
        self,
        settings: Settings | None = None,
        pool: ConnectionPool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.pool = pool or get_pool(self.settings)
        self.embeddings = get_embeddings(self.settings)

    def retrieve(
        self,
        query: str,
        asset_id: str | None = None,
        doc_type: str | None = None,
        final_top_k: int | None = None,
    ) -> list[RetrievalHit]:
        asset_id = normalize_asset_id(asset_id)
        dense_hits = self._dense_search(query, asset_id, doc_type, self.settings.dense_top_k)
        sparse_hits = self._sparse_search(query, asset_id, doc_type, self.settings.sparse_top_k)
        fused = reciprocal_rank_fusion(
            {"dense": dense_hits, "sparse": sparse_hits},
            rrf_k=self.settings.rrf_k,
        )
        return fused[: final_top_k or self.settings.final_top_k]

    def _dense_search(
        self,
        query: str,
        asset_id: str | None,
        doc_type: str | None,
        limit: int,
    ) -> list[RetrievalHit]:
        query_vector = vector_literal(self.embeddings.embed_query(query))
        where_sql, filter_params = _filters(asset_id, doc_type, table_alias="")
        sql = f"""
            SELECT
                id, document_id, asset_id, doc_type, section_path, content, metadata,
                1 - (embedding <=> %s::vector) AS score
            FROM chunks
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        params = [query_vector, *filter_params, query_vector, limit]
        return self._fetch_hits(sql, params, score_field="dense_score")

    def _sparse_search(
        self,
        query: str,
        asset_id: str | None,
        doc_type: str | None,
        limit: int,
    ) -> list[RetrievalHit]:
        if not query.strip():
            return []
        where_sql, filter_params = _filters(asset_id, doc_type, table_alias="c")
        prefix = "AND" if where_sql else "WHERE"
        sql = f"""
            WITH q AS (SELECT websearch_to_tsquery('english', %s) AS query)
            SELECT
                c.id, c.document_id, c.asset_id, c.doc_type, c.section_path, c.content, c.metadata,
                ts_rank_cd(c.search_vector, q.query) AS score
            FROM chunks c, q
            WHERE c.search_vector @@ q.query
            {where_sql.replace("WHERE", prefix, 1)}
            ORDER BY ts_rank_cd(c.search_vector, q.query) DESC
            LIMIT %s
        """
        params = [query, *filter_params, limit]
        return self._fetch_hits(sql, params, score_field="sparse_score")

    def _fetch_hits(self, sql: str, params: list[Any], score_field: str) -> list[RetrievalHit]:
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        hits: list[RetrievalHit] = []
        for row in rows:
            hit = RetrievalHit(
                id=row["id"],
                document_id=row["document_id"],
                asset_id=row["asset_id"],
                doc_type=row["doc_type"],
                section_path=row["section_path"],
                content=row["content"],
                metadata=row["metadata"],
            )
            setattr(hit, score_field, float(row["score"]))
            hits.append(hit)
        return hits


def _filters(asset_id: str | None, doc_type: str | None, table_alias: str) -> tuple[str, list[Any]]:
    prefix = f"{table_alias}." if table_alias else ""
    clauses: list[str] = []
    params: list[Any] = []
    if asset_id:
        clauses.append(f"{prefix}asset_id = %s")
        params.append(asset_id)
    if doc_type:
        clauses.append(f"{prefix}doc_type = %s")
        params.append(doc_type)
    if not clauses:
        return "", params
    return "WHERE " + " AND ".join(clauses), params
