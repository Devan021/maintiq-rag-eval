from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from maintiq.chunking import Chunk, RawDocument, chunk_document, parse_markdown_file
from maintiq.db import get_pool, init_db
from maintiq.embeddings import get_embeddings
from maintiq.settings import Settings, get_settings
from maintiq.utils import vector_literal


@dataclass(frozen=True)
class IngestionReport:
    documents: int
    chunks: int
    source_paths: list[str]


class IngestionService:
    def __init__(
        self,
        settings: Settings | None = None,
        pool: ConnectionPool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.pool = pool or get_pool(self.settings)
        self.embeddings = get_embeddings(self.settings)

    def ingest_directory(self, directory: str | Path) -> IngestionReport:
        init_db(self.settings)
        paths = sorted(Path(directory).rglob("*.md"))
        documents = [parse_markdown_file(path) for path in paths]
        chunk_count = 0
        for document in documents:
            chunks = chunk_document(document, self.settings)
            self._upsert_document(document, chunks)
            chunk_count += len(chunks)
        return IngestionReport(
            documents=len(documents),
            chunks=chunk_count,
            source_paths=[document.source_path for document in documents],
        )

    def _upsert_document(self, document: RawDocument, chunks: list[Chunk]) -> None:
        vectors = self.embeddings.embed_documents([chunk.content for chunk in chunks])
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (
                        id, title, source_path, asset_id, doc_type, metadata, updated_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (id) DO UPDATE SET
                        title = EXCLUDED.title,
                        source_path = EXCLUDED.source_path,
                        asset_id = EXCLUDED.asset_id,
                        doc_type = EXCLUDED.doc_type,
                        metadata = EXCLUDED.metadata,
                        updated_at = now()
                    """,
                    (
                        document.id,
                        document.title,
                        document.source_path,
                        document.asset_id,
                        document.doc_type,
                        Jsonb(document.metadata),
                    ),
                )
                cur.execute("DELETE FROM chunks WHERE document_id = %s", (document.id,))
                for chunk, vector in zip(chunks, vectors, strict=True):
                    cur.execute(
                        """
                        INSERT INTO chunks (
                            id, document_id, asset_id, doc_type, section_path,
                            chunk_index, content, embedding, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
                        """,
                        (
                            chunk.id,
                            chunk.document_id,
                            chunk.asset_id,
                            chunk.doc_type,
                            chunk.section_path,
                            chunk.chunk_index,
                            chunk.content,
                            vector_literal(vector),
                            Jsonb(chunk.metadata),
                        ),
                    )
            conn.commit()
