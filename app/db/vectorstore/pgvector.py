"""Semantic search in Postgres with the pgvector extension."""

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.core.types import Chunk, ScoredChunk


def _to_vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


class PgVectorStore:
    """Stores chunk embeddings in one table and searches them by cosine distance (HNSW index)."""

    def __init__(self, conn: psycopg.Connection, dimension: int, table: str = "chunk_embeddings"):
        self.conn = conn
        self.dimension = dimension
        self.table = sql.Identifier(table)
        self.index = sql.Identifier(f"{table}_embedding_hnsw")

    def create_schema(self) -> None:
        with self.conn.transaction():
            self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self.conn.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {t} ("
                    " id TEXT PRIMARY KEY,"
                    " document_id TEXT NOT NULL,"
                    " text TEXT NOT NULL,"
                    " metadata JSONB NOT NULL DEFAULT '{{}}',"
                    " embedding vector({d}) NOT NULL)"
                ).format(t=self.table, d=sql.Literal(self.dimension))
            )
            self.conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {i} ON {t} USING hnsw (embedding vector_cosine_ops)").format(
                    i=self.index, t=self.table
                )
            )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")
        for v in vectors:
            if len(v) != self.dimension:
                raise ValueError(f"expected vectors of length {self.dimension}, got {len(v)}")
        query = sql.SQL(
            "INSERT INTO {t} (id, document_id, text, metadata, embedding) VALUES (%s, %s, %s, %s, %s::vector)"
            " ON CONFLICT (id) DO UPDATE SET document_id = EXCLUDED.document_id, text = EXCLUDED.text,"
            " metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding"
        ).format(t=self.table)
        rows = [
            (c.id, c.document_id, c.text, Jsonb(c.metadata), _to_vector_literal(v))
            for c, v in zip(chunks, vectors, strict=True)
        ]
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.executemany(query, rows)

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]:
        query = sql.SQL(
            "SELECT id, document_id, text, metadata, embedding <=> %s::vector AS distance"
            " FROM {t} ORDER BY distance LIMIT %s"
        ).format(t=self.table)
        rows = self.conn.execute(query, (_to_vector_literal(vector), k)).fetchall()
        return [
            ScoredChunk(chunk=Chunk(id=r[0], document_id=r[1], text=r[2], metadata=r[3]), score=1.0 - r[4])
            for r in rows
        ]
