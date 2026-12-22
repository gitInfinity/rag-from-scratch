"""Semantic search in Postgres with the pgvector extension."""

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.core.types import Chunk, ScoredChunk


def to_vector(values: list[float]) -> str:
    """pgvector's text format: [1.0,2.0,3.0]"""
    return "[" + ",".join(str(float(x)) for x in values) + "]"


class PgVectorStore:
    """Stores chunk embeddings in one table and finds the closest ones by cosine distance."""

    def __init__(self, conn: psycopg.Connection, dimension: int, table: str = "chunk_embeddings"):
        self.conn = conn
        self.dimension = dimension
        self.table = sql.Identifier(table)
        self.index = sql.Identifier(f"{table}_hnsw")

    def create_schema(self) -> None:
        with self.conn.transaction():
            self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            self.conn.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {table} ("
                    " id TEXT PRIMARY KEY, document_id TEXT NOT NULL, text TEXT NOT NULL,"
                    " metadata JSONB NOT NULL, embedding vector({dim}) NOT NULL)"
                ).format(table=self.table, dim=sql.Literal(self.dimension))
            )
            # HNSW index: fast approximate nearest-neighbour search.
            self.conn.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {index} ON {table} USING hnsw (embedding vector_cosine_ops)"
                ).format(index=self.index, table=self.table)
            )

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        query = sql.SQL(
            "INSERT INTO {table} (id, document_id, text, metadata, embedding) VALUES (%s, %s, %s, %s, %s)"
            " ON CONFLICT (id) DO UPDATE SET document_id = EXCLUDED.document_id, text = EXCLUDED.text,"
            " metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding"
        ).format(table=self.table)
        rows = [
            (c.id, c.document_id, c.text, Jsonb(c.metadata), to_vector(v)) for c, v in zip(chunks, vectors, strict=True)
        ]
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.executemany(query, rows)

    def search(self, vector: list[float], k: int) -> list[ScoredChunk]:
        # <=> is cosine distance (0 = same direction), so similarity = 1 - distance.
        query = sql.SQL(
            "SELECT id, document_id, text, metadata, 1 - (embedding <=> %s::vector) AS score"
            " FROM {table} ORDER BY embedding <=> %s::vector LIMIT %s"
        ).format(table=self.table)
        vec = to_vector(vector)
        rows = self.conn.execute(query, (vec, vec, k)).fetchall()
        return [ScoredChunk(Chunk(id=r[0], document_id=r[1], text=r[2], metadata=r[3]), score=r[4]) for r in rows]
