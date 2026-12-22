"""Keyword search with Postgres full-text search, in its own table."""

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.core.types import Chunk, ScoredChunk


class PostgresFullTextIndex:
    """Stores chunk text with a searchable tsvector column and ranks matches with ts_rank_cd."""

    def __init__(self, conn: psycopg.Connection, table: str = "chunk_keywords"):
        self.conn = conn
        self.table = sql.Identifier(table)
        self.index = sql.Identifier(f"{table}_gin")

    def create_schema(self) -> None:
        with self.conn.transaction():
            self.conn.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {table} ("
                    " id TEXT PRIMARY KEY, document_id TEXT NOT NULL, text TEXT NOT NULL, metadata JSONB NOT NULL,"
                    " tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED)"
                ).format(table=self.table)
            )
            self.conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {index} ON {table} USING gin (tsv)").format(
                    index=self.index, table=self.table
                )
            )

    def add(self, chunks: list[Chunk]) -> None:
        query = sql.SQL(
            "INSERT INTO {table} (id, document_id, text, metadata) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (id) DO UPDATE SET document_id = EXCLUDED.document_id, text = EXCLUDED.text,"
            " metadata = EXCLUDED.metadata"
        ).format(table=self.table)
        rows = [(c.id, c.document_id, c.text, Jsonb(c.metadata)) for c in chunks]
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.executemany(query, rows)

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        # plainto_tsquery joins words with AND (&). Swapping in OR (|) also finds chunks
        # that match only some of the words. NULLIF handles queries made only of stop words.
        stmt = sql.SQL(
            "SELECT id, document_id, text, metadata, ts_rank_cd(tsv, query.q) AS score"
            " FROM {table}, (SELECT NULLIF(replace(plainto_tsquery('english', %s)::text, '&', '|'), '')::tsquery AS q)"
            " AS query WHERE tsv @@ query.q ORDER BY score DESC LIMIT %s"
        ).format(table=self.table)
        rows = self.conn.execute(stmt, (query, k)).fetchall()
        return [ScoredChunk(Chunk(id=r[0], document_id=r[1], text=r[2], metadata=r[3]), score=r[4]) for r in rows]
