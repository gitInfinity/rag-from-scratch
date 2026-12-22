"""Keyword search with Postgres full-text search, in its own table."""

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.core.types import Chunk, ScoredChunk


class PostgresFullTextIndex:
    """Stores chunk text with a generated tsvector column and ranks matches with ts_rank_cd.

    Query words are OR-ed together, so a chunk matching only some of them is still found.
    """

    def __init__(self, conn: psycopg.Connection, table: str = "chunk_keywords", language: str = "english"):
        self.conn = conn
        self.table = sql.Identifier(table)
        self.index = sql.Identifier(f"{table}_tsv_gin")
        self.language = sql.Literal(language)

    def create_schema(self) -> None:
        with self.conn.transaction():
            self.conn.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {t} ("
                    " id TEXT PRIMARY KEY,"
                    " document_id TEXT NOT NULL,"
                    " text TEXT NOT NULL,"
                    " metadata JSONB NOT NULL DEFAULT '{{}}',"
                    " tsv tsvector GENERATED ALWAYS AS (to_tsvector({lang}::regconfig, text)) STORED)"
                ).format(t=self.table, lang=self.language)
            )
            self.conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {i} ON {t} USING gin (tsv)").format(i=self.index, t=self.table)
            )

    def add(self, chunks: list[Chunk]) -> None:
        query = sql.SQL(
            "INSERT INTO {t} (id, document_id, text, metadata) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (id) DO UPDATE SET document_id = EXCLUDED.document_id, text = EXCLUDED.text,"
            " metadata = EXCLUDED.metadata"
        ).format(t=self.table)
        rows = [(c.id, c.document_id, c.text, Jsonb(c.metadata)) for c in chunks]
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.executemany(query, rows)

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        stmt = sql.SQL(
            "WITH q AS (SELECT NULLIF(replace(plainto_tsquery({lang}::regconfig, %s)::text, '&', '|'), '')"
            "::tsquery AS q)"
            " SELECT id, document_id, text, metadata, ts_rank_cd(tsv, q.q) AS score"
            " FROM {t}, q WHERE tsv @@ q.q ORDER BY score DESC LIMIT %s"
        ).format(t=self.table, lang=self.language)
        rows = self.conn.execute(stmt, (query, k)).fetchall()
        return [
            ScoredChunk(chunk=Chunk(id=r[0], document_id=r[1], text=r[2], metadata=r[3]), score=float(r[4]))
            for r in rows
        ]
