"""Runs against a real Postgres. Skipped unless RAG_TEST_DATABASE_URL is set.

Start one with `docker compose up -d`, then:
RAG_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag uv run pytest tests/db
"""

import os
import uuid

import pytest

from app.core.types import Chunk

DATABASE_URL = os.getenv("RAG_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="RAG_TEST_DATABASE_URL is not set")


@pytest.fixture
def conn():
    from app.db.session import connect

    connection = connect(DATABASE_URL)
    yield connection
    connection.close()


@pytest.fixture
def table_name(conn):
    name = f"test_{uuid.uuid4().hex[:8]}"
    yield name
    conn.execute(f'DROP TABLE IF EXISTS "{name}"')


CHUNKS = [
    Chunk(id="a", document_id="d1", text="Error code 529 means the API is overloaded.", metadata={"n": 1}),
    Chunk(id="b", document_id="d1", text="Prompt caching lowers the cost of repeated prefixes.", metadata={"n": 2}),
]


def test_pgvector_store_round_trip(conn, table_name):
    from app.db.vectorstore.pgvector import PgVectorStore

    store = PgVectorStore(conn, dimension=3, table=table_name)
    store.create_schema()
    store.add(CHUNKS, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    results = store.search([0.9, 0.1, 0.0], k=2)
    assert [r.chunk.id for r in results] == ["a", "b"]
    assert results[0].score > results[1].score
    assert results[0].chunk.metadata == {"n": 1}

    store.add([CHUNKS[0]], [[0.0, 0.0, 1.0]])  # upsert replaces the vector
    assert store.search([0.0, 0.0, 1.0], k=1)[0].chunk.id == "a"


def test_pgvector_rejects_wrong_dimension(conn, table_name):
    from app.db.vectorstore.pgvector import PgVectorStore

    store = PgVectorStore(conn, dimension=3, table=table_name)
    store.create_schema()
    import psycopg

    with pytest.raises(psycopg.Error):  # Postgres enforces the vector length
        store.add(CHUNKS[:1], [[1.0, 0.0]])


def test_postgres_full_text_matches_any_query_word(conn, table_name):
    from app.db.keyword.postgres_fts import PostgresFullTextIndex

    index = PostgresFullTextIndex(conn, table=table_name)
    index.create_schema()
    index.add(CHUNKS)
    results = index.search("why is the API overloaded?", k=5)
    assert results[0].chunk.id == "a"
    assert index.search("the and of", k=5) == []  # only stop words
