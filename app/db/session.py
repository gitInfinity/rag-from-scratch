"""Opens Postgres connections for the stores."""

import psycopg


def connect(database_url: str) -> psycopg.Connection:
    # Autocommit, so each store controls its own transactions with conn.transaction().
    return psycopg.connect(database_url, autocommit=True)
