"""PostgreSQL storage for DA4 favorites."""

import os
from contextlib import contextmanager

MAX_FAVORITES = 5


class FavoritesFull(Exception):
    pass


@contextmanager
def connect():
    url = os.getenv("DA4_DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DA4_DATABASE_URL is not configured")
    import psycopg

    with psycopg.connect(url, connect_timeout=5) as connection:
        yield connection


def initialize():
    if not os.getenv("DA4_DATABASE_URL", "").strip():
        return
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS movie_favorites (
                account_id text NOT NULL,
                movie_id bigint NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (account_id, movie_id)
            )
        """)


def list_ids(account_id):
    with connect() as db:
        return [row[0] for row in db.execute("""
            SELECT movie_id FROM movie_favorites
            WHERE account_id = %s ORDER BY created_at, movie_id
        """, (account_id,))]


def add(account_id, movie_id):
    with connect() as db:
        # Serialize changes for this account so concurrent saves respect the limit.
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (account_id,))
        count, already_saved = db.execute("""
            SELECT count(*), coalesce(bool_or(movie_id = %s), false)
            FROM movie_favorites WHERE account_id = %s
        """, (movie_id, account_id)).fetchone()
        if already_saved:
            return
        if count >= MAX_FAVORITES:
            raise FavoritesFull
        db.execute("""
            INSERT INTO movie_favorites (account_id, movie_id) VALUES (%s, %s)
            ON CONFLICT (account_id, movie_id) DO NOTHING
        """, (account_id, movie_id))


def remove(account_id, movie_id):
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (account_id,))
        db.execute("DELETE FROM movie_favorites WHERE account_id = %s AND movie_id = %s",
                   (account_id, movie_id))
