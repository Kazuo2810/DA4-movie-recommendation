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
        db.execute("SELECT pg_advisory_xact_lock(4042026)")
        db.execute("""
            CREATE TABLE IF NOT EXISTS movie_favorites (
                account_id text NOT NULL,
                movie_id bigint NOT NULL,
                created_at timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (account_id, movie_id)
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS da4_users (
                id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                issuer text NOT NULL,
                subject text NOT NULL,
                UNIQUE (issuer, subject)
            )
        """)
        db.execute("ALTER TABLE movie_favorites ADD COLUMN IF NOT EXISTS da4_user_id bigint REFERENCES da4_users(id)")
        issuer = os.getenv("AUTH_SERVICE_URL", "https://shared-auth-1cvp.onrender.com").rstrip("/")
        db.execute("""
            INSERT INTO da4_users (issuer, subject)
            SELECT %s, account_id FROM movie_favorites
            ON CONFLICT (issuer, subject) DO NOTHING
        """, (issuer,))
        db.execute("""
            UPDATE movie_favorites f SET da4_user_id = u.id
            FROM da4_users u WHERE f.da4_user_id IS NULL
            AND u.issuer = %s AND u.subject = f.account_id
        """, (issuer,))
        db.execute("ALTER TABLE movie_favorites ALTER COLUMN da4_user_id SET NOT NULL")
        db.execute("ALTER TABLE movie_favorites DROP CONSTRAINT IF EXISTS movie_favorites_pkey")
        db.execute("ALTER TABLE movie_favorites ADD PRIMARY KEY (da4_user_id, movie_id)")


def user_id(db, subject):
    issuer = os.getenv("AUTH_SERVICE_URL", "https://shared-auth-1cvp.onrender.com").rstrip("/")
    return db.execute("""
        INSERT INTO da4_users (issuer, subject) VALUES (%s, %s)
        ON CONFLICT (issuer, subject) DO UPDATE SET subject = EXCLUDED.subject
        RETURNING id
    """, (issuer, subject)).fetchone()[0]



def list_ids(account_id):
    with connect() as db:
        subject = account_id
        account_id = user_id(db, subject)
        return [row[0] for row in db.execute("""
            SELECT movie_id FROM movie_favorites
            WHERE da4_user_id = %s ORDER BY created_at, movie_id
        """, (account_id,))]


def add(account_id, movie_id):
    with connect() as db:
        subject = account_id
        account_id = user_id(db, subject)
        # Serialize changes for this account so concurrent saves respect the limit.
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (str(account_id),))
        count, already_saved = db.execute("""
            SELECT count(*), coalesce(bool_or(movie_id = %s), false)
            FROM movie_favorites WHERE da4_user_id = %s
        """, (movie_id, account_id)).fetchone()
        if already_saved:
            return
        if count >= MAX_FAVORITES:
            raise FavoritesFull
        db.execute("""
            INSERT INTO movie_favorites (account_id, da4_user_id, movie_id) VALUES (%s, %s, %s)
            ON CONFLICT (da4_user_id, movie_id) DO NOTHING
        """, (subject, account_id, movie_id))


def remove(account_id, movie_id):
    with connect() as db:
        subject = account_id
        account_id = user_id(db, subject)
        db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (str(account_id),))
        db.execute("DELETE FROM movie_favorites WHERE da4_user_id = %s AND movie_id = %s",
                   (account_id, movie_id))
