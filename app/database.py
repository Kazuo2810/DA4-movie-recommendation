"""DA4 PostgreSQL connection lifecycle, schema migrations and readiness."""

import os
from contextlib import contextmanager

from psycopg_pool import ConnectionPool

_pool = None


def configured():
    return bool(os.getenv("DA4_DATABASE_URL", "").strip())


def open_pool():
    global _pool
    if configured():
        _pool = ConnectionPool(
            os.environ["DA4_DATABASE_URL"].strip(),
            min_size=0,
            max_size=4,
            timeout=5,
            kwargs={"connect_timeout": 5},
            open=True,
        )


def close_pool():
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def connect():
    if _pool is None:
        raise RuntimeError("DA4 PostgreSQL pool is unavailable")
    with _pool.connection() as connection:
        yield connection


def initialize():
    if not configured():
        return
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(4042026)")
        db.execute("""
            CREATE TABLE IF NOT EXISTS da4_schema_migrations (
                version integer PRIMARY KEY
            )
        """)
        for version, migration in ((1, _migrate_accounts), (2, _migrate_preferences), (3, _migrate_collections)):
            if not db.execute(
                "SELECT 1 FROM da4_schema_migrations WHERE version = %s", (version,)
            ).fetchone():
                migration(db)
                db.execute("INSERT INTO da4_schema_migrations (version) VALUES (%s)", (version,))


def _migrate_collections(db):
    db.execute("""
        CREATE TABLE movie_collections (
            da4_user_id bigint NOT NULL REFERENCES da4_users(id),
            collection_name text NOT NULL,
            movie_id bigint NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (da4_user_id, collection_name, movie_id)
        )
    """)


def _migrate_preferences(db):
    db.execute("""
        CREATE TABLE movie_preferences (
            da4_user_id bigint NOT NULL REFERENCES da4_users(id),
            movie_id bigint NOT NULL,
            rating smallint CHECK (rating BETWEEN 1 AND 5),
            watched boolean NOT NULL DEFAULT false,
            hidden boolean NOT NULL DEFAULT false,
            updated_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (da4_user_id, movie_id)
        )
    """)
    db.execute("""
        CREATE INDEX movie_preferences_recent
        ON movie_preferences (da4_user_id, updated_at DESC, movie_id)
    """)


def _migrate_accounts(db):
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
        SELECT %s, account_id FROM movie_favorites WHERE da4_user_id IS NULL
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
    db.execute("""
        CREATE TABLE IF NOT EXISTS movie_activity (
            da4_user_id bigint NOT NULL REFERENCES da4_users(id),
            event_id uuid NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            payload jsonb NOT NULL,
            PRIMARY KEY (da4_user_id, event_id)
        )
    """)
    db.execute("""
        CREATE INDEX IF NOT EXISTS movie_activity_recent
        ON movie_activity (da4_user_id, created_at DESC)
    """)


def check():
    if not configured():
        return {"status": "not_configured"}
    try:
        with connect() as db:
            tables = db.execute("""
                SELECT
                    to_regclass('public.da4_users') IS NOT NULL,
                    to_regclass('public.movie_favorites') IS NOT NULL,
                    to_regclass('public.movie_activity') IS NOT NULL,
                    to_regclass('public.movie_preferences') IS NOT NULL,
                    to_regclass('public.movie_collections') IS NOT NULL
            """).fetchone()
        return {"status": "ok" if all(tables) else "schema_missing"}
    except Exception:
        return {"status": "unreachable"}
