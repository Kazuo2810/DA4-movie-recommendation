"""PostgreSQL storage for DA4 favorites."""

import os

from .database import connect

MAX_FAVORITES = 5


class FavoritesFull(Exception):
    pass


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
