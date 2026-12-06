"""Account-scoped watchlist and named movie collections."""

from .database import connect
from .favorites import user_id


class CollectionFull(Exception):
    pass


def list_movies(subject):
    with connect() as db:
        owner = user_id(db, subject)
        return db.execute("""
            SELECT collection_name, movie_id FROM movie_collections
            WHERE da4_user_id = %s ORDER BY collection_name, created_at DESC, movie_id
        """, (owner,)).fetchall()


def update(subject, name, movie_id, save):
    with connect() as db:
        owner = user_id(db, subject)
        # The user mapping write acquires a row lock for this account.
        key = (owner, name, movie_id)
        if not save:
            db.execute("""DELETE FROM movie_collections WHERE
                       da4_user_id = %s AND collection_name = %s AND movie_id = %s""", key)
            return
        count, already_saved = db.execute("""
            SELECT count(*), coalesce(bool_or(collection_name = %s AND movie_id = %s), false)
            FROM movie_collections WHERE da4_user_id = %s
        """, (name, movie_id, owner)).fetchone()
        if already_saved:
            return
        if count >= 150:
            raise CollectionFull
        db.execute("""INSERT INTO movie_collections (da4_user_id, collection_name, movie_id)
                   VALUES (%s, %s, %s) ON CONFLICT DO NOTHING""", key)
