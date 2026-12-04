"""Store account-specific feedback without modifying the MovieLens data."""
from typing import Literal

from pydantic import BaseModel

from . import database, favorites


class Feedback(BaseModel):
    action: Literal["rating", "watched", "hidden"]
    value: Literal[0, 1, 2, 3, 4, 5]


def save(subject, movie_id, feedback):
    if feedback.action == "rating":
        column, value = "rating", feedback.value or None
    else:
        column, value = feedback.action, bool(feedback.value)
    # The column is selected from the Feedback literal, never taken from free text.
    from psycopg import sql

    field = sql.Identifier(column)
    with database.connect() as db:
        owner = favorites.user_id(db, subject)
        db.execute(sql.SQL("""
            INSERT INTO movie_preferences (da4_user_id, movie_id, {field})
            VALUES (%s, %s, %s)
            ON CONFLICT (da4_user_id, movie_id) DO UPDATE
            SET {field} = EXCLUDED.{field}, updated_at = now()
        """).format(field=field), (owner, movie_id, value))


def get(subject):
    with database.connect() as db:
        owner = favorites.user_id(db, subject)
        rows = db.execute("""
            SELECT movie_id, rating, watched, hidden FROM movie_preferences
            WHERE da4_user_id = %s AND (rating IS NOT NULL OR watched OR hidden)
            ORDER BY updated_at DESC, movie_id
        """, (owner,))
        return [{"movie_id": mid, "rating": rating, "watched": watched, "hidden": hidden}
                for mid, rating, watched, hidden in rows]


def profile(subject):
    feedback = get(subject)
    excluded = [row["movie_id"] for row in feedback
                if row["watched"] or row["hidden"] or row["rating"] in (1, 2)]
    weights = {
        row["movie_id"]: row["rating"] for row in feedback
        if (row["rating"] or 0) >= 3 and not row["hidden"]
    }
    rejected = {row["movie_id"] for row in feedback if row["hidden"] or row["rating"] in (1, 2)}
    saved = (mid for mid in favorites.list_ids(subject) if mid not in rejected)
    seeds = list(dict.fromkeys([*weights, *saved]))[:20]
    return {
        "movie_ids": seeds,
        "weights": {mid: weights[mid] for mid in seeds if mid in weights},
        "excluded": excluded,
    }
