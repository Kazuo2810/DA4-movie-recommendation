import os
from uuid import uuid4

import pytest

from app import database, favorites, preferences


@pytest.mark.skipif(not os.getenv("DA4_TEST_DATABASE_URL"), reason="Requires disposable PostgreSQL")
def test_legacy_favorites_survive_pooled_migration(monkeypatch):
    monkeypatch.setenv("DA4_DATABASE_URL", os.environ["DA4_TEST_DATABASE_URL"])
    database.open_pool()
    try:
        with database.connect() as db:
            db.execute("""
                CREATE TABLE movie_favorites (
                    account_id text NOT NULL,
                    movie_id bigint NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (account_id, movie_id)
                )
            """)
            db.execute("INSERT INTO movie_favorites (account_id, movie_id) VALUES ('alice', 42)")
        database.initialize()
        database.initialize()
        assert database.check() == {"status": "ok"}
        assert favorites.list_ids("alice") == [42]
        assert favorites.list_ids("bob") == []
        from app import collections

        collections.update("alice", "Cuối tuần", 42, True)
        collections.update("alice", "Phim muốn xem", 42, True)
        collections.update("alice", "Cuối tuần", 42, True)
        assert collections.list_movies("alice") == [("Cuối tuần", 42), ("Phim muốn xem", 42)]
        assert collections.list_movies("bob") == []
        collections.update("bob", "Cuối tuần", 42, False)
        assert len(collections.list_movies("alice")) == 2
        collections.update("alice", "Cuối tuần", 42, False)
        assert collections.list_movies("alice") == [("Phim muốn xem", 42)]
        favorites.add("bob", 42)
        favorites.remove("alice", 42)
        assert favorites.list_ids("bob") == [42]
        assert favorites.list_ids("alice") == []
        preferences.save("alice", 42, preferences.Feedback(action="rating", value=5))
        preferences.save("alice", 42, preferences.Feedback(action="watched", value=1))
        assert preferences.profile("alice") == {"movie_ids": [42], "weights": {42: 5}, "excluded": [42]}
        assert preferences.get("bob") == []
        preferences.save("alice", 42, preferences.Feedback(action="watched", value=0))
        assert preferences.profile("alice")["excluded"] == []
        from app.admin import delete_selected

        event = uuid4()
        with database.connect() as db:
            alice = favorites.user_id(db, "alice")
            bob = favorites.user_id(db, "bob")
            db.execute("""
                INSERT INTO movie_activity (da4_user_id, event_id, payload)
                VALUES (%s, %s, '{}'::jsonb), (%s, %s, '{}'::jsonb)
            """, (alice, event, bob, event))
            assert delete_selected(db, {(alice, event)}) == 1
            assert db.execute("SELECT da4_user_id FROM movie_activity").fetchall() == [(bob,)]
    finally:
        database.close_pool()
