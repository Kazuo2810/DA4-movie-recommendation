"""Account-owned snapshots of successful movie searches and recommendations."""
import json
import os
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from . import auth, favorites

router = APIRouter(prefix="/api/history", tags=["History"])


class HistoryEntry(BaseModel):
    event_id: UUID
    type: Literal["search", "movie", "user", "favorites"]
    label: str = Field(min_length=1, max_length=300)
    items: list[dict] = Field(max_length=50)


def initialize():
    if not os.getenv("DA4_DATABASE_URL"):
        return
    with favorites.connect() as db:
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


@router.get("")
def list_history(response: Response, user=Depends(auth.current_user)):
    response.headers["Cache-Control"] = "private, no-store"
    with favorites.connect() as db:
        owner = favorites.user_id(db, user["id"])
        rows = db.execute("""
            SELECT event_id, created_at, payload FROM movie_activity
            WHERE da4_user_id = %s ORDER BY created_at DESC, event_id DESC LIMIT 100
        """, (owner,)).fetchall()
    return {"items": [{**payload, "event_id": str(event), "created_at": created.isoformat()}
                      for event, created, payload in rows]}


@router.post("", dependencies=[Depends(auth.browser_write)])
def save_history(entry: HistoryEntry, user=Depends(auth.current_user)):
    payload = entry.model_dump(mode="json")
    encoded = json.dumps(payload, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > 100_000:
        raise HTTPException(422, "Kết quả lịch sử quá lớn.")
    with favorites.connect() as db:
        owner = favorites.user_id(db, user["id"])
        db.execute("""
            INSERT INTO movie_activity (da4_user_id, event_id, payload)
            VALUES (%s, %s, %s::jsonb) ON CONFLICT DO NOTHING
        """, (owner, entry.event_id, encoded))
        db.execute("""
            DELETE FROM movie_activity WHERE da4_user_id = %s AND event_id NOT IN (
                SELECT event_id FROM movie_activity WHERE da4_user_id = %s
                ORDER BY created_at DESC, event_id DESC LIMIT 100
            )
        """, (owner, owner))
    return {"ok": True}


@router.delete("", dependencies=[Depends(auth.browser_write)])
def clear_history(user=Depends(auth.current_user)):
    with favorites.connect() as db:
        owner = favorites.user_id(db, user["id"])
        db.execute("DELETE FROM movie_activity WHERE da4_user_id = %s", (owner,))
    return {"ok": True}


@router.delete("/{event_id}", dependencies=[Depends(auth.browser_write)])
def delete_history(event_id: UUID, user=Depends(auth.current_user)):
    with favorites.connect() as db:
        owner = favorites.user_id(db, user["id"])
        db.execute("DELETE FROM movie_activity WHERE da4_user_id = %s AND event_id = %s",
                   (owner, event_id))
    return {"ok": True}
