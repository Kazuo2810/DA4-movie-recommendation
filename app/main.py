from __future__ import annotations

import os
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .recommender import MovieRecommender
from . import auth, favorites

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"

app = FastAPI(
    title="DA4 - Movie Recommendation System",
    description="Hybrid movie recommendations using MovieLens latest-small.",
    version="1.0.0",
)

app.include_router(auth.router)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
recommender = None


@app.on_event("startup")
def load_model():
    global recommender
    recommender = MovieRecommender()
    favorites.initialize()


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {
        "status": "ok" if recommender is not None else "model_not_loaded",
        "service": "DA4 Movie Recommendation System",
        "model_loaded": recommender is not None,
    }


@app.get("/api/stats")
def stats():
    return recommender.stats()


@app.get("/api/popular")
def popular(limit: int = Query(12, ge=1, le=50)):
    return {"items": recommender.popular(limit)}


@app.get("/api/search")
def search(q: str = Query(..., min_length=1), limit: int = Query(12, ge=1, le=50)):
    return {"items": recommender.search(q, limit)}


@app.get("/api/recommend/user/{user_id}")
def recommend_user(user_id: int, limit: int = Query(10, ge=1, le=30)):
    try:
        return {"user_id": user_id, "items": recommender.recommend_for_user(user_id, limit)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/recommend/movie/{movie_id}")
def recommend_movie(movie_id: int, limit: int = Query(10, ge=1, le=30)):
    try:
        return {"movie_id": movie_id, "items": recommender.recommend_for_movie(movie_id, limit)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def favorites_enabled():
    if not os.getenv("DA4_DATABASE_URL", "").strip():
        raise HTTPException(503, "DA4 chưa được cấu hình PostgreSQL.")


@app.get("/api/favorites", dependencies=[Depends(favorites_enabled)])
def list_favorites(response: Response, user=Depends(auth.current_user)):
    response.headers["Cache-Control"] = "private, no-store"
    return {"items": [recommender.movie_details(movie_id) for movie_id in favorites.list_ids(user["id"])
                      if movie_id in recommender.movie_to_idx]}


@app.put("/api/favorites/{movie_id}", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
def add_favorite(movie_id: int, user=Depends(auth.current_user)):
    if movie_id not in recommender.movie_to_idx:
        raise HTTPException(404, "Không tìm thấy phim.")
    try:
        favorites.add(user["id"], movie_id)
    except favorites.FavoritesFull as exc:
        raise HTTPException(409, "Bạn có thể lưu tối đa 5 phim yêu thích.") from exc
    return {"ok": True}


@app.delete("/api/favorites/{movie_id}", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
def remove_favorite(movie_id: int, user=Depends(auth.current_user)):
    favorites.remove(user["id"], movie_id)
    return {"ok": True}
