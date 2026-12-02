from __future__ import annotations

import os

import httpx
from pathlib import Path
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .model_api import get_model, router as model_router
from . import auth, favorites

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"

app = FastAPI(
    title="DA4 - Movie Recommendation System",
    description="Hybrid movie recommendations using MovieLens latest-small.",
    version="1.0.0",
)

app.include_router(auth.router)
MODEL_API_URL = os.getenv("DA4_MODEL_API_URL", "").rstrip("/")

if MODEL_API_URL:
    @app.get("/api/recommend/user/{user_id:int}")
    @app.get("/api/recommend/movie/{movie_id:int}")
    @app.post("/api/recommend/favorites")
    async def forward_recommendation(request: Request):
        try:
            async with httpx.AsyncClient(timeout=55) as client:
                result = await client.request(
                    request.method, MODEL_API_URL + request.url.path,
                    params=request.query_params, content=await request.body(),
                    headers={"Content-Type": "application/json"},
                )
        except httpx.RequestError as exc:
            raise HTTPException(503, "API gợi ý chưa phản hồi.") from exc
        return Response(content=result.content, status_code=result.status_code,
                        media_type="application/json")
else:
    app.include_router(model_router)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
recommender = None


@app.on_event("startup")
def load_model():
    global recommender
    recommender = get_model()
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


@app.get("/api/catalog/options")
def catalog_options():
    return recommender.catalog_options()


@app.get("/api/catalog")
def discover_catalog(
    genre: str = Query("", max_length=40),
    decade: int | None = Query(None, ge=1870, le=2100, multiple_of=10),
    order: str = Query("popular", pattern="^(popular|rated|newest|random)$"),
    page: int = Query(1, ge=1, le=1000),
    limit: int = Query(12, ge=1, le=24),
):
    return recommender.discover(genre, decade, order, page, limit)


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
