from __future__ import annotations

import os
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .model_api import get_model
from . import model_api
from . import auth, favorites, history

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"

app = FastAPI(
    title="DA4 - Movie Recommendation System",
    description="Hybrid movie recommendations using MovieLens latest-small.",
    version="1.1.0",
)

app.include_router(history.router)
app.include_router(auth.router)
app.include_router(auth.oauth_router)
MODEL_API_URL = os.getenv("DA4_MODEL_API_URL", "").rstrip("/")


async def model_request(path, *, method="GET", params=None, payload=None):
    """Authenticated server-to-server request; remote mode never falls back locally."""
    model_api_token = os.getenv("DA4_MODEL_API_TOKEN", "").strip()
    if not model_api_token:
        raise HTTPException(503, "DA4 chưa cấu hình xác thực với Model API.")
    try:
        result = await app.state.model_client.request(
            method, MODEL_API_URL + path, params=params, json=payload,
            headers={"X-Model-API-Key": model_api_token},
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "API mô hình phản hồi quá thời gian.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(503, "API mô hình chưa phản hồi.") from exc
    if result.status_code >= 500:
        raise HTTPException(502, "API mô hình đang gặp lỗi.")
    if not 200 <= result.status_code < 300:
        raise HTTPException(result.status_code if 400 <= result.status_code < 500 else 502,
                            "API mô hình từ chối yêu cầu.")
    try:
        data = result.json()
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        if path in {"/api/popular", "/api/search", "/api/catalog", "/api/movies/batch"} or path.startswith("/api/recommend/"):
            if not isinstance(data.get("items"), list):
                raise ValueError("Expected items array")
        return data
    except ValueError as exc:
        raise HTTPException(502, "API mô hình trả về dữ liệu không hợp lệ.") from exc


@app.get("/api/recommend/user/{user_id:int}")
@app.get("/api/recommend/movie/{movie_id:int}")
@app.post("/api/recommend/favorites")
async def forward_recommendation(request: Request):
    if MODEL_API_URL:
        try:
            payload = await request.json() if request.method == "POST" else None
        except ValueError as exc:
            raise HTTPException(422, "Dữ liệu JSON không hợp lệ.") from exc
        return await model_request(request.url.path, method=request.method,
                                   params=request.query_params, payload=payload)
    if request.method == "POST":
        try:
            seeds = model_api.FavoriteSeeds.model_validate(await request.json())
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, "Danh sách phim không hợp lệ.") from exc
        return model_api.recommend_favorites(seeds, limit=_limit(request, 12, 30))
    limit = _limit(request, 10, 30)
    if "user_id" in request.path_params:
        return model_api.recommend_user(request.path_params["user_id"], limit)
    return model_api.recommend_movie(request.path_params["movie_id"], limit)


def _limit(request, default, maximum):
    try:
        value = int(request.query_params.get("limit", default))
    except ValueError as exc:
        raise HTTPException(422, "limit không hợp lệ.") from exc
    if not 1 <= value <= maximum:
        raise HTTPException(422, "limit ngoài phạm vi cho phép.")
    return value


app.mount("/static", StaticFiles(directory=STATIC), name="static")
recommender = None


@app.on_event("startup")
def load_model():
    global recommender
    recommender = None if MODEL_API_URL else get_model()
    favorites.initialize()
    history.initialize()
    app.state.model_client = httpx.AsyncClient(timeout=httpx.Timeout(55, connect=5))


@app.on_event("shutdown")
async def close_clients():
    await app.state.model_client.aclose()


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/health")
async def health():
    """Readiness report for the web app, remote model API and DA4 PostgreSQL."""
    model_check = {"status": "not_configured"}
    if MODEL_API_URL:
        try:
            remote = await model_request("/health")
            model_ok = remote.get("status") == "ok" and remote.get("model_loaded") is True
            model_check = {
                "status": "ok" if model_ok else "unhealthy",
                "model_version": remote.get("model_version"),
            }
        except HTTPException as exc:
            model_ok = False
            model_check = {"status": "unhealthy", "http_status": exc.status_code}
    else:
        model_ok = recommender is not None
        model_check = {"status": "ok" if model_ok else "unhealthy", "mode": "local"}

    database_check = {"status": "not_configured"}
    database_ok = False
    if os.getenv("DA4_DATABASE_URL", "").strip():
        try:
            with favorites.connect() as db:
                tables = db.execute("""
                    SELECT
                        to_regclass('public.da4_users') IS NOT NULL,
                        to_regclass('public.movie_favorites') IS NOT NULL,
                        to_regclass('public.movie_activity') IS NOT NULL
                """).fetchone()
            database_ok = all(tables)
            database_check = {
                "status": "ok" if database_ok else "schema_missing",
                "required_tables": ["da4_users", "movie_favorites", "movie_activity"],
            }
        except Exception:
            database_check = {"status": "unreachable"}
    ready = model_ok and database_ok
    return {
        "status": "ok" if ready else "degraded",
        "ready": ready,
        "service": "DA4 Movie Recommendation System",
        "mode": "remote" if MODEL_API_URL else "local",
        "model_loaded": model_ok,
        "checks": {"model_api": model_check, "postgresql": database_check},
    }


@app.get("/api/stats")
async def stats():
    return await model_request("/api/stats") if MODEL_API_URL else recommender.stats()


@app.get("/api/popular")
async def popular(limit: int = Query(12, ge=1, le=50)):
    return await model_request("/api/popular", params={"limit": limit}) if MODEL_API_URL else {"items": recommender.popular(limit)}


@app.get("/api/search")
async def search(q: str = Query(..., min_length=1, max_length=200), limit: int = Query(12, ge=1, le=50)):
    return await model_request("/api/search", params={"q": q, "limit": limit}) if MODEL_API_URL else {"items": recommender.search(q, limit)}


@app.get("/api/catalog/options")
async def catalog_options():
    return await model_request("/api/catalog/options") if MODEL_API_URL else recommender.catalog_options()


@app.get("/api/catalog")
async def discover_catalog(genre: str = Query("", max_length=40),
    decade: int | None = Query(None, ge=1870, le=2100, multiple_of=10),
    order: str = Query("popular", pattern="^(popular|rated|newest|random)$"),
    page: int = Query(1, ge=1, le=1000), limit: int = Query(12, ge=1, le=24)):
    if MODEL_API_URL:
        params = {"genre": genre, "order": order, "page": page, "limit": limit}
        if decade is not None:
            params["decade"] = decade
        return await model_request("/api/catalog", params=params)
    return recommender.discover(genre, decade, order, page, limit)


async def movie_details(movie_id):
    if MODEL_API_URL:
        return await model_request(f"/api/movies/{movie_id}")
    if movie_id not in recommender.movie_to_idx:
        raise HTTPException(404, "Không tìm thấy phim.")
    return recommender.movie_details(movie_id)


def favorites_enabled():
    if not os.getenv("DA4_DATABASE_URL", "").strip():
        raise HTTPException(503, "DA4 chưa được cấu hình PostgreSQL.")


@app.get("/api/favorites", dependencies=[Depends(favorites_enabled)])
async def list_favorites(response: Response, user=Depends(auth.current_user)):
    response.headers["Cache-Control"] = "private, no-store"
    movie_ids = favorites.list_ids(user["id"])
    if MODEL_API_URL:
        return await model_request("/api/movies/batch", method="POST",
                                   payload={"movie_ids": movie_ids})
    items = [recommender.movie_details(movie_id) for movie_id in movie_ids
             if movie_id in recommender.movie_to_idx]
    return {"items": items}


@app.put("/api/favorites/{movie_id}", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
async def add_favorite(movie_id: int, user=Depends(auth.current_user)):
    await movie_details(movie_id)
    try:
        favorites.add(user["id"], movie_id)
    except favorites.FavoritesFull as exc:
        raise HTTPException(409, "Bạn có thể lưu tối đa 5 phim yêu thích.") from exc
    return {"ok": True}


@app.delete("/api/favorites/{movie_id}", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
def remove_favorite(movie_id: int, user=Depends(auth.current_user)):
    favorites.remove(user["id"], movie_id)
    return {"ok": True}
