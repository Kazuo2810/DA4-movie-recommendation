from __future__ import annotations

import os
import json
from asyncio import gather
from itertools import zip_longest
from pathlib import Path
from random import choice
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles

from .model_api import get_model
from . import model_api
from . import admin, auth, database, favorites, history, preferences, collections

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
app.include_router(admin.router)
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
    if path == "/api/recommend/personalized" and result.status_code in (404, 409):
        raise HTTPException(503, "Model API chưa có phiên bản hỗ trợ chế độ gợi ý này.")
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


@app.get("/api/evaluation/adaptive")
def adaptive_report():
    return json.loads((ROOT / "reports" / "adaptive_cold_start.json").read_text(encoding="utf-8"))


@app.get("/api/evaluation")
async def evaluation():
    report_url = os.getenv("DA4_EVALUATION_URL", "").strip()
    if report_url:
        try:
            response = await app.state.model_client.get(report_url)
            response.raise_for_status()
            report = response.json()
            if not isinstance(report, dict) or not isinstance(report.get("metrics"), dict):
                raise ValueError("Invalid evaluation report")
            return report
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(503, "Chưa tải được báo cáo đánh giá của phiên bản mô hình hiện tại.") from exc
    return json.loads((ROOT / "reports" / "evaluation_latest_small.json").read_text(encoding="utf-8"))


@app.get("/api/recommend/compare/{movie_id}")
async def compare_movie(movie_id: int):
    if MODEL_API_URL:
        return await model_request(f"/api/recommend/compare/{movie_id}")
    return await run_in_threadpool(model_api.compare_movie, movie_id)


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
    database.open_pool()
    try:
        database.initialize()
    except Exception:
        database.close_pool()
        raise
    app.state.model_client = httpx.AsyncClient(timeout=httpx.Timeout(55, connect=5))


@app.on_event("shutdown")
async def close_clients():
    try:
        await app.state.model_client.aclose()
    finally:
        await run_in_threadpool(database.close_pool)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/guest", include_in_schema=False)
def guest_page():
    return RedirectResponse("/#discover", status_code=303)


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

    database_check = await run_in_threadpool(database.check)
    database_ok = database_check["status"] == "ok"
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
    if not database.configured():
        raise HTTPException(503, "DA4 chưa được cấu hình PostgreSQL.")


@app.get("/api/favorites", dependencies=[Depends(favorites_enabled)])
async def list_favorites(response: Response, user=Depends(auth.current_user)):
    response.headers["Cache-Control"] = "private, no-store"
    movie_ids = await run_in_threadpool(favorites.list_ids, user["id"])
    if not movie_ids:
        return {"items": []}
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
        await run_in_threadpool(favorites.add, user["id"], movie_id)
    except favorites.FavoritesFull as exc:
        raise HTTPException(409, "Bạn có thể lưu tối đa 5 phim yêu thích.") from exc
    return {"ok": True}


@app.delete("/api/favorites/{movie_id}", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
def remove_favorite(movie_id: int, user=Depends(auth.current_user)):
    favorites.remove(user["id"], movie_id)
    return {"ok": True}


@app.get("/api/preferences", dependencies=[Depends(favorites_enabled)])
def list_preferences(response: Response, user=Depends(auth.current_user)):
    response.headers["Cache-Control"] = "private, no-store"
    return {"items": preferences.get(user["id"])}


@app.put("/api/preferences/{movie_id}", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
async def save_preference(movie_id: int, feedback: preferences.Feedback, user=Depends(auth.current_user)):
    if feedback.action != "rating" and feedback.value > 1:
        raise HTTPException(422, "Trạng thái phim chỉ nhận giá trị 0 hoặc 1.")
    await movie_details(movie_id)
    await run_in_threadpool(preferences.save, user["id"], movie_id, feedback)
    return {"ok": True}


@app.get("/api/recommend/personalized", dependencies=[Depends(favorites_enabled)])
async def personalized(response: Response, explore: bool = False,
                       method: Literal["hybrid", "adjusted", "hybrid_tuned", "adaptive"] = "hybrid",
                       diversity: Literal["near", "balanced", "wide"] | None = None,
                       user=Depends(auth.current_user)):
    response.headers["Cache-Control"] = "private, no-store"
    profile = await run_in_threadpool(preferences.profile, user["id"])
    profile.update(explore=explore, method=method)
    if diversity is not None:
        profile["diversity"] = diversity
    if MODEL_API_URL:
        return await model_request("/api/recommend/personalized", method="POST", payload=profile)
    return model_api.recommend_personalized(model_api.PersonalizedSeeds(**profile), limit=12)


@app.post("/api/recommend/discover")
async def discover_recommendations(seeds: model_api.FavoriteSeeds):
    seeds = model_api.PersonalizedSeeds(movie_ids=seeds.movie_ids, method=seeds.method, explore=seeds.explore)
    if MODEL_API_URL:
        return await model_request("/api/recommend/personalized", method="POST", payload=seeds.model_dump(mode="json"))
    return model_api.recommend_personalized(seeds, limit=12)

class TasteProfile(BaseModel):
    movie_ids: list[int] = Field(default_factory=list, max_length=5)
    genres: list[Annotated[str, Field(min_length=1, max_length=40)]] = Field(
        default_factory=list, max_length=3
    )


class GroupProfiles(BaseModel):
    members: list[Annotated[list[int], Field(min_length=1, max_length=5)]] = Field(
        min_length=2, max_length=5
    )
    strategy: Literal["average", "balanced"] = "balanced"


class MoviePick(TasteProfile):
    decade: int | None = Field(None, ge=1870, le=2100, multiple_of=10)
    excluded: list[int] = Field(default_factory=list, max_length=10000)
    previous: int | None = None


async def taste_candidates(movie_ids, limit=30):
    seeds = model_api.PersonalizedSeeds(movie_ids=movie_ids)
    if MODEL_API_URL:
        data = await model_request("/api/recommend/personalized", method="POST",
                                   params={"limit": limit}, payload=seeds.model_dump(mode="json"))
    else:
        data = await run_in_threadpool(model_api.recommend_personalized, seeds, limit)
    return data["items"]


def matching_genres(movie, genres):
    return len(set(genres).intersection(movie["genres"].split("|")))


@app.post("/api/recommend/taste")
async def recommend_taste(profile: TasteProfile):
    if not profile.movie_ids and not profile.genres:
        raise HTTPException(422, "Hãy chọn ít nhất một thể loại hoặc phim.")
    if profile.movie_ids:
        movies = await taste_candidates(profile.movie_ids)
        movies.sort(key=lambda movie: matching_genres(movie, profile.genres), reverse=True)
    else:
        catalogs = await gather(*(discover_catalog(genre, None, "popular", 1, 12)
                                  for genre in dict.fromkeys(profile.genres)))
        movies_by_id = {}
        for rows in zip_longest(*(catalog["items"] for catalog in catalogs)):
            for movie in rows:
                if movie is not None:
                    movies_by_id.setdefault(movie["movieId"], movie)
        movies = list(movies_by_id.values())
    return {"items": movies[:12]}


@app.post("/api/recommend/group")
async def recommend_group(profile: GroupProfiles):
    member_rankings = await gather(*(taste_candidates(ids) for ids in profile.members))
    scores = [{movie["movieId"]: movie["recommendation_score"] for movie in ranking}
              for ranking in member_rankings]
    selected = {movie_id for ids in profile.members for movie_id in ids}
    candidates = {movie["movieId"]: movie for ranking in member_rankings for movie in ranking
                  if movie["movieId"] not in selected}

    def individual_scores(movie_id):
        return [scores_by_id.get(movie_id, 0) for scores_by_id in scores]

    def group_score(movie_id):
        individual = individual_scores(movie_id)
        average = sum(individual) / len(individual)
        return (min(individual), average) if profile.strategy == "balanced" else (average,)

    label = ("Ưu tiên mức phù hợp của thành viên ít được đáp ứng nhất"
             if profile.strategy == "balanced" else "Ưu tiên điểm trung bình của cả nhóm")
    ranked = sorted(candidates, key=group_score, reverse=True)[:12]
    return {"items": [{**candidates[mid], "recommendation_score": round(group_score(mid)[-1], 4),
                       "reasons": [label], "member_scores": individual_scores(mid)} for mid in ranked]}


@app.post("/api/recommend/pick")
async def pick_movie(profile: MoviePick):
    excluded = {*profile.excluded, *profile.movie_ids}
    genres = list(dict.fromkeys(profile.genres))

    def matches(movie):
        if movie["movieId"] in excluded:
            return False
        if genres and not matching_genres(movie, genres):
            return False
        if profile.decade is None:
            return True
        title = movie["title"].rstrip()
        year = title[-5:-1]
        return title.endswith(")") and year.isdigit() and int(year) // 10 * 10 == profile.decade

    candidates = []
    if profile.movie_ids:
        candidates = [movie for movie in await taste_candidates(profile.movie_ids) if matches(movie)]
    if not candidates:
        remaining = genres or [""]
        available = {}
        for page in range(1, 1001):
            catalogs = await gather(*(discover_catalog(genre, profile.decade, "popular", page, 24)
                                      for genre in remaining))
            for rows in zip_longest(*(catalog["items"] for catalog in catalogs)):
                for movie in rows:
                    if movie is not None and matches(movie):
                        available.setdefault(movie["movieId"], movie)
            remaining = [genre for genre, catalog in zip(remaining, catalogs)
                         if catalog["items"] and page * 24 < catalog["total"]]
            if len(available) >= 12 or not remaining:
                break
        candidates = list(available.values())
    alternatives = [movie for movie in candidates if movie["movieId"] != profile.previous]
    return {"items": [choice((alternatives or candidates)[:12])] if candidates else []}


class CollectionMovie(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    movie_id: int = Field(gt=0)


@app.get("/api/collections", dependencies=[Depends(favorites_enabled)])
async def saved_collections(response: Response, user=Depends(auth.current_user)):
    response.headers["Cache-Control"] = "private, no-store"
    rows = await run_in_threadpool(collections.list_movies, user["id"])
    ids = list(dict.fromkeys(movie_id for _, movie_id in rows))
    if MODEL_API_URL:
        pages = await gather(*(model_request("/api/movies/batch", method="POST",
                                             payload={"movie_ids": ids[start:start + 30]})
                               for start in range(0, len(ids), 30)))
        movies = {movie["movieId"]: movie for page in pages for movie in page["items"]}
    else:
        movies = {mid: recommender.movie_details(mid) for mid in ids if mid in recommender.movie_to_idx}
    groups = {}
    for name, movie_id in rows:
        if movie_id in movies:
            groups.setdefault(name, []).append(movies[movie_id])
    return {"items": [{"name": name, "movies": movies} for name, movies in groups.items()]}


@app.put("/api/collections", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
@app.delete("/api/collections", dependencies=[Depends(auth.browser_write), Depends(favorites_enabled)])
async def update_collection(request: Request, entry: CollectionMovie, user=Depends(auth.current_user)):
    name = entry.name.strip()
    if not name:
        raise HTTPException(422, "Hãy nhập tên bộ sưu tập.")
    if request.method == "PUT":
        await movie_details(entry.movie_id)
    try:
        await run_in_threadpool(collections.update, user["id"], name, entry.movie_id, request.method == "PUT")
    except collections.CollectionFull as exc:
        raise HTTPException(409, "Bạn có thể lưu tối đa 150 mục trong các bộ sưu tập.") from exc
    return {"ok": True}
