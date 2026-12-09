from contextlib import asynccontextmanager
from functools import lru_cache
import hashlib
import hmac
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

def require_service_auth(x_model_api_key: str = Header(default="", alias="X-Model-API-Key")):
    expected = os.getenv("MODEL_API_TOKEN", "").strip()
    if not expected:
        raise HTTPException(503, "Model API chưa được cấu hình service authentication.")
    if not x_model_api_key or not hmac.compare_digest(x_model_api_key, expected):
        raise HTTPException(401, "Model API service credential không hợp lệ.")


router = APIRouter(dependencies=[Depends(require_service_auth)])


@router.get("/api/stats")
def stats():
    return get_model().stats()


@router.get("/api/popular")
def popular(limit: int = Query(12, ge=1, le=50)):
    return {"items": get_model().popular(limit)}


@router.get("/api/search")
def search(q: str = Query(..., min_length=1, max_length=200), limit: int = Query(12, ge=1, le=50)):
    return {"items": get_model().search(q, limit)}


@router.get("/api/catalog/options")
def catalog_options():
    return get_model().catalog_options()


@router.get("/api/catalog")
def catalog(genre: str = Query("", max_length=40),
            decade: int | None = Query(None, ge=1870, le=2100, multiple_of=10),
            order: str = Query("popular", pattern="^(popular|rated|newest|random)$"),
            page: int = Query(1, ge=1, le=1000), limit: int = Query(12, ge=1, le=24)):
    return get_model().discover(genre, decade, order, page, limit)


class MovieIds(BaseModel):
    movie_ids: list[int] = Field(max_length=50)


@router.post("/api/movies/batch")
def movie_batch(payload: MovieIds):
    model = get_model()
    return {"items": [model.movie_details(movie_id) for movie_id in payload.movie_ids
                      if movie_id in model.movie_to_idx]}


@router.get("/api/movies/{movie_id}")
def movie_details(movie_id: int):
    model = get_model()
    if movie_id not in model.movie_to_idx:
        raise HTTPException(404, "Không tìm thấy phim.")
    return model.movie_details(movie_id)


def artifact_path():
    return Path(os.getenv(
        "MODEL_ARTIFACT_PATH",
        str(Path(__file__).resolve().parents[1] / "artifacts/movie_recommender.joblib"),
    ))


@lru_cache(maxsize=1)
def get_model():
    from .recommender import MovieRecommender

    return MovieRecommender(artifact_path())


class FavoriteSeeds(BaseModel):
    movie_ids: list[int] = Field(max_length=5)
    explore: bool = False
    method: Literal["hybrid", "adjusted", "hybrid_tuned", "adaptive", "svd"] = "hybrid"


class PersonalizedSeeds(BaseModel):
    diversity: Literal["near", "balanced", "wide"] | None = None
    movie_ids: list[int] = Field(max_length=20)
    weights: dict[int, Annotated[int, Field(ge=1, le=5)]] = Field(default_factory=dict, max_length=20)
    excluded: list[int] = Field(default_factory=list, max_length=9742)
    explore: bool = False
    method: Literal["hybrid", "adjusted", "hybrid_tuned", "adaptive", "svd"] = "hybrid"


@router.post("/api/recommend/personalized")
def recommend_personalized(seeds: PersonalizedSeeds, limit: int = Query(12, ge=1, le=30)):
    try:
        return {"items": get_model().recommend_from_favorites(
            seeds.movie_ids, limit, method=seeds.method, weights=seeds.weights,
            excluded=seeds.excluded, explore=seeds.explore, diversity=seeds.diversity, explain=True,
        )}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/api/recommend/compare/{movie_id}")
def compare_movie(movie_id: int):
    model = get_model()
    if movie_id not in model.movie_to_idx:
        raise HTTPException(404, "Không tìm thấy phim.")
    methods = ("collaborative", "content", "adjusted", "svd", "popularity", "hybrid", "hybrid_tuned", "adaptive")
    if model.svd_item_factors is None:
        methods = tuple(method for method in methods if method not in {"svd", "adaptive"})
    return {"items": [{"method": method, "movies": model.recommend_from_favorites(
        [movie_id], 10, method=method, explain=True
    )} for method in methods]}


@router.get("/api/recommend/user/{user_id}")
def recommend_user(user_id: int, limit: int = Query(10, ge=1, le=30)):
    try:
        return {"user_id": user_id, "items": get_model().recommend_for_user(user_id, limit)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/recommend/movie/{movie_id}")
def recommend_movie(movie_id: int, limit: int = Query(10, ge=1, le=30)):
    try:
        return {"movie_id": movie_id, "items": get_model().recommend_for_movie(movie_id, limit)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/recommend/favorites")
def recommend_favorites(seeds: FavoriteSeeds, limit: int = Query(12, ge=1, le=30)):
    return {"items": get_model().recommend_from_favorites(seeds.movie_ids, limit)}


@asynccontextmanager
async def lifespan(app):
    model = get_model()
    with artifact_path().open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    app.state.model_health = {
        "status": "ok",
        "model_loaded": True,
        "service": "da4-movie-model",
        "model_version": os.getenv("MODEL_VERSION", "bundled"),
        "artifact_sha256": digest,
        "catalog_size": len(model.movies),
        "adaptive_available": model.svd_item_factors is not None,
    }
    try:
        yield
    finally:
        app.state.model_health = None


app = FastAPI(title="DA4 Movie Model API", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
def health(request: Request):
    """Report the artifact loaded into memory at startup."""
    metadata = getattr(request.app.state, "model_health", None)
    if metadata is None:
        raise HTTPException(status_code=503, detail="Model artifact is unavailable or invalid.")
    return metadata
