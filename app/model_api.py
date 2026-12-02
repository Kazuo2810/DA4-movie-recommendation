from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .recommender import MovieRecommender

router = APIRouter()


@lru_cache(maxsize=1)
def get_model():
    return MovieRecommender()


class FavoriteSeeds(BaseModel):
    movie_ids: list[int] = Field(max_length=5)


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
    get_model()
    yield


app = FastAPI(title="DA4 Movie Model API", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "service": "da4-movie-model"}
