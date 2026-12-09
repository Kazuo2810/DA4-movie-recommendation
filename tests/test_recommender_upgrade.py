import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from app import preferences
from app.recommender import MovieRecommender
from training.adjusted import adjusted_similarity


def test_adjusted_cosine_centers_and_shrinks_by_shared_raters():
    ratings = csr_matrix(np.array([
        [5, 5, 1, 0],
        [4, 4, 2, 0],
        [5, 5, 3, 1],
    ], dtype=np.float32))
    scores = adjusted_similarity(ratings)
    assert scores[0, 1] == pytest.approx(0.3)
    assert scores[0, 2] == 0
    assert scores[0, 3] == 0
    assert not scores.diagonal().any()


def test_search_explanation_and_exclusions(tmp_path):
    movies = pd.DataFrame({
        "movieId": [1, 2, 3],
        "title": ["Toy Story (1995)", "Space Kids", "Forest Friends"],
        "genres": ["Animation", "Animation", "Adventure"],
        "rating_count": [3, 2, 1],
        "average_rating": [4, 4, 4],
    })
    path = tmp_path / "movies.joblib"
    similarities = csr_matrix([[0, 0.9, 0.3], [0.9, 0, 0], [0.3, 0, 0]])
    joblib.dump({
        "movies": movies, "user_item": csr_matrix((1, 3)),
        "item_similarity": similarities, "adjusted_similarity": similarities,
        "svd_item_factors": np.array([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0]], dtype=np.float32),
        "content_features": csr_matrix([[1, 0], [1, 0], [0, 1]]),
        "movie_to_idx": {1: 0, 2: 1, 3: 2}, "user_to_idx": {},
        "idx_to_movie": [1, 2, 3], "popularity": np.array([3, 2, 1]), "mean_rating": 3,
    }, path)
    model = MovieRecommender(path)
    assert model.search("Toy Stroy")[0]["movieId"] == 1
    first = model.recommend_for_movie(1)[0]
    assert first["reasons"]
    assert first["explanation"]["seed_title"] == "Toy Story (1995)"
    assert first["explanation"]["shared_genres"] == ["Animation"]
    assert first["explanation"]["common_raters"] == 0
    assert model.recommend_from_favorites([1], method="hybrid_tuned") == model.recommend_from_favorites(
        [1], collaborative_weight=0.85
    )
    assert [movie["movieId"] for movie in model.recommend_from_favorites([1], method="content")] == [2]
    assert [movie["movieId"] for movie in model.recommend_from_favorites(
        [1], excluded=[2], explore=True
    )] == [3]
    assert model.recommend_from_favorites([1], method="adjusted")[0]["movieId"] == 2
    svd_result = model.recommend_from_favorites([1], method="svd", limit=1)[0]
    assert svd_result["movieId"] == 2
    assert "SVD" in svd_result["reasons"][0]
    adaptive = model.recommend_from_favorites([1, 1, 999], method="adaptive", excluded=[3])
    assert [movie["movieId"] for movie in adaptive] == [2]
    assert adaptive[0]["reasons"]
    cold_start = model.recommend_from_favorites([], method="adaptive", limit=1)
    assert cold_start == model.recommend_from_favorites([], method="popularity", limit=1)
    assert cold_start[0]["movieId"] == 1


def test_feedback_selects_weighted_seeds_and_filters_rejected_movies(monkeypatch):
    monkeypatch.setattr(preferences, "get", lambda _: [
        {"movie_id": 1, "rating": 5, "watched": True, "hidden": False},
        {"movie_id": 2, "rating": 1, "watched": False, "hidden": False},
        {"movie_id": 3, "rating": 5, "watched": False, "hidden": True},
    ])
    monkeypatch.setattr(preferences.favorites, "list_ids", lambda _: [2, 3, 4])
    assert preferences.profile("alice") == {
        "movie_ids": [1, 4], "weights": {1: 5}, "excluded": [1, 2, 3],
    }
