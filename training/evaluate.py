"""Temporal top-N evaluation for the DA4 MovieLens recommender.

Each eligible user contributes all relevant (rating >= 4) interactions in their
latest 20% time window. All interactions in that window are excluded from
training, preventing future-rating leakage into the model.
"""
from __future__ import annotations

from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd

from app.recommender import MovieRecommender
from training.train import DATA_DIR, download_dataset, main


def temporal_holdout(ratings: pd.DataFrame, min_train_relevant: int = 3,
                     holdout_fraction: float = 0.2):
    """Return a temporal train/test split, with a multi-positive test set per user."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1.")
    required = {"userId", "movieId", "rating", "timestamp"}
    missing = required - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings data missing columns: {sorted(missing)}")

    train_parts, test_parts = [], []
    ordered = ratings.sort_values(["timestamp", "movieId"], kind="stable")
    for _, group in ordered.groupby("userId", sort=False):
        if len(group) < 5:
            continue
        split_at = max(1, min(len(group) - 1, int(len(group) * (1 - holdout_fraction))))
        train_group = group.iloc[:split_at]
        test_group = group.iloc[split_at:]
        train_relevant = train_group[train_group["rating"] >= 4]
        test_relevant = test_group[test_group["rating"] >= 4]
        if len(train_relevant) < min_train_relevant or test_relevant.empty:
            continue
        train_parts.append(train_group)
        test_parts.append(test_relevant)

    if not train_parts:
        raise ValueError("No users meet the temporal evaluation requirements.")
    return pd.concat(train_parts), pd.concat(test_parts)


def ranking_metrics(recommended_ids, relevant_ids, k: int = 10):
    """Compute Precision@K, Recall@K, NDCG@K and AP@K for one user."""
    if k < 1:
        raise ValueError("k must be positive.")
    relevant = set(relevant_ids)
    ranked = list(recommended_ids)[:k]
    hits = [1 if movie_id in relevant else 0 for movie_id in ranked]
    hit_count = sum(hits)
    precision = hit_count / k
    recall = hit_count / len(relevant) if relevant else 0.0
    dcg = sum(hit / log2(rank + 1) for rank, hit in enumerate(hits, 1))
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg else 0.0
    precision_sum, found = 0.0, 0
    for rank, hit in enumerate(hits, 1):
        if hit:
            found += 1
            precision_sum += found / rank
    average_precision = precision_sum / min(len(relevant), k) if relevant else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "map": average_precision,
        "hit_rate": float(hit_count > 0),
    }


def qualitative_sample(model: MovieRecommender, sample_size: int = 10, k: int = 10):
    """Create a reproducible inspection set spanning popular movie genres."""
    ranked = model.movies.sort_values(
        ["rating_count", "average_rating", "movieId"], ascending=[False, False, True]
    )
    selected, seen_genres = [], set()
    for _, movie in ranked.iterrows():
        genres = {g for g in str(movie["genres"]).split("|")
                  if g and g != "(no genres listed)"}
        primary = sorted(genres - seen_genres)
        if not selected or primary:
            selected.append(int(movie["movieId"]))
            seen_genres.update(genres)
        if len(selected) >= sample_size:
            break

    binary = model.user_item.copy()
    binary.data[:] = 1
    checks = []
    for movie_id in selected:
        seed_idx = model.movie_to_idx[movie_id]
        seed = model.movie_details(movie_id)
        common = np.asarray((binary.getcol(seed_idx).T @ binary).toarray()).ravel()
        recommendations = model.recommend_for_movie(movie_id, k)
        inspected = []
        seed_genres = set(seed["genres"].split("|"))
        for item in recommendations:
            idx = model.movie_to_idx[item["movieId"]]
            inspected.append({
                **item,
                "common_raters": int(common[idx]),
                "shares_genre": bool(seed_genres & set(item["genres"].split("|"))),
            })
        checks.append({
            "seed": seed,
            "recommendations": inspected,
            "same_genre_count": sum(row["shares_genre"] for row in inspected),
            "low_data_seed": seed["rating_count"] < 10,
        })
    return checks


def evaluate(k: int = 10, holdout_fraction: float = 0.2):
    download_dataset()
    ratings = pd.read_csv(DATA_DIR / "ml-latest-small" / "ratings.csv")
    train_ratings, held_out = temporal_holdout(ratings, holdout_fraction=holdout_fraction)

    relevant_train = train_ratings[train_ratings.rating >= 4].sort_values(
        ["timestamp", "movieId"], kind="stable"
    )
    seed_profiles = relevant_train.groupby("userId").tail(5).groupby("userId").movieId.apply(list)
    methods = ("hybrid", "collaborative", "adjusted", "content", "popularity")
    per_method = {method: [] for method in methods}
    recommended_catalog = {method: set() for method in methods}
    users_evaluated = 0

    with TemporaryDirectory() as directory:
        artifact_dir = Path(directory)
        main(train_ratings, artifact_dir)
        model = MovieRecommender(artifact_dir / "movie_recommender.joblib")
        for user_id, user_test in held_out.groupby("userId"):
            if user_id not in seed_profiles.index:
                continue
            seeds = seed_profiles[user_id]
            relevant_ids = set(user_test.movieId.astype(int))
            rankings = {
                "hybrid": model.recommend_from_favorites(seeds, k, method="hybrid"),
                "collaborative": model.recommend_from_favorites(seeds, k, method="collaborative"),
                "adjusted": model.recommend_from_favorites(seeds, k, method="adjusted"),
                "content": model.recommend_from_favorites(seeds, k, method="content"),
                "popularity": [movie for movie in model.popular(k + len(seeds))
                               if movie["movieId"] not in set(seeds)][:k],
            }
            users_evaluated += 1
            for method, recommendations in rankings.items():
                ids = [int(movie["movieId"]) for movie in recommendations]
                per_method[method].append(ranking_metrics(ids, relevant_ids, k))
                recommended_catalog[method].update(ids)
        catalog_size = len(model.movies)

    if users_evaluated == 0:
        raise ValueError("No users could be evaluated after training.")
    results = {}
    for method, rows in per_method.items():
        results[method] = {
            f"{metric}_at_{k}": round(sum(row[metric] for row in rows) / len(rows), 6)
            for metric in ("precision", "recall", "ndcg", "map", "hit_rate")
        }
        results[method]["catalog_coverage"] = round(
            len(recommended_catalog[method]) / catalog_size, 6
        )
    report = {
        "dataset": "MovieLens latest-small",
        "evaluation": "per-user temporal holdout; latest 20% of interactions",
        "relevance_threshold": "rating >= 4.0",
        "k": k,
        "users_evaluated": users_evaluated,
        "test_interactions": int(len(held_out)),
        "catalog_size": catalog_size,
        "training_interactions": int(len(train_ratings)),
        "qualitative_sample": qualitative_sample(model, sample_size=10, k=k),
        "metrics": results,
    }
    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "evaluation_latest_small.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    evaluate()
