"""Temporal top-N evaluation for the DA4 MovieLens recommender.

A global chronological cutoff holds out the latest fraction of interactions.
All interactions at or after the cutoff are excluded from training, preventing
future-rating leakage across users.
"""
from __future__ import annotations

from itertools import islice
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import joblib
import numpy as np
import pandas as pd

from app.recommender import MovieRecommender
from training.train import ARTIFACT_DIR, DATA_DIR, download_dataset, main


def temporal_holdout(ratings: pd.DataFrame, min_train_relevant: int = 3,
                     holdout_fraction: float = 0.2):
    """Return globally chronological train rows and all eligible holdout rows."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1.")
    required = {"userId", "movieId", "rating", "timestamp"}
    missing = required - set(ratings.columns)
    if missing:
        raise ValueError(f"ratings data missing columns: {sorted(missing)}")

    ordered = ratings.sort_values(["timestamp", "userId", "movieId"], kind="stable")
    if len(ordered) < 2:
        raise ValueError("At least two ratings are required for temporal evaluation.")
    split_at = max(1, min(len(ordered) - 1, int(len(ordered) * (1 - holdout_fraction))))
    cutoff_timestamp = ordered.iloc[split_at]["timestamp"]

    # A single global timestamp cutoff prevents interactions from other users
    # that happen after a test event from leaking into the training matrix.
    train_pool = ordered.loc[ordered["timestamp"] < cutoff_timestamp]
    test_pool = ordered.loc[ordered["timestamp"] >= cutoff_timestamp]
    train_parts, test_parts = [], []
    train_by_user = {user_id: group for user_id, group in train_pool.groupby("userId", sort=False)}
    for user_id, test_group in test_pool.groupby("userId", sort=False):
        train_group = train_by_user.get(user_id)
        if train_group is None:
            continue
        train_relevant = train_group[train_group["rating"] >= 4]
        test_relevant = test_group[test_group["rating"] >= 4]
        if len(train_relevant) < min_train_relevant or test_relevant.empty:
            continue
        train_parts.append(train_group)
        # Keep both relevant and non-relevant held-out ratings. Non-relevant
        # ratings remain valid negative outcomes in the ranking evaluation.
        test_parts.append(test_group)

    if not train_parts:
        raise ValueError("No users meet the global temporal evaluation requirements.")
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


def evaluate_rankings(model, train, targets, methods, k, seed_count=5):
    ranked_popular = []
    if "popularity" in methods:
        ranked_popular = model.movies.sort_values(
            ["rating_count", "average_rating", "movieId"], ascending=[False, False, True]
        ).movieId.tolist()
    histories = dict(iter(train.sort_values(["timestamp", "movieId"]).groupby("userId")))
    per_method = {name: [] for name in methods}
    recommended_catalog = {name: set() for name in methods}

    for user_id, test_rows in targets.groupby("userId"):
        history = histories[user_id]
        seeds = history.loc[history.rating >= 4, "movieId"].tail(seed_count).tolist()
        seen = set(history.movieId)
        relevant = set(test_rows.movieId)
        for name, (method, weight) in methods.items():
            if name == "popularity":
                ids = list(islice((mid for mid in ranked_popular if mid not in seen), k))
            else:
                items = model.recommend_from_favorites(
                    seeds, k, method=method, excluded=seen, collaborative_weight=weight,
                )
                ids = [movie["movieId"] for movie in items]
            per_method[name].append(ranking_metrics(ids, relevant, k))
            recommended_catalog[name].update(ids)

    return {
        name: {
            **{f"{metric}_at_{k}": round(sum(row[metric] for row in rows) / len(rows), 6)
               for metric in ("precision", "recall", "ndcg", "map", "hit_rate")},
            "catalog_coverage": round(len(recommended_catalog[name]) / len(model.movies), 6),
        }
        for name, rows in per_method.items()
    }


def evaluate(k: int = 10, holdout_fraction: float = 0.2):
    download_dataset()
    ratings = pd.read_csv(DATA_DIR / "ml-latest-small" / "ratings.csv")
    development, test_window = temporal_holdout(ratings, holdout_fraction=holdout_fraction)
    test = test_window.loc[test_window["rating"] >= 4.0].copy()
    train, validation_window = temporal_holdout(development, holdout_fraction=0.2)
    validation = validation_window.loc[validation_window["rating"] >= 4.0].copy()
    weights = (0.55, 0.35, 0.70, 0.85)
    candidates = {str(weight): ("hybrid", weight) for weight in weights}

    with TemporaryDirectory() as directory:
        artifact_dir = Path(directory)
        artifact = artifact_dir / "movie_recommender.joblib"
        main(train, artifact_dir)
        validation_metrics = evaluate_rankings(
            MovieRecommender(artifact), train, validation, candidates, k
        )
        selected = max(weights, key=lambda weight: validation_metrics[str(weight)][f"ndcg_at_{k}"])
        main(development, artifact_dir)
        model = MovieRecommender(artifact)
        methods = {name: (name, 0.55) for name in
                   ("hybrid", "collaborative", "adjusted", "content", "popularity")}
        methods["hybrid_tuned"] = ("hybrid", selected)
        results = evaluate_rankings(model, development, test, methods, k)
        # Use the same test users and exclusions to isolate profile size.
        cold_start = {
            f"up_to_{count}": evaluate_rankings(
                model, development, test, {"hybrid": methods["hybrid"]}, k, seed_count=count
            )["hybrid"]
            for count in (1, 3)
        }
        cold_start["up_to_5"] = results["hybrid"]
        sample = qualitative_sample(model, sample_size=10, k=k)

    # Publish a production artifact trained on the complete dataset, but keep
    # the tuned weight selected only from validation (never from test metrics).
    main(ratings, ARTIFACT_DIR)
    production_artifact = ARTIFACT_DIR / "movie_recommender.joblib"
    artifact_data = joblib.load(production_artifact)
    artifact_data["tuned_collaborative_weight"] = float(selected)
    joblib.dump(artifact_data, production_artifact, compress=3)

    report = {
        "dataset": "MovieLens latest-small",
        "evaluation": "Global chronological holdout. All ratings at or after the timestamp cutoff are excluded from training; ratings >= 4.0 in the holdout window are relevant targets. Validation is selected from the development period. Previously rated training films are excluded from recommendations.",
        "test_holdout_fraction": holdout_fraction,
        "relevance_threshold": "rating >= 4.0",
        "tag_policy": "Only tags timestamped at or before the maximum timestamp in the current training ratings are used to build content features.",
        "k": k,
        "users_evaluated": int(test.userId.nunique()),
        "test_interactions": int(len(test_window)),
        "test_relevant_interactions": int(len(test)),
        "catalog_size": len(model.movies),
        "training_interactions": int(len(development)),
        "validation_interactions": int(len(validation_window)),
        "validation_users": int(validation.userId.nunique()),
        "selected_collaborative_weight": selected,
        "validation_metrics": validation_metrics,
        "cold_start_metrics_by_seed_limit": cold_start,
        "qualitative_sample": sample,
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
