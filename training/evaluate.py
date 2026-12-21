"""Temporal top-N evaluation for the DA4 MovieLens recommender.

Each eligible user contributes a chronological holdout window. All interactions
in that user's latest fraction are excluded from training; timestamped tags are
restricted to the earliest holdout timestamp for the evaluation model.
"""
from __future__ import annotations

from datetime import datetime, timezone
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
    """Return per-user chronological train rows and all eligible holdout rows."""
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
        # Keep both relevant and non-relevant held-out ratings. Non-relevant
        # ratings remain valid negative outcomes in the ranking evaluation.
        test_parts.append(test_group)

    if not train_parts:
        raise ValueError("No users meet the per-user temporal evaluation requirements.")
    return pd.concat(train_parts), pd.concat(test_parts)


def ranking_metrics(recommended_ids, relevant_ids, k: int = 10,
                    genre_lookup=None, popularity_counts=None):
    """Compute ranking accuracy, intra-list genre diversity and catalog novelty."""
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
    diversity = 0.0
    if genre_lookup and len(ranked) > 1:
        distances = []
        for left_index in range(len(ranked)):
            left = genre_lookup.get(ranked[left_index], set())
            for right_index in range(left_index + 1, len(ranked)):
                right = genre_lookup.get(ranked[right_index], set())
                union = left | right
                similarity = len(left & right) / len(union) if union else 0.0
                distances.append(1.0 - similarity)
        diversity = sum(distances) / len(distances) if distances else 0.0

    novelty = 0.0
    if popularity_counts:
        counts = [max(0, int(popularity_counts.get(movie_id, 0))) for movie_id in ranked]
        total = sum(max(0, int(value)) for value in popularity_counts.values())
        denominator = total + len(popularity_counts)
        max_information = log2(denominator) if denominator > 1 else 1.0
        information = [
            -log2((count + 1) / denominator) / max_information
            for count in counts
        ] if denominator else []
        novelty = sum(information) / len(information) if information else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "ndcg": ndcg,
        "map": average_precision,
        "hit_rate": float(hit_count > 0),
        "diversity": diversity,
        "novelty": novelty,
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
    genre_lookup = {
        int(row.movieId): set(str(row.genres).split("|")) - {"(no genres listed)"}
        for row in model.movies.itertuples()
    }
    popularity_counts = {
        int(row.movieId): int(row.rating_count) for row in model.movies.itertuples()
    }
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
            per_method[name].append(ranking_metrics(ids, relevant, k, genre_lookup, popularity_counts))
            recommended_catalog[name].update(ids)

    return {
        name: {
            **{f"{metric}_at_{k}": round(sum(row[metric] for row in rows) / len(rows), 6)
               for metric in ("precision", "recall", "ndcg", "map", "hit_rate", "diversity", "novelty")},
            "catalog_coverage": round(len(recommended_catalog[name]) / len(model.movies), 6),
        }
        for name, rows in per_method.items()
    }


def global_time_holdout(ratings, holdout_fraction=0.2):
    """Split every user's events at the same timestamp, keeping ties together."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1.")
    timestamps = ratings["timestamp"].sort_values()
    if len(timestamps) < 2 or timestamps.isna().any():
        raise ValueError("Global evaluation requires at least two timestamped ratings.")
    first_holdout = max(1, int(len(timestamps) * (1 - holdout_fraction)))
    cutoff = int(timestamps.iloc[first_holdout])
    train = ratings.loc[ratings.timestamp < cutoff]
    holdout = ratings.loc[ratings.timestamp >= cutoff]
    if train.empty:
        raise ValueError("Global cutoff leaves no training ratings.")
    return train, holdout, cutoff


def global_targets(history, window):
    """Score users with at least three positive seeds and one future positive."""
    positive_counts = history.loc[history.rating >= 4].groupby("userId").size()
    eligible_users = positive_counts[positive_counts >= 3].index
    return window.loc[(window.rating >= 4) & window.userId.isin(eligible_users)]


def evaluate_global_time(ratings, artifact_dir, methods, candidates, k, holdout_fraction):
    development, test_window, test_cutoff = global_time_holdout(ratings, holdout_fraction)
    train, validation_window, validation_cutoff = global_time_holdout(development)
    validation = global_targets(train, validation_window)
    test = global_targets(development, test_window)
    if validation.empty or test.empty:
        raise ValueError("Global evaluation requires eligible users in validation and test.")

    artifact = artifact_dir / "movie_recommender.joblib"
    # Tag timestamps are integer seconds and the trainer's cutoff is inclusive.
    main(train, artifact_dir, tags_cutoff_timestamp=validation_cutoff - 1)
    validation_metrics = evaluate_rankings(
        MovieRecommender(artifact), train, validation, candidates, k
    )
    weight = max(candidates, key=lambda key: validation_metrics[key][f"ndcg_at_{k}"])
    main(development, artifact_dir, tags_cutoff_timestamp=test_cutoff - 1)
    model = MovieRecommender(artifact)
    return {
        "evaluation": "Global chronological holdout. Ratings and tags at or after each cutoff are excluded from the corresponding model. Titles and genres come from the static MovieLens catalog.",
        "validation_cutoff_utc": datetime.fromtimestamp(validation_cutoff, timezone.utc).isoformat(),
        "test_cutoff_utc": datetime.fromtimestamp(test_cutoff, timezone.utc).isoformat(),
        "validation_training_interactions": len(train),
        "validation_interactions": len(validation_window),
        "validation_users": int(validation.userId.nunique()),
        "training_interactions": len(development),
        "test_interactions": len(test_window),
        "test_relevant_interactions": len(test),
        "users_evaluated": int(test.userId.nunique()),
        "selected_collaborative_weight": float(weight),
        "validation_metrics": validation_metrics,
        "metrics": evaluate_rankings(
            model, development, test, {**methods, "hybrid_tuned": candidates[weight]}, k
        ),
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
        main(
            train, artifact_dir,
            tags_cutoff_timestamp=int(validation_window["timestamp"].min()),
        )
        validation_metrics = evaluate_rankings(
            MovieRecommender(artifact), train, validation, candidates, k
        )
        selected = max(weights, key=lambda weight: validation_metrics[str(weight)][f"ndcg_at_{k}"])
        main(
            development, artifact_dir,
            tags_cutoff_timestamp=int(test_window["timestamp"].min()),
        )
        model = MovieRecommender(artifact)
        methods = {name: (name, 0.55) for name in
                   ("hybrid", "collaborative", "adjusted", "content", "popularity", "svd")}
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
        global_time = evaluate_global_time(
            ratings, artifact_dir, methods, candidates, k, holdout_fraction
        )

    # Publish a production artifact trained on the complete dataset, but keep
    # the tuned weight selected only from validation (never from test metrics).
    main(ratings, ARTIFACT_DIR)
    production_artifact = ARTIFACT_DIR / "movie_recommender.joblib"
    artifact_data = joblib.load(production_artifact)
    artifact_data["tuned_collaborative_weight"] = float(selected)
    joblib.dump(artifact_data, production_artifact, compress=3)

    report = {
        "dataset": "MovieLens latest-small",
        "evaluation": "Per-user chronological holdout. All interactions in each user's latest holdout window are excluded from training. Tags are restricted to the earliest holdout timestamp for the corresponding evaluation model. Ratings >= 4.0 are relevant targets. Validation is selected from the development period. Previously rated training films are excluded from recommendations.",
        "test_holdout_fraction": holdout_fraction,
        "relevance_threshold": "rating >= 4.0",
        "tag_policy": "For validation/test models, only tags timestamped before the earliest timestamp in the corresponding holdout window are used. The final production model uses tags available by the latest training rating timestamp.",
        "k": k,
        "users_evaluated": int(test.userId.nunique()),
        "test_interactions": int(len(test_window)),
        "test_relevant_interactions": int(len(test)),
        "catalog_size": len(model.movies),
        "training_interactions": int(len(development)),
        "validation_interactions": int(len(validation_window)),
        "validation_users": int(validation.userId.nunique()),
        "selected_collaborative_weight": selected,
        "evaluated_methods": ["hybrid", "hybrid_tuned", "collaborative", "adjusted", "content", "popularity", "svd"],
        "additional_metrics": ["intra-list genre diversity", "catalog novelty"],
        "validation_metrics": validation_metrics,
        "cold_start_metrics_by_seed_limit": cold_start,
        "qualitative_sample": sample,
        "metrics": results,
        "global_time_holdout": global_time,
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
