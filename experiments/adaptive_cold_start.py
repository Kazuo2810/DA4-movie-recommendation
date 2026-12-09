"""Run the DA4 cold-start comparison with validation-only weight selection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd

from app.recommender import ADAPTIVE_REPORT, MovieRecommender
from training.evaluate import ranking_metrics, temporal_holdout
from training.train import DATA_DIR, download_dataset, main

SIZES = (1, 3, 5)
COMPONENTS = ("svd", "content", "popularity")
GRID = [(a / 10, b / 10, (10 - a - b) / 10)
        for a in range(11) for b in range(11 - a)]
K = 10


def profiles(model, history, holdout):
    groups = dict(iter(history.sort_values(["timestamp", "movieId"]).groupby("userId")))
    for user_id, targets in holdout.groupby("userId"):
        rows = groups[user_id]
        liked = rows.loc[rows.rating >= 4, "movieId"].tail(5).tolist()
        relevant = set(targets.loc[targets.rating >= 4, "movieId"])
        if len(liked) == 5 and relevant:
            blocked = [model.movie_to_idx[mid] for mid in rows.movieId if mid in model.movie_to_idx]
            yield liked, blocked, relevant


def rank(model, scores, blocked):
    scores = scores.copy()
    scores[blocked] = -np.inf
    indices = np.argsort(-scores, kind="stable")[:K]
    return [int(model.idx_to_movie[i]) for i in indices if np.isfinite(scores[i])]


def components_for(model, liked, size):
    seeds = [model.movie_to_idx[mid] for mid in liked[-size:]]
    return model.adaptive_components(seeds, np.full(size, 1 / size))


def select_weights(model, cohort):
    if not cohort:
        raise ValueError("No eligible validation users with five liked training films.")
    totals = np.zeros((len(SIZES), len(GRID)))
    for liked, blocked, relevant in cohort:
        for position, size in enumerate(SIZES):
            components = components_for(model, liked, size)
            for index, weights in enumerate(GRID):
                ids = rank(model, np.asarray(weights) @ components, blocked)
                totals[position, index] += ranking_metrics(ids, relevant, K)["ndcg"]
    totals /= len(cohort)

    def select(scores, drop=None):
        choices = [i for i, weights in enumerate(GRID)
                   if all((weight == 0) if j == drop else (weight > 0)
                          for j, weight in enumerate(weights))]
        index = max(choices, key=scores.__getitem__)
        return GRID[index]

    selected = {size: select(totals[i]) for i, size in enumerate(SIZES)}
    fixed = select(totals.mean(axis=0))
    ablations = {name: {size: select(totals[i], drop=j) for i, size in enumerate(SIZES)}
                 for j, name in enumerate(COMPONENTS)}
    return selected, fixed, ablations


def test_rankings(model, cohort, selected, fixed, ablations):
    report = {}
    samples = {}
    for size in SIZES:
        blends = {
            "adaptive": selected[size],
            "adaptive_fixed": fixed,
            "svd": (1, 0, 0),
            "popularity": (0, 0, 1),
            **{f"without_{name}": weights[size] for name, weights in ablations.items()},
        }
        methods = (*blends, "hybrid")
        totals = {name: np.zeros(2) for name in methods}
        coverage = {name: set() for name in methods}
        for index, (liked, blocked, relevant) in enumerate(cohort):
            components = components_for(model, liked, size)
            results = {name: rank(model, np.asarray(weights) @ components, blocked)
                       for name, weights in blends.items()}
            old = model.recommend_from_favorites(
                liked[-size:], K, excluded=[model.idx_to_movie[i] for i in blocked],
            )
            results["hybrid"] = [movie["movieId"] for movie in old]
            for name, ids in results.items():
                metrics = ranking_metrics(ids, relevant, K)
                totals[name] += [metrics["ndcg"], metrics["recall"]]
                coverage[name].update(ids)
            if index == 0:
                samples[size] = {
                    "seeds": [model.movie_details(mid) for mid in liked[-size:]],
                    "recommendations": [
                        {**model.movie_details(mid), "relevant": mid in relevant}
                        for mid in results["adaptive"]
                    ],
                }
        report[size] = {
            name: {
                "ndcg_at_10": round(float(totals[name][0] / len(cohort)), 6),
                "recall_at_10": round(float(totals[name][1] / len(cohort)), 6),
                "catalog_coverage": round(len(coverage[name]) / len(model.movies), 6),
            } for name in methods
        }
    return report, samples


def evaluate():
    download_dataset()
    ratings = pd.read_csv(DATA_DIR / "ml-latest-small" / "ratings.csv")
    development, test = temporal_holdout(ratings)
    train, validation = temporal_holdout(development)
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        artifact = directory / "movie_recommender.joblib"
        main(train, directory, tags_cutoff_timestamp=int(validation.timestamp.min()))
        validation_model = MovieRecommender(artifact)
        validation_cohort = list(profiles(validation_model, train, validation))
        selected, fixed, ablations = select_weights(validation_model, validation_cohort)
        main(development, directory, tags_cutoff_timestamp=int(test.timestamp.min()))
        test_model = MovieRecommender(artifact)
        test_cohort = list(profiles(test_model, development, test))
        if not test_cohort:
            raise ValueError("No eligible MovieLens users with five liked training films.")
        metrics, samples = test_rankings(test_model, test_cohort, selected, fixed, ablations)

    report = {
        "dataset": "MovieLens latest-small",
        "k": K,
        "components": COMPONENTS,
        "validation_users": len(validation_cohort),
        "test_users": len(test_cohort),
        "selection_metric": "ndcg_at_10",
        "selected_weights": selected,
        "fixed_weights": fixed,
        "ablation_weights": ablations,
        "metrics_by_seed_count": metrics,
        "examples": samples,
    }
    ADAPTIVE_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    return report


if __name__ == "__main__":
    evaluate()
