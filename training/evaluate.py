"""Compare favorite-based recommendations with popularity on held-out ratings."""

from pathlib import Path
from tempfile import TemporaryDirectory
from math import log2

import pandas as pd

from app.recommender import MovieRecommender
from training.train import DATA_DIR, download_dataset, main


def evaluate():
    download_dataset()
    ratings = pd.read_csv(DATA_DIR / "ml-latest-small" / "ratings.csv")
    relevant = ratings.loc[ratings.rating >= 4].sort_values(["timestamp", "movieId"])
    users = relevant.groupby("userId").filter(lambda rows: len(rows) >= 2)
    held_out = users.groupby("userId").tail(1)
    seeds = users.drop(index=held_out.index).groupby("userId").tail(5)
    favorite_ids = seeds.groupby("userId").movieId.apply(list)
    scores = {"hybrid": [], "popularity": []}
    k = 10
    with TemporaryDirectory() as directory:
        artifact_dir = Path(directory)
        main(ratings.drop(index=held_out.index), artifact_dir)
        model = MovieRecommender(artifact_dir / "movie_recommender.joblib")
        popular = model.popular(k + 5)
        for user_id, movie_id in held_out[["userId", "movieId"]].itertuples(index=False):
            profile = favorite_ids[user_id]
            rankings = {
                "hybrid": model.recommend_from_favorites(profile, k),
                "popularity": [movie for movie in popular if movie["movieId"] not in profile][:k],
            }
            for name, movies in rankings.items():
                rank = next((rank for rank, movie in enumerate(movies, 1)
                             if movie["movieId"] == movie_id), None)
                scores[name].append((1 / k, 1, 1 / log2(rank + 1)) if rank else (0, 0, 0))

    print(f"Evaluated {len(held_out)} MovieLens users with one held-out favorite each.")
    for name, rows in scores.items():
        precision, recall, ndcg = [sum(values) / len(rows) for values in zip(*rows)]
        print(f"{name}: Precision@10={precision:.4f} Recall@10={recall:.4f} NDCG@10={ndcg:.4f}")


if __name__ == "__main__":
    evaluate()
