import math

import pandas as pd
import pytest

from training.evaluate import global_targets, global_time_holdout, ranking_metrics, temporal_holdout
from training.train import filter_tags_to_training_window


def test_ranking_metrics_multiple_relevant_items():
    result = ranking_metrics([10, 20, 30, 40], {20, 40}, k=4)
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["ndcg"] == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(5)) /
        (1 + 1 / math.log2(3))
    )
    assert result["hit_rate"] == 1.0


def test_ranking_metrics_no_relevant_hits():
    result = ranking_metrics([1, 2, 3], {9}, k=5)
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["ndcg"] == 0.0


def test_temporal_holdout_excludes_future_interactions():
    ratings = pd.DataFrame([
        {"userId": 1, "movieId": i, "rating": 4.5 if i % 2 else 3.0, "timestamp": i}
        for i in range(1, 11)
    ])
    train, test = temporal_holdout(ratings, min_train_relevant=2, holdout_fraction=0.3)
    assert train.timestamp.max() < test.timestamp.min()
    assert (train.rating >= 4).sum() >= 2
    assert len(test) == 3
    assert (test.rating >= 4).sum() == 1


def test_temporal_holdout_requires_valid_fraction():
    ratings = pd.DataFrame(columns=["userId", "movieId", "rating", "timestamp"])
    with pytest.raises(ValueError):
        temporal_holdout(ratings, holdout_fraction=1.0)


def test_global_cutoff_keeps_equal_timestamps_in_holdout_for_all_users():
    ratings = pd.DataFrame({
        "userId": [1, 2, 1, 1, 2, 1, 2, 3],
        "movieId": range(1, 9),
        "rating": [4, 5, 4, 5, 4, 4, 2, 5],
        "timestamp": [1, 1, 2, 3, 4, 4, 5, 6],
    })
    train, holdout, cutoff = global_time_holdout(ratings, holdout_fraction=0.375)
    assert cutoff == 4
    assert train.movieId.tolist() == [1, 2, 3, 4]
    assert holdout.movieId.tolist() == [5, 6, 7, 8]
    assert global_targets(train, holdout).movieId.tolist() == [6]
    tags = pd.DataFrame({"timestamp": [cutoff - 1, cutoff, cutoff + 1]})
    assert filter_tags_to_training_window(tags, train, cutoff - 1).timestamp.tolist() == [3]


def test_training_tags_are_limited_to_training_timestamp():
    ratings = pd.DataFrame({"timestamp": [100, 200]})
    tags = pd.DataFrame({
        "movieId": [1, 2, 3],
        "tag": ["available", "future", "later"],
        "timestamp": [150, 250, 350],
    })
    filtered = filter_tags_to_training_window(tags, ratings)
    assert filtered["tag"].tolist() == ["available"]


def test_tags_without_timestamps_are_excluded_from_temporal_training():
    ratings = pd.DataFrame({"timestamp": [100, 200]})
    tags = pd.DataFrame({"movieId": [1], "tag": ["untimestamped"]})
    assert filter_tags_to_training_window(tags, ratings).empty

def test_evaluation_can_apply_earlier_tag_cutoff_than_training_max():
    ratings = pd.DataFrame({"timestamp": [100, 300]})
    tags = pd.DataFrame({
        "movieId": [1, 2],
        "tag": ["before_holdout", "after_holdout"],
        "timestamp": [150, 250],
    })
    filtered = filter_tags_to_training_window(tags, ratings, cutoff_timestamp=175)
    assert filtered["tag"].tolist() == ["before_holdout"]


def test_ranking_metrics_diversity_and_novelty():
    genres = {1: {"Action"}, 2: {"Action"}, 3: {"Drama"}}
    popularity = {1: 100, 2: 80, 3: 1}
    common = ranking_metrics([1, 2], {1}, k=2, genre_lookup=genres,
                             popularity_counts=popularity)
    diverse = ranking_metrics([1, 3], {1}, k=2, genre_lookup=genres,
                              popularity_counts=popularity)
    assert common["diversity"] == pytest.approx(0.0)
    assert diverse["diversity"] == pytest.approx(1.0)
    assert diverse["novelty"] > common["novelty"]
