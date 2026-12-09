from __future__ import annotations

from pathlib import Path
from functools import cached_property, lru_cache
from difflib import get_close_matches
import json
import re
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

TUNED_COLLABORATIVE_WEIGHT = 0.85

ADAPTIVE_REPORT = Path(__file__).resolve().parents[1] / "reports" / "adaptive_cold_start.json"


@lru_cache(maxsize=1)
def adaptive_evaluation():
    return json.loads(ADAPTIVE_REPORT.read_text(encoding="utf-8"))


ARTIFACT_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "movie_recommender.joblib"


class MovieRecommender:
    def __init__(self, artifact_path: Path = ARTIFACT_PATH):
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {artifact_path}. "
                "Run python -m training.train before starting the API."
            )
        data = joblib.load(artifact_path)
        self.movies: pd.DataFrame = data["movies"]
        self.user_item: csr_matrix = data["user_item"]
        self.item_raters = self.user_item.tocsc()
        self.item_similarity: csr_matrix = data["item_similarity"]
        self.svd_user_factors = data.get("svd_user_factors")
        self.svd_item_factors = data.get("svd_item_factors")
        self.adjusted_similarity = data.get("adjusted_similarity")
        self.search_titles = self.movies["title"].str.lower()
        self.fuzzy_titles = self.search_titles.map(lambda title: re.sub(r"\s*\(\d{4}\)$", "", title))
        self.content_features: csr_matrix = data["content_features"]
        self.movie_to_idx = data["movie_to_idx"]
        self.user_to_idx = data["user_to_idx"]
        self.idx_to_movie = data["idx_to_movie"]
        self.popularity = data["popularity"]
        self.mean_rating = data["mean_rating"]
        self.tuned_collaborative_weight = float(
            data.get("tuned_collaborative_weight", TUNED_COLLABORATIVE_WEIGHT)
        )

    def catalog_options(self):
        genres = {genre for value in self.movies["genres"] for genre in value.split("|")}
        return {"genres": sorted(genres - {"(no genres listed)"})}

    def discover(self, genre, decade, order, page, limit):
        movies = self.movies
        if genre:
            movies = movies[movies["genres"].str.split("|").map(lambda values: genre in values)]
        years = pd.to_numeric(movies["title"].str.extract(r"\((\d{4})\)\s*$")[0])
        if decade is not None:
            mask = years.between(decade, decade + 9)
            movies, years = movies[mask], years[mask]
        if order == "random":
            rows = movies.sample(n=min(1, len(movies)))
        elif order == "newest":
            rows = movies.assign(release_year=years).sort_values(
                ["release_year", "rating_count", "movieId"], ascending=[False, False, True])
        elif order == "rated":
            rows = movies[movies["rating_count"] >= 20].sort_values(
                ["average_rating", "rating_count", "movieId"], ascending=[False, False, True])
        else:
            rows = movies.sort_values(
                ["rating_count", "average_rating", "movieId"], ascending=[False, False, True])
        offset = (page - 1) * limit
        return {"total": len(rows), "items": [
            self._movie_payload(row) for _, row in rows.iloc[offset:offset + limit].iterrows()
        ]}

    def movie_details(self, movie_id: int):
        return self._movie_payload(self.movies.iloc[self.movie_to_idx[movie_id]])

    def stats(self):
        return {
            "movies": int(len(self.movies)),
            "users": int(len(self.user_to_idx)),
            "ratings": int(self.user_item.nnz),
            "mean_rating": round(float(self.mean_rating), 2),
            "model": "SVD Matrix Factorization + Item-CF + TF-IDF Hybrid",
        }

    def search(self, query: str, limit: int = 12):
        query = query.strip().lower()
        if not query:
            return []
        mask = self.search_titles.str.contains(query, regex=False, na=False)
        rows = self.movies.loc[mask].head(limit)
        if rows.empty and len(query) >= 4:
            titles = get_close_matches(query, self.fuzzy_titles.unique(), n=limit, cutoff=0.72)
            rank = {title: index for index, title in enumerate(titles)}
            matches = self.fuzzy_titles.map(rank).dropna().sort_values(kind="stable")
            rows = self.movies.loc[matches.index].head(limit)
        return [self._movie_payload(row) for _, row in rows.iterrows()]

    def popular(self, limit: int = 12):
        ranked = self.movies.copy()
        ranked["popularity_score"] = self.popularity
        ranked = ranked.sort_values(
            ["popularity_score", "average_rating"], ascending=False
        ).head(limit)
        return [self._movie_payload(row) for _, row in ranked.iterrows()]

    def recommend_for_user(self, user_id: int, limit: int = 10):
        if user_id not in self.user_to_idx:
            raise KeyError(f"Không tìm thấy userId={user_id} trong dữ liệu MovieLens.")

        user_idx = self.user_to_idx[user_id]
        rated = self.user_item.getrow(user_idx)
        cf_scores = (rated @ self.item_similarity).toarray().ravel()

        if rated.nnz:
            rated_items = rated.indices
            rated_values = rated.data
            liked = rated_items[rated_values >= 4.0]
            if len(liked) == 0:
                liked = rated_items[np.argsort(rated_values)[-min(3, len(rated_values)):]]
            liked_profile = csr_matrix(self.content_features[liked].mean(axis=0))
            content_scores = np.asarray(
                (liked_profile @ self.content_features.T).toarray()
            ).ravel()
        else:
            content_scores = np.zeros(len(self.movies), dtype=float)

        cf_norm = self._normalize(cf_scores)
        content_norm = self._normalize(content_scores)
        popularity_norm = self._normalize(self.popularity)
        hybrid = 0.65 * cf_norm + 0.25 * content_norm + 0.10 * popularity_norm

        if rated.nnz:
            hybrid[rated.indices] = -1

        indices = np.argsort(hybrid)[::-1]
        results = []
        for idx in indices:
            if hybrid[idx] < 0:
                continue
            payload = self._movie_payload(self.movies.iloc[idx])
            payload["recommendation_score"] = round(float(hybrid[idx]), 4)
            payload["reasons"] = [
                reason for contribution, reason in (
                    (cf_norm[idx], "Có mẫu đánh giá tương tự hồ sơ MovieLens"),
                    (content_norm[idx], "Có thể loại hoặc thẻ nội dung liên quan"),
                    (popularity_norm[idx], "Có nhiều lượt đánh giá trong MovieLens"),
                ) if contribution > 0
            ]
            results.append(payload)
            if len(results) >= limit:
                break
        return results

    def adaptive_components(self, seeds, factors):
        if self.svd_item_factors is None:
            raise ValueError("Hybrid thích ứng cần artifact có mô hình SVD.")
        latent = np.asarray(self.svd_item_factors)
        svd = self._normalize(latent @ (factors @ latent[seeds]))
        profile = csr_matrix(factors.reshape(1, -1)) @ self.content_features[seeds]
        content = self._normalize((profile @ self.content_features.T).toarray().ravel())
        return np.vstack((svd, content, self.popularity_rank))

    def recommend_from_favorites(self, movie_ids, limit=12, method="hybrid",
                                 weights=None, excluded=(), explore=False, collaborative_weight=0.55,
                                 diversity=None, explain=False):
        if method == "hybrid_tuned":
            method = "hybrid"
            collaborative_weight = self.tuned_collaborative_weight
        seed_ids = [mid for mid in dict.fromkeys(movie_ids) if mid in self.movie_to_idx]
        if method == "adjusted" and self.adjusted_similarity is None:
            raise ValueError("Phiên bản mô hình hiện tại chưa có Adjusted Cosine.")
        seeds = [self.movie_to_idx[mid] for mid in seed_ids]
        factors = np.asarray([(weights or {}).get(mid, 3) for mid in seed_ids], dtype=float)
        if len(factors):
            factors /= factors.sum()
        matrix = None
        if not seeds:
            if method == "adjusted":
                return []
            scores = self.popularity_rank
            collaborative = content = np.zeros_like(scores)
        elif method == "popularity":
            scores = self.popularity_rank
            collaborative = content = np.zeros_like(scores)
        elif method == "adaptive":
            profile_size = 1 if len(seeds) == 1 else 3 if len(seeds) < 5 else 5
            blend = np.asarray(adaptive_evaluation()["selected_weights"][str(profile_size)])
            contributions = blend[:, None] * self.adaptive_components(seeds, factors)
            scores = contributions.sum(axis=0)
        elif method == "svd":
            if self.svd_item_factors is None:
                raise ValueError("Artifact hiện tại chưa có mô hình Matrix Factorization SVD. Hãy huấn luyện và phát hành artifact mới.")
            latent_profile = factors @ np.asarray(self.svd_item_factors)[seeds]
            collaborative = self._normalize(np.asarray(self.svd_item_factors) @ latent_profile)
            content = np.zeros_like(collaborative)
            scores = collaborative
        else:
            profile_weights = csr_matrix(factors.reshape(1, -1))
            matrix = self.adjusted_similarity if method == "adjusted" else self.item_similarity
            collaborative = self._normalize((profile_weights @ matrix[seeds]).toarray().ravel())
            profile = profile_weights @ self.content_features[seeds]
            content = self._normalize((profile @ self.content_features.T).toarray().ravel())
            scores = {
                "adjusted": collaborative,
                "collaborative": collaborative,
                "content": content,
                "hybrid": collaborative_weight * collaborative + (1 - collaborative_weight) * content,
            }[method]

        excluded_indices = {self.movie_to_idx[mid] for mid in excluded if mid in self.movie_to_idx}
        blocked = set(seeds) | excluded_indices
        fallback = bool(seeds) and method == "hybrid" and not scores.any()
        if fallback:
            counts = self.movies["rating_count"].to_numpy()
            ratings = self.movies["average_rating"].to_numpy()
            scores = self._normalize((counts * ratings + 10 * self.mean_rating) / (counts + 10))
        eligible = np.ones(len(scores), dtype=bool)
        eligible[list(blocked)] = False
        if method not in {"hybrid", "svd", "adaptive"}:
            eligible &= scores > 0
        order = np.argsort(-scores, kind="stable")
        policy = diversity or ("balanced" if explore else "near")
        candidate_limit = limit if policy == "near" else limit * 5
        ranked = order[eligible[order]][:candidate_limit].tolist()
        if policy != "near":
            relevance_weight = 0.7 if policy == "balanced" else 0.45
            ranked = self._diversify(ranked, scores, limit, relevance_weight)

        results = []
        for index in ranked[:limit]:
            movie = self._movie_payload(self.movies.iloc[index])
            movie["recommendation_score"] = round(float(scores[index]), 4)
            reasons = []
            if method == "adaptive" and seeds:
                reasons.extend(reason for value, reason in zip(contributions[:, index], (
                    "Có yếu tố tiềm ẩn SVD tương đồng",
                    "Có thể loại hoặc thẻ nội dung liên quan",
                    "Có nhiều lượt đánh giá trong MovieLens",
                )) if value > 0)
            elif method == "svd":
                reasons.append("Điểm gợi ý được suy ra từ các yếu tố tiềm ẩn SVD")
            elif method != "content" and collaborative[index] > 0:
                reasons.append(
                    "Có tương đồng Adjusted Cosine sau khi điều chỉnh điểm người dùng"
                    if method == "adjusted" else "Có mẫu đánh giá tương tự phim bạn chọn"
                )
            if method in {"content", "hybrid"} and content[index] > 0:
                reasons.append("Có thể loại hoặc thẻ nội dung liên quan")
            if not seeds or method == "popularity":
                reasons.append("Xếp theo mức độ phổ biến trong MovieLens")
            if fallback:
                reasons.append("Xếp theo điểm đánh giá có tính đến số lượt chấm")
            movie["reasons"] = reasons
            if explain and seeds and not fallback and method not in {"popularity", "svd", "adaptive"}:
                movie["explanation"] = self._explain(
                    index, seeds, factors, matrix, method, collaborative_weight
                )
            results.append(movie)
        return results

    def _explain(self, index, seeds, factors, matrix, method, collaborative_weight):
        cf = matrix[seeds, index].toarray().ravel()
        content = (self.content_features[seeds] @ self.content_features[index].T).toarray().ravel()
        if method == "content":
            contributions = content
        elif method == "hybrid":
            contributions = collaborative_weight * cf + (1 - collaborative_weight) * content
        else:
            contributions = cf
        position = int(np.argmax(contributions * factors))
        if contributions[position] <= 0:
            return None
        seed = seeds[position]
        seed_row = self.movies.iloc[seed]
        genres = set(seed_row["genres"].split("|")) & set(self.movies.iloc[index]["genres"].split("|"))
        raters = self.item_raters
        shared = np.intersect1d(raters[:, seed].indices, raters[:, index].indices, assume_unique=True)
        return {"seed_title": str(seed_row["title"]),
                "shared_genres": sorted(genres - {"(no genres listed)"}),
                "common_raters": len(shared), "collaborative_similarity": round(float(cf[position]), 4),
                "content_similarity": round(float(content[position]), 4)}

    def _diversify(self, ranked, scores, limit, relevance_weight):
        groups = {
            idx: set(str(self.movies.iloc[idx]["genres"]).split("|")) for idx in ranked
        }
        selected = []
        max_overlap = dict.fromkeys(ranked, 0.0)
        while ranked and len(selected) < limit:
            best = max(ranked, key=lambda idx: relevance_weight * scores[idx]
                       - (1 - relevance_weight) * max_overlap[idx])
            ranked.remove(best)
            selected.append(best)
            if len(selected) < limit:
                best_genres = groups[best]
                for idx in ranked:
                    overlap = len(groups[idx] & best_genres) / len(groups[idx] | best_genres)
                    max_overlap[idx] = max(max_overlap[idx], overlap)
        return selected

    def recommend_for_movie(self, movie_id: int, limit: int = 10):
        if movie_id not in self.movie_to_idx:
            raise KeyError(f"Không tìm thấy movieId={movie_id}.")
        return self.recommend_from_favorites([movie_id], limit, explain=True)

    @cached_property
    def popularity_rank(self):
        """Rank movies with the same count/rating tie-breaks as the offline baseline."""
        ranked = self.movies.sort_values(
            ["rating_count", "average_rating", "movieId"],
            ascending=[False, False, True], kind="stable",
        ).index.to_numpy()
        scores = np.zeros(len(self.movies), dtype=float)
        if len(ranked):
            scores[ranked] = np.linspace(1.0, 0.0, num=len(ranked), endpoint=False)
        return scores

    @staticmethod
    def _normalize(values):
        values = np.asarray(values, dtype=float)
        low, high = np.nanmin(values), np.nanmax(values)
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            return np.zeros_like(values)
        return (values - low) / (high - low)

    @staticmethod
    def _movie_payload(row):
        return {
            "movieId": int(row["movieId"]),
            "title": str(row["title"]),
            "genres": str(row["genres"]),
            "average_rating": round(float(row.get("average_rating", 0)), 2),
            "rating_count": int(row.get("rating_count", 0)),
        }
