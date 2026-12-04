"""Adjusted cosine over centered ratings with co-rating support."""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def adjusted_similarity(ratings):
    centered = ratings.copy()
    counts = np.diff(ratings.indptr)
    means = np.asarray(ratings.sum(axis=1)).ravel() / np.maximum(counts, 1)
    centered.data -= np.repeat(means, counts)
    items = centered.T.tocsr()
    observed = ratings.T.tocsr().astype(bool).astype(np.int32)
    neighbors = NearestNeighbors(metric="cosine", algorithm="brute",
                                 n_neighbors=min(61, items.shape[0])).fit(items)
    distances, candidates = neighbors.kneighbors(items)
    rows, columns, values = [], [], []
    for movie, (distance, indices) in enumerate(zip(distances, candidates)):
        support = (observed[indices] @ observed[movie].T).toarray().ravel()
        scores = np.maximum(0, 1 - distance) * np.minimum(support / 10, 1)
        scores[(support < 3) | (indices == movie)] = 0
        top = np.argsort(-scores, kind="stable")[:20]
        top = top[scores[top] > 0]
        rows.extend([movie] * len(top))
        columns.extend(indices[top])
        values.extend(scores[top])
    return csr_matrix((values, (rows, columns)), shape=(items.shape[0],) * 2,
                      dtype=np.float32)
