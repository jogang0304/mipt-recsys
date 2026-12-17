"""Build the union of ALS and text neighbours from H and article metadata."""

import re
from itertools import islice

import faiss
import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from models.data import SEED, stable_hash


def neighbours(vectors, k):
    """Exact cosine search. Zero vectors cannot be anchors or neighbours."""
    valid = np.flatnonzero(np.linalg.norm(vectors, axis=1))
    if not len(valid):
        return pl.DataFrame(schema={"anchor": pl.Int64, "candidate": pl.Int64})
    x = np.ascontiguousarray(normalize(vectors[valid]), dtype=np.float32)
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x)
    _, ids = index.search(x, min(k + 1, len(x)))
    # A tie at cosine 1 can push the anchor itself out of the first k+1.
    keep = ids != np.arange(len(x))[:, None]
    keep &= np.cumsum(keep, axis=1) <= k
    return pl.DataFrame({"anchor": np.repeat(valid, keep.sum(axis=1)),
                         "candidate": valid[ids[keep]]})


def pagerank(source, dest, n, alpha=0.85, tolerance=1e-8, max_steps=150):
    graph = csr_matrix((np.ones(len(source)), (source, dest)), shape=(n, n))
    dangling = graph.getnnz(axis=1) == 0
    transition = normalize(graph, norm="l1").T
    restart = np.full(n, 1 / n)
    rank = restart
    for _ in range(max_steps):
        updated = alpha * (transition @ rank + rank[dangling].sum() * restart) + (1 - alpha) * restart
        if np.abs(updated - rank).sum() < tolerance:
            return updated
        rank = updated
    return rank


def pair_dot(x, i, j):
    """Gather only the requested products, without a dense item-by-item matrix."""
    result = np.empty(len(i), dtype=np.float32)
    for start in range(0, len(i), 8192):
        batch = slice(start, start + 8192)
        a, b = x[i[batch]], x[j[batch]]
        if isinstance(x, np.ndarray):
            result[batch] = np.einsum("ij,ij->i", a, b)
        else:
            result[batch] = a.multiply(b).sum(axis=1).A1
    return result


def jaccard(a, b):
    common = len(a & b)
    return common / (len(a) + len(b) - common) if common else 0.0


def build_pairs(h, articles, k=50):
    items = sorted(articles)
    if len(items) < 3:
        raise ValueError("Text retrieval needs at least 3 articles. Increase USERS or CATALOG.")
    index = {item: i for i, item in enumerate(items)}
    users, likes = [], []
    ratings = np.zeros(len(items))
    for u, user in enumerate(sorted(h)):
        for item, value in h[user].items():
            if item in index:
                ratings[index[item]] += 1
                if value == 1:
                    users.append(u)
                    likes.append(index[item])
    ui = csr_matrix((np.ones(len(likes), dtype=np.float32), (users, likes)),
                    shape=(len(h), len(items)))
    positive = ui.sum(axis=0).A1
    rate = (positive + 20 * positive.sum() / ratings.sum()) / (ratings + 20)
    titles = [articles[item][0] for item in items]
    texts = [f"{title} {articles[item][1][:1500]}" for title, item in zip(titles, items)]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95,
                                max_features=100_000, dtype=np.float32)
    try:
        tfidf = vectorizer.fit_transform(texts)
    except ValueError as exc:
        raise ValueError(f"Cannot build the text vocabulary. Increase USERS or CATALOG. {exc}") from exc
    if tfidf.shape[1] < 2:
        raise ValueError("Text retrieval needs at least 2 terms. Increase USERS or CATALOG.")
    with threadpool_limits(limits=1, user_api="blas"):
        als = AlternatingLeastSquares(factors=64, alpha=20, regularization=0.1, iterations=30,
                                      random_state=SEED, num_threads=1, use_gpu=False)
        als.fit(ui, show_progress=False)
        svd = TruncatedSVD(n_components=min(128, tfidf.shape[1]), random_state=SEED)
        lexical = normalize(svd.fit_transform(tfidf))
    factors = normalize(als.item_factors)
    pairs = (neighbours(factors, k).with_columns(als_source=True)
             .join(neighbours(lexical, k).with_columns(text_source=True),
                   on=["anchor", "candidate"], how="full", coalesce=True)
             .fill_null(False).sort("anchor", "candidate"))
    i, j = pairs["anchor"].to_numpy(), pairs["candidate"].to_numpy()
    rank = pagerank(i, j, len(items))
    shared = pair_dot(ui.T.tocsr(), i, j)
    overlap = shared / np.sqrt(positive[i] * positive[j])
    words = re.compile(r"\w{4,}")
    title_words = [set(words.findall(title.casefold())) for title in titles]
    body_words = [{m[0] for m in islice(words.finditer(articles[item][1].casefold()), 200)}
                  for item in items]
    length = np.log1p([len(articles[item][1]) for item in items])
    pop = np.log1p(positive)
    features = {
        "als_cos": pair_dot(factors, i, j), "svd_cos": pair_dot(lexical, i, j),
        "tfidf_cos": pair_dot(tfidf, i, j),
        "title_jaccard": [jaccard(title_words[a], title_words[b]) for a, b in zip(i, j)],
        "log_shared": np.log1p(shared),
        "shrunk_cos": np.where(shared >= 2, overlap * shared / (shared + 10), 0),
        "min_length": np.minimum(length[i], length[j]), "max_length": np.maximum(length[i], length[j]),
        "min_pop": np.minimum(pop[i], pop[j]), "max_pop": np.maximum(pop[i], pop[j]),
        "anchor_pop": pop[i], "candidate_pop": pop[j],
        "anchor_rank": rank[i], "candidate_rank": rank[j],
        "anchor_rate": rate[i], "candidate_rate": rate[j],
        "candidate_ratings": np.log1p(ratings[j]),
    }
    # Both orientations of a pair must belong to the same partition.
    buckets = [stable_hash(*sorted((items[a], items[b]))) % 100 for a, b in zip(i, j)]
    labels = [jaccard(body_words[a], body_words[b]) >= 0.10 if length[a] and length[b] else None
              for a, b in zip(i, j)]
    return pairs.hstack(pl.DataFrame(features).cast(pl.Float32)).with_columns(
        pl.Series("bucket", buckets, dtype=pl.UInt8), pl.Series("related", labels, dtype=pl.UInt8))
