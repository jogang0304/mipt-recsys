"""Fit on H/A, compare on V, and score frozen lists on test."""

import heapq
from collections import Counter, defaultdict
from itertools import islice
from math import fsum, log2

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from models.data import SEED


SYMMETRIC = ["als_cos", "svd_cos", "tfidf_cos", "title_jaccard", "log_shared",
             "shrunk_cos", "min_length", "max_length", "min_pop", "max_pop"]
DIRECTED = SYMMETRIC + ["anchor_pop", "candidate_pop", "anchor_rank", "candidate_rank",
                        "anchor_rate", "candidate_rate", "candidate_ratings"]
PARAMS = dict(random_seed=SEED, thread_count=2, verbose=False, allow_writing_files=False)


def choose_threshold(scores, labels, min_fraction):
    """Maximize tuning F1 with a retention floor. Never split equal scores."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    if not 0 < min_fraction <= 1 or len(np.unique(labels)) != 2:
        raise ValueError("Tuning needs both classes and min_fraction in (0, 1]")
    order = np.argsort(-scores)
    ranked = scores[order]
    kept = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True]) + 1
    kept = kept[kept / len(scores) >= min_fraction]
    tp = np.cumsum(labels[order])[kept - 1]
    f1 = 2 * tp / (labels.sum() + kept)
    return float(ranked[kept[np.argmax(f1)] - 1])


def relevance_splits(pairs):
    """Only pairs with two article bodies have a lexical label."""
    labeled = pairs["related"].is_not_null().to_numpy()
    bucket = pairs["bucket"].to_numpy()
    return (labeled & (bucket < 70), labeled & (bucket >= 70) & (bucket < 85),
            labeled & (bucket >= 85))


def fit_relevance(pairs, min_fraction=0.5):
    x = pairs.select(SYMMETRIC).to_numpy()
    y = pairs["related"].to_numpy()
    train, tune, _ = relevance_splits(pairs)
    if len(np.unique(y[train])) != 2:
        raise ValueError("Relevance training needs both classes. Increase USERS or CATALOG.")
    model = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, **PARAMS)
    model.fit(Pool(x[train], label=y[train], feature_names=SYMMETRIC))
    scores = model.predict_proba(x)[:, 1]
    threshold = choose_threshold(scores[tune], y[tune], min_fraction)
    return model, scores, threshold


def threshold_statistics(pairs, n_items, thresholds, split):
    """Label metrics on split; coverage and length over the full catalog."""
    scores = pairs["relevance"].to_numpy()
    anchors = pairs["anchor"].to_numpy()
    split = split & pairs["related"].is_not_null().to_numpy()
    y = pairs["related"].to_numpy()[split]
    rows = []
    for t in thresholds:
        keep = scores >= t
        selected = keep[split]
        tp = y[selected].sum()
        lengths = np.bincount(anchors[keep], minlength=n_items)
        rows.append(dict(threshold=t, positions=int(selected.sum()), related=int(tp),
                         precision=_ratio(tp, selected.sum()), recall=_ratio(tp, y.sum()),
                         mean_length=lengths.mean(), empty=int((lengths == 0).sum())))
    return pl.DataFrame(rows)


def rated_groups(pairs, items, known, heldout):
    """Match only explicit ratings to the surviving edges of a positive anchor."""
    lists = defaultdict(list)
    for row, (i, j) in enumerate(pairs.select("anchor", "candidate").iter_rows()):
        lists[items[i]].append((row, items[j]))
    rows = []
    groups = 0
    for u in sorted(known):
        history = known[u]
        ratings = heldout.get(u, {})
        for i in sorted(history):
            if history[i] == 1 and i in lists:
                for row, j in lists[i]:
                    if j in ratings and j not in history:
                        rows.append((groups, row, ratings[j]))
                groups += 1
    schema = {"group_id": pl.Int64, "row": pl.UInt32, "target": pl.Int64}
    return pl.DataFrame(rows, schema=schema, orient="row")


def mixed_groups(frame):
    return frame.filter(pl.col("target").n_unique().over("group_id") == 2)


def fit_attractiveness(pairs, mixed):
    """Train on the output of mixed_groups."""
    if mixed["target"].n_unique() != 2:
        raise ValueError("PairLogit needs an anchor group with both ratings")
    x = pairs.select(DIRECTED).to_numpy()
    # Binary labels induce every 1 > 0 preference within the same (user, anchor).
    train = Pool(x[mixed["row"].to_numpy()], label=mixed["target"].to_numpy(),
                 group_id=mixed["group_id"].to_numpy(), feature_names=DIRECTED)
    model = CatBoostRanker(loss_function="PairLogit", iterations=80, depth=5,
                           learning_rate=0.08, **PARAMS)
    model.fit(train)
    return model, model.predict(x)


def group_metrics(pairs, frame, k=10):
    """Score the same rated rows twice. Groups with only zeros contribute zero."""
    rated = frame.join(pairs.with_row_index("row").select(
        "row", "anchor", "candidate", "relevance", "attractiveness"), on="row")
    for method in ("relevance", "attractiveness"):
        rated = rated.sort(["group_id", method, "candidate"], descending=[False, True, False])
        rated = rated.with_columns(pl.col("row").cum_count().over("group_id").alias(method + "_pos"))
    metrics = []
    for name, part in [("all", rated), ("mixed", mixed_groups(rated))]:
        for method in ("relevance", "attractiveness"):
            pos = pl.col(method + "_pos")
            gain = pl.when(pos <= k).then(pl.col("target") / (pos + 1).log(2)).otherwise(0)
            groups = part.group_by("group_id").agg(gain.sum().alias("dcg"), pl.col("target").sum())
            ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(k) + 2))]
            idcg = ideal[np.minimum(groups["target"].to_numpy(), k)]
            ndcg = np.divide(groups["dcg"].to_numpy(), idcg, out=np.zeros(len(groups)), where=idcg > 0)
            metrics.append(dict(sample=name, method=method, groups=len(groups),
                                ndcg=ndcg.mean() if len(groups) else None))
    return pl.DataFrame(metrics), rated


def ranked_lists(pairs, items, method):
    ordered = pairs.select("anchor", "candidate", method).sort(
        ["anchor", method, "candidate"], descending=[False, True, False])
    lists = defaultdict(list)
    for i, j, score in ordered.iter_rows():
        lists[items[i]].append((items[j], score))
    return lists


def fuse_user_lists(history, lists, k, rrf_constant=60):
    """Ranks are local to the original anchor list, before removing seen items."""
    scores = defaultdict(float)
    for anchor in sorted(history):
        if history[anchor] != 1:
            continue
        for rank, (item, score) in enumerate(lists.get(anchor, ()), 1):
            if item not in history:
                if rrf_constant is None:
                    scores[item] = max(score, scores.get(item, score))
                else:
                    scores[item] += 1 / (rrf_constant + rank)
    return heapq.nsmallest(k, scores, key=lambda i: (-scores[i], i))


def recommend(pairs, filtered, items, popular, known, k=10):
    """Freeze all user lists before loading testRatings."""
    result = {u: {"popularity": list(islice((i for i in popular if i not in history), k))}
              for u, history in known.items()}
    for name, frame, method in [("before", pairs, "relevance"),
                                ("relevance", filtered, "relevance"),
                                ("attractiveness", filtered, "attractiveness")]:
        lists = ranked_lists(frame, items, method)
        for u, history in known.items():
            result[u][name + "_rrf"] = fuse_user_lists(history, lists, k)
            result[u][name + "_max"] = fuse_user_lists(history, lists, k, rrf_constant=None)
        del lists
    return result


def known_history(h, a):
    """Known history for V. Use the original train mapping instead for test."""
    return {u: h.get(u, {}) | a.get(u, {}) for u in sorted(h.keys() | a.keys())}


def eligibility(known, heldout, catalog):
    """Count heldout ratings, distinct item IDs, and users by exclusion reason.

    Rating reasons are disjoint in order: nonpositive, outside catalog, seen, eligible.
    Item counts need not be disjoint across users. The targets map is the shared cohort.
    """
    catalog = set(catalog)
    targets = {}
    reasons = ("rating_0", "outside_catalog", "seen", "eligible")
    interactions = dict.fromkeys(reasons, 0)
    items = {reason: set() for reason in reasons}
    users = dict.fromkeys(("no_heldout", "no_positive", "no_catalog_positive",
                           "all_catalog_positives_seen", "eligible"), 0)
    for u in sorted(known.keys() | heldout.keys()):
        history = known.get(u, {})
        ratings = heldout.get(u, {})
        counts = Counter()
        for i, rating in ratings.items():
            if rating != 1:
                reason = "rating_0"
            elif i not in catalog:
                reason = "outside_catalog"
            elif i in history:
                reason = "seen"
            else:
                reason = "eligible"
                targets.setdefault(u, set()).add(i)
            counts[reason] += 1
            interactions[reason] += 1
            items[reason].add(i)
        if counts["eligible"]:
            users["eligible"] += 1
        elif counts["seen"]:
            users["all_catalog_positives_seen"] += 1
        elif counts["outside_catalog"]:
            users["no_catalog_positive"] += 1
        elif ratings:
            users["no_positive"] += 1
        else:
            users["no_heldout"] += 1
    return {"targets": targets, "interactions_by_reason": interactions,
            "items_by_reason": {r: len(ids) for r, ids in items.items()}, "users_by_reason": users}


def _ratio(n, d):
    return n / d if d else None


def recall_at_k(ranked, targets, k=10):
    return _ratio(len(set(ranked[:k]) & targets), len(targets))


def ndcg_at_k(ranked, targets, k=10):
    ideal = fsum(1 / log2(r + 2) for r in range(min(len(targets), k)))
    gain = fsum(1 / log2(r + 2) for r, i in enumerate(ranked[:k]) if i in targets)
    return _ratio(gain, ideal)


def user_metrics(recommendations, targets, k, sample="Evaluation"):
    """Macro metrics on one cohort, including empty lists and unretrieved targets."""
    if not targets:
        raise ValueError(f"{sample}: no eligible positive ratings. Increase USERS or CATALOG.")
    rows = []
    for method in next(iter(recommendations.values())):
        recall, ndcg = [], []
        empty = short = 0
        for u, goals in targets.items():
            ranked = recommendations[u][method]
            empty += not ranked
            short += len(ranked) < k
            recall.append(recall_at_k(ranked, goals, k))
            ndcg.append(ndcg_at_k(ranked, goals, k))
        rows.append(dict(method=method, users=len(targets), empty=empty, short=short,
                         recall=_ratio(fsum(recall), len(targets)), ndcg=_ratio(fsum(ndcg), len(targets))))
    return pl.DataFrame(rows)
