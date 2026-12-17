import csv
import gzip
import unittest
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from models import data, retrieval
from models import pipeline as p


def _csv(path, headers, rows, *, compressed=False):
    opener = gzip.open if compressed else open
    with opener(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


class DataTests(unittest.TestCase):
    def test_invalid_ratings_and_duplicate_users_fail_at_source(self):
        headers = ("userId", "trainRatings", "testRatings")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "user_ratings"
            for value, error in [("{'a': 1, 'a': 0}", "duplicate item ID"),
                                 ("{'a': True}", "integer 0 or 1"),
                                 ("{'a': 2}", "integer 0 or 1")]:
                with self.subTest(value=value):
                    _csv(path, headers, [("u", value, {})])
                    with self.assertRaisesRegex(ValueError, "line 2: trainRatings: .*" + error):
                        data.scan_train(tmp)
            _csv(path, headers, [("u", {"a": 1}, {}), ("u", {"b": 0}, {})])
            with self.assertRaisesRegex(ValueError, "line 3: duplicate userId"):
                data.scan_train(tmp)

    def test_csv_quotes_newline_gzip_and_long_ids(self):
        long_id = "000123456789012345678901234567890"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _csv(root / "user_ratings.gz", ("", "userId", "trainRatings", "testRatings"), [
                (0, long_id, {long_id: 1}, {"test": 0, "other": 1}),
                (1, "ignored", {"other": 0}, "not a dictionary"),
            ], compressed=True)
            _csv(root / "item_meta", ("", "itemId", "title", "content"), [
                (0, long_id, 'Title with "quotes", and comma', "First line\nSecond line"),
                (1, "other", "", "Unused"),
            ], compressed=True)
            train, before = data.scan_train(root)
            self.assertEqual(train[long_id], {long_id: 1})
            self.assertEqual(before, (2, 2, 2))
            articles = data.load_articles(root, [long_id])
            self.assertEqual(articles, {long_id: ('Title with "quotes", and comma', "First line\nSecond line")})
            self.assertEqual(data.load_test(root, [long_id]), {long_id: {"test": 0, "other": 1}})

    def test_counts_selection_catalog(self):
        users = {"u1": {"a": 1, "c": 0}, "u2": {"b": 1}, "u3": {"a": 1, "b": 1},
                 "u4": {"c": 0}, "empty": {}}
        expected = sorted((u for u in users if users[u]), key=lambda u: (data.stable_hash(u), u))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [(i, u, ratings, "must not be parsed") for i, (u, ratings) in enumerate(users.items())]
            for order in (rows, rows[::-1]):
                _csv(root / "user_ratings", ("", "userId", "trainRatings", "testRatings"), order)
                train, before = data.scan_train(root, limit=2)
                self.assertEqual(before, (5, 3, 6))
                self.assertEqual(list(train), expected[:2])
                self.assertEqual(train, {u: users[u] for u in expected[:2]})
                pilot, _ = data.scan_train(root, limit=1)
                self.assertEqual(list(pilot), expected[:1])
        self.assertEqual(data.counts(users), (5, 3, 6))
        self.assertEqual(data.counts(users, catalog={"b"}), (2, 1, 2))
        self.assertEqual(data.catalog_items(users), ["a", "b"])
        self.assertEqual(data.catalog_items(users, limit=1), ["a"])

    def test_split_is_label_and_order_independent_and_partitions_train(self):
        train = {str(n): {str(i): i % 2 for i in range(n)} for n in (0, 4, 5, 11)}
        changed = {u: {i: 1 - r for i, r in reversed(list(history.items()))}
                   for u, history in reversed(list(train.items()))}
        splits = data.split_train(train)
        changed_splits = data.split_train(changed)
        for u, ratings in train.items():
            h, a, v = (s[u] for s in splits)
            self.assertEqual(len(a), len(ratings) // 5)
            self.assertEqual(len(v), len(ratings) // 5)
            for left, right in ((h, a), (a, v), (v, h)):
                self.assertFalse(left.keys() & right.keys())
            self.assertEqual(h | a | v, ratings)
            for old, new in zip(splits, changed_splits):
                self.assertEqual(old[u].keys(), new[u].keys())


class RetrievalTests(unittest.TestCase):
    def test_small_catalog_and_insufficient_vocabulary(self):
        for titles in [[], ["Alpha", "Bravo", "Charlie"], ["Alpha", "Alpha", "Bravo"]]:
            with self.subTest(titles=titles):
                articles = {str(i): (title, "") for i, title in enumerate(titles)}
                with self.assertRaisesRegex(ValueError, "Increase USERS or CATALOG"):
                    retrieval.build_pairs({"u": dict.fromkeys(articles, 1)}, articles)

    def test_title_only_articles_keep_edges_without_lexical_labels(self):
        articles = {"a": ("Alpha", ""), "b": ("Alpha", "shared words"),
                    "c": ("Bravo", "shared words"), "d": ("Bravo", "different")}
        pairs = retrieval.build_pairs({"u": dict.fromkeys(articles, 1)}, articles, k=3)
        missing = (pairs["anchor"] == 0) | (pairs["candidate"] == 0)
        self.assertEqual(missing.sum(), 6)
        self.assertTrue(pairs["related"].is_null().equals(missing))
        self.assertEqual(sorted(pairs["related"].drop_nulls()), [0, 0, 0, 0, 1, 1])

    def test_neighbours_ignore_zero_vectors_self_and_ties_at_cutoff(self):
        x = np.array([[1., 0.]] * 4 + [[0., 0.]])
        pairs = retrieval.neighbours(x, 2)
        self.assertEqual(set(pairs["anchor"]), set(range(4)))
        self.assertNotIn(4, pairs["candidate"])
        self.assertEqual(len(pairs.unique()), 8)
        self.assertTrue((pairs["anchor"] != pairs["candidate"]).all())
        self.assertTrue(retrieval.neighbours(np.zeros((3, 2)), 2).is_empty())

    def test_pagerank_redistributes_dangling_mass(self):
        rank = retrieval.pagerank([0, 1], [1, 0], 3)
        dangling = 0.15 / (3 - 0.85)
        np.testing.assert_allclose(rank, [(1 - dangling) / 2] * 2 + [dangling])

    def test_threshold_keeps_ties_and_respects_floor(self):
        scores = [0.9, 0.8, 0.8, 0.1]
        self.assertEqual(p.choose_threshold(scores, [1, 0, 0, 0], 0.5), 0.8)
        self.assertEqual(p.choose_threshold(scores, [1, 1, 1, 0], 0.25), 0.8)
        self.assertEqual(p.choose_threshold(range(100, 0, -1), [1] * 14 + [0] * 86, 0.14), 87)
        with self.assertRaisesRegex(ValueError, "both classes"):
            p.choose_threshold(scores, [1] * 4, 0.5)

    def test_control_uses_separate_labels_but_lengths_include_empty_anchors(self):
        pairs = pl.DataFrame({"anchor": [0, 0, 1, 1], "relevance": [0.9, 0.3, 0.8, 0.7],
                              "related": [1, 0, 0, None]})
        stats = p.threshold_statistics(pairs, 3, [0., 0.5], np.array([True, True, False, True]))
        self.assertEqual(stats["precision"].to_list(), [0.5, 1.0])
        self.assertEqual(stats["mean_length"].to_list(), [4 / 3, 1.])
        self.assertEqual(stats["empty"].to_list(), [1, 1])

    def test_control_labels_and_unlabeled_pairs_cannot_affect_fit_or_threshold(self):
        features = [0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1]
        pairs = pl.DataFrame({**{col: features for col in p.SYMMETRIC},
                              "bucket": [0, 1, 2, 69, 70, 71, 84, 85, 99, 0, 70, 85],
                              "related": [0, 0, 1, 1, 0, 1, 1, 0, 1, None, None, None]})
        _, scores, threshold = p.fit_relevance(pairs)
        self.assertTrue(np.isfinite(scores).all())
        label = pl.col("related")
        changed = pairs.drop_nulls().with_columns(
            pl.when(pl.col("bucket") >= 85).then(1 - label).otherwise(label).alias("related"))
        _, other_scores, other_threshold = p.fit_relevance(changed)
        np.testing.assert_array_equal(scores[:len(changed)], other_scores)
        self.assertEqual(threshold, other_threshold)


class EvaluationTests(unittest.TestCase):
    def test_empty_cohort_names_the_failed_evaluation(self):
        for sample, recommendations in [("Validation", {}), ("Test", {"u": {"rel": []}})]:
            with self.assertRaisesRegex(ValueError, sample + ": no eligible positive ratings"):
                p.user_metrics(recommendations, {}, 10, sample=sample)

    def test_symmetric_relevance_and_directed_reranking_end_to_end(self):
        articles = {f"{tag}{i}": (f"{tag} title{i % 4}", f"{tag} {tag}x {tag}y {tag}z")
                    for tag in ("alpha", "bravo", "charlie", "delta") for i in range(8)}
        items = sorted(articles)
        h = {str(i): dict.fromkeys(items[i::3], 1) for i in range(3)}
        h["u"] = {items[0]: 1}
        a = {"u": {items[1]: 0, items[2]: 1}}
        pairs = retrieval.build_pairs(h, articles, k=len(items) - 1)
        reverse = pairs.sort("candidate", "anchor")
        for col in ["bucket", "related", *p.SYMMETRIC]:
            np.testing.assert_allclose(pairs[col], reverse[col], atol=1e-6)
        _, scores, threshold = p.fit_relevance(pairs)
        pairs = pairs.with_columns(pl.Series("relevance", scores))
        filtered = pairs.filter(pl.col("relevance") >= threshold)
        groups = p.rated_groups(filtered, items, h, a)
        _, attr = p.fit_attractiveness(filtered, p.mixed_groups(groups))
        filtered = filtered.with_columns(pl.Series("attractiveness", attr))
        self.assertGreater(attr[groups["row"][1]], attr[groups["row"][0]])
        known = p.known_history(h, a)
        recs = p.recommend(pairs, filtered, items, data.catalog_items(h), known)
        for ranked in recs["u"].values():
            self.assertFalse(set(ranked) & known["u"].keys())
            self.assertEqual(len(set(ranked)), len(ranked))

    def test_rrf_counts_repeated_support_and_ranks_before_seen_removal(self):
        lists = {"a": [("seen", 1.), ("x", -0.1), ("z", -0.2)],
                 "b": [("y", 1.), ("z", -0.4)], "seen": [("w", 2.)]}
        known = {"a": 1, "b": 1, "seen": 0}
        self.assertEqual(p.fuse_user_lists(known, lists, 3), ["z", "y", "x"])
        self.assertEqual(p.fuse_user_lists(known, lists, 3, None), ["y", "x", "z"])

    def test_same_rated_pairs_and_manual_ndcg(self):
        pairs = pl.DataFrame({"anchor": [0, 0, 0, 1], "candidate": [1, 2, 3, 2],
                              "relevance": [0.4, 0.7, 0.8, 0.9], "attractiveness": [1., 0., 2., 3.]})
        known = {"u": {"a": 1, "d": 0}, "v": {"a": 1}, "w": {"a": 0}}
        ratings = {"u": {"b": 1, "c": 0, "d": 1}, "v": {"c": 0}, "w": {"b": 1}}
        groups = p.rated_groups(pairs, "abcd", known, ratings)
        self.assertEqual(groups.rows(), [(0, 0, 1), (0, 1, 0), (1, 1, 0)])
        self.assertEqual(len(p.mixed_groups(groups)), 2)
        metrics, rated = p.group_metrics(pairs, groups)
        self.assertEqual(len(rated), 3)
        np.testing.assert_allclose(metrics["ndcg"], [0.5 / log2(3), 0.5, 1 / log2(3), 1])
        with self.assertRaisesRegex(ValueError, "both ratings"):
            p.fit_attractiveness(pairs, p.mixed_groups(groups.tail(1)))
        empty = p.rated_groups(pairs, "abcd", known, {})
        self.assertEqual(p.group_metrics(pairs, empty)[0]["ndcg"].to_list(), [None] * 4)

    def test_eligibility_shared_denominators_empty_lists_and_manual_metrics(self):
        known = {"u": {"i": 1, "h": 1, "s": 0}, "empty_lists": {}, "no_heldout": {},
                 "no_positive": {}, "no_catalog": {}, "all_seen": {"s": 0}}
        test = {"u": {"j": 1, "x": 1, "s": 1, "l": 0, "outside": 1},
                "empty_lists": {"s": 1}, "no_positive": {"l": 0},
                "no_catalog": {"outside": 1}, "all_seen": {"s": 1}}
        cohort = p.eligibility(known, test, "hijklmsx")
        self.assertEqual(cohort["targets"], {"u": {"j", "x"}, "empty_lists": {"s"}})
        self.assertEqual(cohort["interactions_by_reason"],
                         {"eligible": 3, "seen": 2, "outside_catalog": 2, "rating_0": 2})
        self.assertEqual(cohort["items_by_reason"],
                         {"eligible": 3, "seen": 1, "outside_catalog": 1, "rating_0": 1})
        self.assertEqual(cohort["users_by_reason"], {"eligible": 2, "all_catalog_positives_seen": 1,
                         "no_heldout": 1, "no_catalog_positive": 1, "no_positive": 1})
        recs = {"u": {"rel": ["m", "j"]}, "empty_lists": {"rel": []}}
        result = p.user_metrics(recs, cohort["targets"], 2).row(0, named=True)
        self.assertEqual(result["empty"], 1)
        self.assertEqual(result["recall"], 0.25)
        self.assertAlmostEqual(result["ndcg"], 0.5 / (log2(3) + 1))
        self.assertIsNone(p.recall_at_k([], set()))
        self.assertIsNone(p.ndcg_at_k([], set()))


if __name__ == "__main__":
    unittest.main()
