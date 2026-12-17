"""Streaming readers and deterministic splits for the Zen dataset."""

import ast
import csv
import gzip
import heapq
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from hashlib import blake2b
from io import TextIOWrapper
from pathlib import Path

SEED = 42
_RATINGS_COLUMNS = ("userId", "trainRatings", "testRatings")
_META_COLUMNS = ("itemId", "title", "content")
_FIELD_LIMIT = 128 * 1024 * 1024

Ratings = dict[str, dict[str, int]]
Counts = tuple[int, int, int]


def stable_hash(*ids: str) -> int:
    """Hash length-prefixed UTF-8 IDs with the fixed seed."""
    digest = blake2b(digest_size=16, key=SEED.to_bytes(8, "big"))
    for identifier in ids:
        field = identifier.encode("utf-8")
        digest.update(len(field).to_bytes(8, "big"))
        digest.update(field)
    return int.from_bytes(digest.digest(), "big")


def _dataset_file(root: Path | str, name: str) -> Path:
    plain = Path(root) / name
    suffixed = plain.with_suffix(".gz")
    present = [path for path in (plain, suffixed) if path.exists()]
    if not present:
        raise FileNotFoundError(f"Dataset file not found: {plain} or {suffixed}")
    if len(present) == 2:
        raise ValueError(f"Ambiguous dataset file: both {plain} and {suffixed} exist")
    return present[0]


def _rows(path: Path, columns: tuple[str, ...]) -> Iterator[tuple[int, tuple[str, ...]]]:
    line = 1
    previous_limit = csv.field_size_limit(_FIELD_LIMIT)
    try:
        with path.open("rb") as raw:
            binary = gzip.GzipFile(fileobj=raw) if raw.peek(2).startswith(b"\x1f\x8b") else raw
            with TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                named = [column for column in header if column]
                if sorted(named) != sorted(columns) or len(header) > len(columns) + 1:
                    raise ValueError(
                        f"{path}: line 1: expected columns {', '.join(columns)} "
                        "with at most one unnamed index column"
                    )
                indexes = [header.index(column) for column in columns]
                line = reader.line_num + 1
                for row in reader:
                    if len(row) != len(header):
                        raise ValueError(
                            f"{path}: line {line}: expected {len(header)} fields, got {len(row)}"
                        )
                    yield line, tuple(row[index] for index in indexes)
                    line = reader.line_num + 1
    except (OSError, EOFError, zlib.error, UnicodeError, csv.Error) as exc:
        raise ValueError(f"{path}: reading CSV record starting at line {line}: {exc}") from exc
    finally:
        csv.field_size_limit(previous_limit)


def _valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _ratings(value: str, path: Path, line: int, column: str) -> dict[str, int]:
    try:
        node = ast.parse(value.strip(), mode="eval").body
        if not isinstance(node, ast.Dict):
            raise ValueError("expected a ratings dictionary")
        ratings = ast.literal_eval(node)
        if len(ratings) != len(node.keys):
            raise ValueError("duplicate item ID in ratings dictionary")
        for item, rating in ratings.items():
            if not _valid_id(item):
                raise ValueError("item ID must be a nonblank string")
            if not item.isascii():
                # Literal escapes can introduce unencodable IDs after UTF-8 decoding.
                item.encode("utf-8")
            if type(rating) is not int or rating not in (0, 1):
                raise ValueError("rating must be integer 0 or 1")
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError(f"{path}: line {line}: {column}: {exc}") from exc
    return ratings


@dataclass(slots=True)
class _Candidate:
    rank: tuple[int, str]
    ratings: dict[str, int]

    def __lt__(self, other: "_Candidate") -> bool:
        # Keep the worst retained (hash, ID) at the root.
        return self.rank > other.rank


def scan_train(root: Path | str, limit: int = 2000) -> tuple[Ratings, Counts]:
    """Return the lowest-ranked nonempty histories and exact preselection counts."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    path = _dataset_file(root, "user_ratings")
    users: set[str] = set()
    items: set[str] = set()
    interactions = 0
    sample: list[_Candidate] = []
    for line, (user, value, _) in _rows(path, _RATINGS_COLUMNS):
        if not _valid_id(user):
            raise ValueError(f"{path}: line {line}: userId must be nonblank")
        if user in users:
            raise ValueError(f"{path}: line {line}: duplicate userId")
        users.add(user)
        ratings = _ratings(value, path, line, "trainRatings")
        items.update(ratings)
        interactions += len(ratings)
        if limit and ratings:
            rank = (stable_hash(user), user)
            if len(sample) < limit:
                heapq.heappush(sample, _Candidate(rank, ratings))
            elif rank < sample[0].rank:
                heapq.heapreplace(sample, _Candidate(rank, ratings))
    selected = {entry.rank[1]: entry.ratings for entry in sorted(sample, key=lambda x: x.rank)}
    return selected, (len(users), len(items), interactions)


def counts(
    ratings: Mapping[str, Mapping[str, int]], catalog: Iterable[str] | None = None
) -> Counts:
    """Count users, distinct items and interactions, optionally within a catalog."""
    allowed = None if catalog is None else set(catalog)
    users = interactions = 0
    distinct: set[str] = set()
    for history in ratings.values():
        items = history if allowed is None else history.keys() & allowed
        if allowed is None or items:
            users += 1
        distinct.update(items)
        interactions += len(items)
    return users, len(distinct), interactions


def split_train(train: Mapping[str, Mapping[str, int]]) -> tuple[Ratings, Ratings, Ratings]:
    """Assign the first two fifth-size hash blocks to A and V; keep the rest in H."""
    H, A, V = {}, {}, {}
    for user, history in train.items():
        ranked = sorted(history, key=lambda item: (stable_hash(user, item), item))
        fifth = len(ranked) // 5
        H[user] = {item: history[item] for item in ranked[2 * fifth :]}
        A[user] = {item: history[item] for item in ranked[:fifth]}
        V[user] = {item: history[item] for item in ranked[fifth : 2 * fifth]}
    return H, A, V


def catalog_items(H: Mapping[str, Mapping[str, int]], limit: int = 20000) -> list[str]:
    """Rank items by positive H interactions, then ID, before checking metadata."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    popularity = Counter(
        item for history in H.values() for item, rating in history.items() if rating == 1
    )
    return heapq.nsmallest(limit, popularity, key=lambda item: (-popularity[item], item))


def load_articles(root: Path | str, ids: Iterable[str]) -> dict[str, tuple[str, str]]:
    """Keep title and content separate for pair features and examples."""
    requested = set(ids)
    if not requested:
        return {}
    path = _dataset_file(root, "item_meta")
    texts = {}
    seen = set()
    for line, (item, title, content) in _rows(path, _META_COLUMNS):
        if not _valid_id(item):
            raise ValueError(f"{path}: line {line}: itemId must be nonblank")
        if item in requested:
            if item in seen:
                raise ValueError(f"{path}: line {line}: duplicate requested itemId")
            seen.add(item)
            if title.strip() or content.strip():
                texts[item] = (title.strip(), content.strip())
    return texts


def load_test(root: Path | str, users: Iterable[str]) -> Ratings:
    """On explicit request, return complete test histories for selected users."""
    requested = set(users)
    if not requested:
        return {}
    path = _dataset_file(root, "user_ratings")
    test: Ratings = {}
    for line, (user, _, value) in _rows(path, _RATINGS_COLUMNS):
        if not _valid_id(user):
            raise ValueError(f"{path}: line {line}: userId must be nonblank")
        if user in requested:
            if user in test:
                raise ValueError(f"{path}: line {line}: duplicate requested userId")
            test[user] = _ratings(value, path, line, "testRatings")
    missing = requested - test.keys()
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} selected user(s) in test data")
    return test
