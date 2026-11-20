"""Score search against labelled queries in data/eval.tsv.

Each line is `query<TAB>tweet_id<TAB>label`. The file names real bookmarks, so
it stays in the gitignored data directory.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from . import search as search_mod

DEPTH = 20


def load(path: Path) -> list[tuple[str, str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [tuple(line.split("\t")) for line in lines if line.strip()]


def score(ranks: list[int | None]) -> dict[str, float]:
    """`ranks` holds each query's 1-based rank of its answer, or None if missed."""
    count = len(ranks)
    return {
        "n": count,
        "r@1": sum(r == 1 for r in ranks if r) / count,
        "r@5": sum(r <= 5 for r in ranks if r) / count,
        "mrr": sum(1 / r for r in ranks if r) / count,
    }


def run(conn: sqlite3.Connection, cases: list[tuple[str, str, str]]) -> dict[str, dict[str, float]]:
    """Scores for every label, and for all cases together under `all`."""
    groups: dict[str, list[int | None]] = {"all": []}
    for query, tweet_id, label in cases:
        ids = [hit.tweet_id for hit in search_mod.search(conn, query, limit=DEPTH)]
        rank = ids.index(tweet_id) + 1 if tweet_id in ids else None
        groups["all"].append(rank)
        groups.setdefault(label, []).append(rank)
    return {label: score(ranks) for label, ranks in groups.items()}
