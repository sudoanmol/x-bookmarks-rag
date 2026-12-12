"""Score search two ways, both from files in the gitignored data directory.

Known-item (`eval.tsv`): each line is `query<TAB>tweet_id<TAB>label`, a query
written from one passage, scored by where that one bookmark ranks.

Graded (`eval_queries.jsonl` + `judgments.jsonl`): real queries agents sent
to search_bookmarks, with their filters. Every (query, bookmark) pair in a
pool is graded 0, 1, or 2 for relevance, so a query can have many right
answers, as a broad topic search does. The pool is the union of the hybrid,
dense-only, and keyword-only top results, so a later change that surfaces a
bookmark one ranker missed usually still finds it judged.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from . import judge
from . import search as search_mod

DEPTH = 20
POOL_DEPTH = 30
# Each single ranker adds its top 25: depth 30 for all three was 2,206 pairs
# over the 50 queries, this is 1,889.
SINGLE_DEPTH = 25
# Chunks to ask each single ranker for: enough to reach POOL_DEPTH bookmarks.
POOL_CHUNKS = 300
NDCG_AT = 10
RECALL_AT = 25
WORKERS = 4

PASSAGE_CHARS = 500
DESCRIPTION_CHARS = 400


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


# --------------------------------------------------------------------------
# graded
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Query:
    query: str
    # The limit the agent asked for. Kept for the record; scoring uses fixed depths.
    limit: int = 10
    author: str | None = None
    source: str | None = None
    after: date | None = None
    before: date | None = None
    saved_after: date | None = None

    def filters(self) -> dict:
        return {
            "author": self.author, "source": self.source, "after": self.after,
            "before": self.before, "saved_after": self.saved_after,
        }


def load_queries(path: Path) -> list[Query]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        for key in ("after", "before", "saved_after"):
            if raw.get(key):
                raw[key] = date.fromisoformat(raw[key])
        out.append(Query(**raw))
    return out


Judgments = dict[tuple[str, str], int]


def load_judgments(path: Path) -> Judgments:
    """The latest grade for each (query, tweet_id). A missing file is no grades."""
    out: Judgments = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[(row["query"], row["tweet_id"])] = row["grade"]
    return out


def append_judgments(path: Path, query: str, grades: dict[str, int]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for tweet_id, grade in grades.items():
            row = {"query": query, "tweet_id": tweet_id, "grade": grade, "model": judge.MODEL}
            fh.write(json.dumps(row) + "\n")


def _bookmark_order(conn: sqlite3.Connection, ranks: dict[int, int], depth: int) -> list[str]:
    """Collapse chunk ranks to bookmarks, each placed by its best chunk."""
    if not ranks:
        return []
    placeholders = ",".join("?" * len(ranks))
    rows = conn.execute(
        f"""
        SELECT c.id, c.tweet_id FROM chunks c JOIN bookmarks b USING(tweet_id)
        WHERE c.id IN ({placeholders}) AND b.removed_at IS NULL
        """,
        list(ranks),
    ).fetchall()
    best: dict[str, int] = {}
    for row in rows:
        rank = ranks[row["id"]]
        if rank < best.get(row["tweet_id"], math.inf):
            best[row["tweet_id"]] = rank
    return sorted(best, key=best.get)[:depth]


def pool(conn: sqlite3.Connection, q: Query) -> list[str]:
    """The hybrid top POOL_DEPTH, then what dense or keyword alone adds from
    their top SINGLE_DEPTH, in first-seen order."""
    allowed = search_mod.allowed_chunks(conn, **q.filters())
    dense = search_mod._vector_ranks(conn, q.query, POOL_CHUNKS, allowed)
    lexical = search_mod._lexical_ranks(conn, q.query, POOL_CHUNKS, allowed)
    seen = dict.fromkeys(hybrid_ranking(conn, q, POOL_DEPTH))
    seen.update(dict.fromkeys(_bookmark_order(conn, dense, SINGLE_DEPTH)))
    seen.update(dict.fromkeys(_bookmark_order(conn, lexical, SINGLE_DEPTH)))
    return list(seen)


def ndcg(ids: list[str], grades: dict[str, int], k: int = NDCG_AT) -> float:
    """Gains are 2^grade - 1. The ideal ranking uses every judged bookmark."""
    def dcg(values: list[int]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(values[:k]))

    ideal = dcg(sorted(grades.values(), reverse=True))
    return dcg([grades.get(tweet_id, 0) for tweet_id in ids]) / ideal if ideal else 0.0


def recall(ids: list[str], grades: dict[str, int], k: int = RECALL_AT) -> float:
    """Share of judged-relevant (grade 1 or 2) bookmarks found in the top k."""
    relevant = {tweet_id for tweet_id, g in grades.items() if g > 0}
    return len(relevant & set(ids[:k])) / len(relevant) if relevant else 0.0


@dataclass
class GradedScore:
    n: int
    ndcg: float
    recall: float
    # Top-NDCG_AT results no one has graded, summed over queries. Scored as 0.
    unjudged: int
    per_query: list[dict] = field(default_factory=list)


Ranker = Callable[[sqlite3.Connection, Query, int], list[str]]


def hybrid_ranking(conn: sqlite3.Connection, q: Query, depth: int) -> list[str]:
    return [hit.tweet_id for hit in search_mod.search(conn, q.query, limit=depth, **q.filters())]


def run_graded(
    conn: sqlite3.Connection,
    queries: list[Query],
    judgments: Judgments,
    ranker: Ranker = hybrid_ranking,
) -> GradedScore:
    """A query with nothing judged relevant has no nDCG, so it stays out of
    the means; its unjudged results still count."""
    depth = max(NDCG_AT, RECALL_AT)
    rows = []
    for q in queries:
        ids = ranker(conn, q, depth)
        grades = {tweet_id: g for (query, tweet_id), g in judgments.items() if query == q.query}
        rows.append(
            {
                "query": q.query,
                "scored": any(grades.values()),
                "ndcg": ndcg(ids, grades),
                "recall": recall(ids, grades),
                "unjudged": [t for t in ids[:NDCG_AT] if t not in grades],
            }
        )
    scored = [r for r in rows if r["scored"]]
    count = len(scored) or 1
    return GradedScore(
        n=len(scored),
        ndcg=sum(r["ndcg"] for r in scored) / count,
        recall=sum(r["recall"] for r in scored) / count,
        unjudged=sum(len(r["unjudged"]) for r in rows),
        per_query=rows,
    )


def describe(conn: sqlite3.Connection, tweet_id: str, query: str) -> str:
    """What the grader reads about one bookmark.

    Mostly fixed, so a grade does not depend on which ranker found it: the
    post, the quote, the start of each page, the photo text. One part follows
    the query: the bookmark's own best passage for it, so a long page whose
    relevant part is deep inside still shows that part.
    """
    row = conn.execute(
        """
        SELECT b.text, b.quoted_text, b.created_at, a.screen_name
        FROM bookmarks b LEFT JOIN authors a USING(author_id) WHERE b.tweet_id = ?
        """,
        (tweet_id,),
    ).fetchone()
    parts = [f"@{row['screen_name'] or 'unknown'}, posted {(row['created_at'] or '')[:10]}"]
    parts.append(f"Post: {(row['text'] or '')[:800]}")
    if row["quoted_text"]:
        parts.append(f"Quoted post: {row['quoted_text'][:400]}")

    chunks = conn.execute(
        "SELECT id, source, ref, position, title, text FROM chunks WHERE tweet_id = ? ORDER BY id",
        (tweet_id,),
    ).fetchall()
    starts = [c for c in chunks if c["position"] == 0 and c["source"] in ("article", "link", "video")]
    for c in starts[:3]:
        parts.append(f"{c['source'].title()} ({c['ref']}): {c['text'][:DESCRIPTION_CHARS]}")
    for c in [c for c in chunks if c["source"] == "image"][:2]:
        parts.append(f"Photo: {c['text'][:300]}")

    deeper = {c["id"] for c in chunks if c["position"] > 0}
    if deeper:
        hits = search_mod.search_chunks(conn, query, deeper, limit=1)
        if hits:
            parts.append(f"Best passage for the request: {search_mod.snippet(hits[0].text, query, PASSAGE_CHARS)}")
    return "\n".join(parts)


def grade_pairs(
    conn: sqlite3.Connection,
    pairs: dict[str, list[str]],
    path: Path,
    log: Callable[[str], None] = print,
    grader: Callable[[str, dict[str, str]], dict[str, int]] = judge.grade,
) -> int:
    """Grade every (query, tweet_id) in `pairs` and append each batch to `path`.

    Batches write as they finish, so a stopped run keeps what it graded.
    """
    batches = []
    for query, ids in pairs.items():
        for start in range(0, len(ids), judge.BATCH):
            chunk = ids[start : start + judge.BATCH]
            batches.append((query, {t: describe(conn, t, query) for t in chunk}))
    total = sum(len(ids) for ids in pairs.values())
    log(f"Grading {total} pairs in {len(batches)} calls to {judge.MODEL}, {WORKERS} at a time.")

    graded = failed = 0
    with ThreadPoolExecutor(WORKERS) as pool_:
        futures = {pool_.submit(grader, query, docs): query for query, docs in batches}
        for future in as_completed(futures):
            query = futures[future]
            try:
                grades = future.result()
            except Exception as exc:  # one bad reply should not lose the rest
                failed += 1
                log(f"failed: {query!r}: {exc}")
                continue
            append_judgments(path, query, grades)
            graded += len(grades)
            log(f"{graded}/{total} graded  ({query[:60]})")
    if failed:
        log(f"{failed} calls failed. Run again to retry them.")
    return graded
