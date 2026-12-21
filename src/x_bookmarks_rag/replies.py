"""Fetch the post each bookmarked reply answers, without the X login.

A saved reply ("this is the right call", "link?") often means nothing alone.
The raw pages name the post it answers, and `normalize` records that in
`replies.parent_id`. This module reads the parent from FxTwitter
(`api.fxtwitter.com`), an open-source public service that returns a post's
full text without a login. It sends no cookies, so the owner's account is
never involved: the owner parked logged-in thread capture on 2026-12-11
because opening one post page after another looks like a bot. FxTwitter sees
which public post IDs are asked for (owner said "go" on 2026-12-11). It does
not return replies, so this gives the post above a reply, never the thread
below a post.

Until 2026-12-21 parents came from X's public embed endpoint
(`cdn.syndication.twimg.com/tweet-result`), with FxTwitter only for the full
text of a long one. X now answers that endpoint with 403 for every caller.
Answers are saved to `data/raw/replies/`: `<parent_id>.full.json` from
FxTwitter, and `<parent_id>.json` from the embed endpoint for parents fetched
before. The row is derived from them, so a parsing change never needs a
second request.
"""

from __future__ import annotations

import html
import json
import random
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import config, db

ENDPOINT = "https://api.fxtwitter.com/i/status/{id}"
# One request at a time, a person's pace.
DELAY_S = (1.0, 2.0)
MAX_ATTEMPTS = 2
# Failed requests in a row that mean the endpoint is refusing this address.
FAILURES_TO_STOP = 2

SHORT_LINK = re.compile(r"\s*https://t\.co/\w+")


class Refused(RuntimeError):
    """The endpoint said 429, or stopped answering. The rest waits for the next sync."""


@dataclass
class Job:
    tweet_id: str
    parent_id: str


def raw_path(parent_id: str) -> Path:
    """X's embed endpoint's answer, for parents fetched before 2026-12-21."""
    return config.RAW_DIR / "replies" / f"{parent_id}.json"


def full_path(parent_id: str) -> Path:
    """FxTwitter's answer."""
    return config.RAW_DIR / "replies" / f"{parent_id}.full.json"


def fetched(parent_id: str) -> bool:
    """FxTwitter's answer is saved, or X's whole answer is: a long post that
    X cut still needs FxTwitter's full text."""
    return full_path(parent_id).exists() or (raw_path(parent_id).exists() and not _is_long(parent_id))


def _is_long(parent_id: str) -> bool:
    """X's answer is saved and says the post is longer than it sent."""
    path = raw_path(parent_id)
    return path.exists() and "note_tweet" in json.loads(path.read_text())


def pending(conn: sqlite3.Connection, *, retry_failed: bool = False) -> list[Job]:
    """Live bookmarked replies whose parent, or a long parent's full text, is not fetched."""
    jobs = []
    for row in conn.execute(
        """
        SELECT r.tweet_id, r.parent_id, r.attempts, r.error
          FROM replies r JOIN bookmarks b USING(tweet_id)
         WHERE b.removed_at IS NULL
         ORDER BY b.sort_index DESC
        """
    ):
        if fetched(row["parent_id"]):
            continue
        if not row["attempts"] or retry_failed or row["attempts"] < MAX_ATTEMPTS:
            jobs.append(Job(row["tweet_id"], row["parent_id"]))
    return jobs


# --------------------------------------------------------------------------
# Parsing. Network-free, so it is fully testable.
# --------------------------------------------------------------------------


def parse(payload: dict | None, full: dict | None = None) -> tuple[str | None, str | None, str | None]:
    """(author, text, error) from FxTwitter's answer, or else X's embed answer."""
    tweet = (full or {}).get("tweet")
    if tweet:
        # FxTwitter's text is plain, with links expanded and the reply's
        # leading @handles and media links already left out.
        return (tweet.get("author") or {}).get("screen_name"), (tweet.get("text") or "").strip(), None
    payload = payload or {}
    if payload.get("__typename") != "Tweet" or "text" not in payload:
        return None, None, f"no post: {payload.get('__typename') or 'empty answer'}"
    author = (payload.get("user") or {}).get("screen_name")
    # A reply opens with @handles X added; display_text_range starts after
    # them. Only the start is used: the end shifts with escapes and links.
    start = (payload.get("display_text_range") or [0])[0]
    # Like legacy.full_text, this text arrives HTML-escaped.
    text = html.unescape(payload["text"][start:])
    for url in (payload.get("entities") or {}).get("urls") or []:
        if url.get("url") and url.get("expanded_url"):
            text = text.replace(url["url"], url["expanded_url"])
    # What is left of t.co is a photo or video link, which says nothing.
    text = SHORT_LINK.sub("", text).strip()
    return author, text, None


def load(conn: sqlite3.Connection) -> int:
    """Derive every fetched parent again from its saved answer. Returns how many changed."""
    changed = 0
    for row in conn.execute("SELECT tweet_id, parent_id, author, text, error FROM replies").fetchall():
        path, full = raw_path(row["parent_id"]), full_path(row["parent_id"])
        if not path.exists() and not full.exists():
            continue
        found = parse(
            json.loads(path.read_text()) if path.exists() else None,
            json.loads(full.read_text()) if full.exists() else None,
        )
        if found != (row["author"], row["text"], row["error"]):
            _store(conn, row["tweet_id"], *found)
            changed += 1
    conn.commit()
    return changed


def _store(conn: sqlite3.Connection, tweet_id: str, author: str | None, text: str | None, error: str | None) -> None:
    conn.execute(
        "UPDATE replies SET author = ?, text = ?, error = ?, updated_at = ? WHERE tweet_id = ?",
        (author, text, error, db.now_iso(), tweet_id),
    )


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------


def fetch(client: httpx.Client, job: Job) -> str | None:
    """Fetch and save one parent. Returns an error, or None when it was saved."""
    if fetched(job.parent_id):
        return None
    try:
        reply = client.get(ENDPOINT.format(id=job.parent_id))
    except httpx.HTTPError as exc:
        return f"request failed: {exc}"
    if reply.status_code == 429:
        raise Refused("FxTwitter rate-limited this address; the rest waits for the next sync")
    try:
        payload = reply.json()
    except ValueError:
        return f"FxTwitter answered {reply.status_code} with no JSON"
    if reply.status_code in (401, 403, 404):
        # `{"code": 404, "message": "NOT_FOUND"}`: deleted, or protected.
        return f"no post: {payload.get('message') or reply.status_code}"
    if reply.status_code != 200 or not isinstance(payload.get("tweet"), dict):
        return f"FxTwitter answered {reply.status_code} without a post"
    path = full_path(job.parent_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(reply.text)
    return None


def run(
    conn: sqlite3.Connection,
    jobs: list[Job],
    *,
    client: httpx.Client | None = None,
    on_progress: Callable[[int, int, Job, str | None], None] | None = None,
) -> dict[str, int]:
    tally = {"ok": 0, "failed": 0}
    failures = 0
    own = client is None
    client = client or httpx.Client(timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    try:
        for done, job in enumerate(jobs, 1):
            fetched_before = fetched(job.parent_id)
            error = fetch(client, job)
            failures = failures + 1 if error and not error.startswith("no post") else 0
            if failures >= FAILURES_TO_STOP:
                raise Refused(f"FxTwitter stopped answering ({error}); the rest waits for the next sync")
            if not fetched_before:
                conn.execute(
                    "UPDATE replies SET attempts = attempts + 1, error = ?, updated_at = ? WHERE tweet_id = ?",
                    (error, db.now_iso(), job.tweet_id),
                )
                conn.commit()
            tally["failed" if error else "ok"] += 1
            if on_progress:
                on_progress(done, len(jobs), job, error)
            if done < len(jobs):
                time.sleep(random.uniform(*DELAY_S))
    finally:
        load(conn)
        if own:
            client.close()
    return tally
