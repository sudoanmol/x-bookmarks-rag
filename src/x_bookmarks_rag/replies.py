"""Fetch the post each bookmarked reply answers, without the X login.

A saved reply ("this is the right call", "link?") often means nothing alone.
The raw pages name the post it answers (`in_reply_to_status_id_str`), and
`normalize` records that in `replies.parent_id`. This module reads the parent
from X's public embed endpoint, the one websites use to show an embedded
post. It sends no cookies, so the owner's account is never involved: the
owner parked logged-in thread capture on 2026-12-11 because opening one post
page after another looks like a bot.

Limits of the endpoint: a long post comes back cut to about 275 characters
(`note_tweet` carries only an id), and it returns no replies, so this gives
the post above a reply, never the thread below a post.

X's whole answer is saved to `data/raw/replies/<parent_id>.json` and the row
is derived from it, so a parsing change never needs a second request.
"""

from __future__ import annotations

import html
import json
import math
import random
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import config, db

ENDPOINT = "https://cdn.syndication.twimg.com/tweet-result"
# One request at a time, a person's pace. The endpoint limits by address.
DELAY_S = (1.0, 2.0)
MAX_ATTEMPTS = 2
# Failed requests in a row that mean the endpoint is refusing this address.
FAILURES_TO_STOP = 2

SHORT_LINK = re.compile(r"\s*https://t\.co/\w+")


def token(post_id: str) -> str:
    """The token react-tweet sends: `((id / 1e15) * Math.PI).toString(36)` without
    zeros or the point. The endpoint answers `{}` when it is missing."""
    value = int(post_id) / 1e15 * math.pi
    whole, fraction = int(value), value - int(value)
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    out = ""
    while whole:
        whole, rest = divmod(whole, 36)
        out = digits[rest] + out
    for _ in range(11):
        fraction *= 36
        out += digits[int(fraction)]
        fraction -= int(fraction)
    return out.replace("0", "")


class Refused(RuntimeError):
    """The endpoint said 429, or stopped answering. The rest waits for the next sync."""


@dataclass
class Job:
    tweet_id: str
    parent_id: str


def raw_path(parent_id: str) -> Path:
    return config.RAW_DIR / "replies" / f"{parent_id}.json"


def pending(conn: sqlite3.Connection, *, retry_failed: bool = False) -> list[Job]:
    """Live bookmarked replies whose parent has not been fetched."""
    jobs = []
    for row in conn.execute(
        """
        SELECT r.tweet_id, r.parent_id, r.attempts, r.error
          FROM replies r JOIN bookmarks b USING(tweet_id)
         WHERE b.removed_at IS NULL
         ORDER BY b.sort_index DESC
        """
    ):
        if raw_path(row["parent_id"]).exists():
            continue
        if not row["attempts"] or retry_failed or row["attempts"] < MAX_ATTEMPTS:
            jobs.append(Job(row["tweet_id"], row["parent_id"]))
    return jobs


# --------------------------------------------------------------------------
# Parsing. Network-free, so it is fully testable.
# --------------------------------------------------------------------------


def parse(payload: dict) -> tuple[str | None, str | None, str | None]:
    """(author, text, error) from one endpoint answer."""
    if payload.get("__typename") != "Tweet" or "text" not in payload:
        return None, None, f"no post: {payload.get('__typename') or 'empty answer'}"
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
    author = (payload.get("user") or {}).get("screen_name")
    return author, text, None


def load(conn: sqlite3.Connection) -> int:
    """Derive every fetched parent again from its saved answer. Returns how many changed."""
    changed = 0
    for row in conn.execute("SELECT tweet_id, parent_id, author, text, error FROM replies").fetchall():
        path = raw_path(row["parent_id"])
        if not path.exists():
            continue
        found = parse(json.loads(path.read_text()))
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
    try:
        reply = client.get(ENDPOINT, params={"id": job.parent_id, "token": token(job.parent_id)})
    except httpx.HTTPError as exc:
        return f"request failed: {exc}"
    if reply.status_code == 429:
        raise Refused("X's embed endpoint rate-limited this address; the rest waits for the next sync")
    if reply.status_code == 404:
        return "no post: deleted or protected"
    if reply.status_code != 200:
        return f"endpoint answered {reply.status_code}"
    try:
        payload = reply.json()
    except ValueError:
        return "endpoint answered with no JSON"
    if not payload.get("__typename"):
        # `{}` is what a bad request gets, not a fact about the post.
        return "endpoint answered {}"
    path = raw_path(job.parent_id)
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
            error = fetch(client, job)
            failures = failures + 1 if error and not error.startswith("no post") else 0
            if failures >= FAILURES_TO_STOP:
                raise Refused(f"X's embed endpoint stopped answering ({error}); the rest waits for the next sync")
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
