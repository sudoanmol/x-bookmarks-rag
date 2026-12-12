"""Fetch the post each bookmarked reply answers, without the X login.

A saved reply ("this is the right call", "link?") often means nothing alone.
The raw pages name the post it answers (`in_reply_to_status_id_str`), and
`normalize` records that in `replies.parent_id`. This module reads the parent
from X's public embed endpoint, the one websites use to show an embedded
post. It sends no cookies, so the owner's account is never involved: the
owner parked logged-in thread capture on 2026-12-11 because opening one post
page after another looks like a bot.

X's endpoint cuts a long post to about 275 characters (`note_tweet` carries
only an id), so a long parent is fetched once more from FxTwitter
(`api.fxtwitter.com`), an open-source public service that returns the full
text, also without a login. It sees which public post IDs are asked for. If it
fails, the cut text stays and the next sync tries again. Neither returns
replies, so this gives the post above a reply, never the thread below a post.

Both answers are saved to `data/raw/replies/` (`<parent_id>.json`, and
`<parent_id>.full.json` for a long post), and the row is derived from them, so
a parsing change never needs a second request.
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
FULL_ENDPOINT = "https://api.fxtwitter.com/i/status/{id}"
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


def full_path(parent_id: str) -> Path:
    return config.RAW_DIR / "replies" / f"{parent_id}.full.json"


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
        if raw_path(row["parent_id"]).exists():
            if _is_long(row["parent_id"]) and not full_path(row["parent_id"]).exists():
                jobs.append(Job(row["tweet_id"], row["parent_id"]))
            continue
        if not row["attempts"] or retry_failed or row["attempts"] < MAX_ATTEMPTS:
            jobs.append(Job(row["tweet_id"], row["parent_id"]))
    return jobs


# --------------------------------------------------------------------------
# Parsing. Network-free, so it is fully testable.
# --------------------------------------------------------------------------


def parse(payload: dict, full: dict | None = None) -> tuple[str | None, str | None, str | None]:
    """(author, text, error) from X's answer, and FxTwitter's for a long post."""
    if payload.get("__typename") != "Tweet" or "text" not in payload:
        return None, None, f"no post: {payload.get('__typename') or 'empty answer'}"
    author = (payload.get("user") or {}).get("screen_name")
    full_text = ((full or {}).get("tweet") or {}).get("text")
    if full_text:
        # FxTwitter's text is plain, with links expanded and the reply's
        # leading @handles already left out.
        return author, full_text.strip(), None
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
        path = raw_path(row["parent_id"])
        if not path.exists():
            continue
        full = full_path(row["parent_id"])
        found = parse(json.loads(path.read_text()), json.loads(full.read_text()) if full.exists() else None)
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
    if raw_path(job.parent_id).exists():
        return None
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


def fetch_full(client: httpx.Client, parent_id: str) -> str | None:
    """Save FxTwitter's full text of a long post. Returns an error, or None."""
    try:
        reply = client.get(FULL_ENDPOINT.format(id=parent_id))
        payload = reply.json()
    except (httpx.HTTPError, ValueError) as exc:
        # A missing post gets an HTML page with status 200.
        return f"FxTwitter gave no post: {type(exc).__name__}"
    if reply.status_code != 200 or not (payload.get("tweet") or {}).get("text"):
        return f"FxTwitter answered {reply.status_code} without a post"
    full_path(parent_id).write_text(reply.text)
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
            fetched_before = raw_path(job.parent_id).exists()
            error = fetch(client, job)
            failures = failures + 1 if error and not error.startswith("no post") else 0
            if failures >= FAILURES_TO_STOP:
                raise Refused(f"X's embed endpoint stopped answering ({error}); the rest waits for the next sync")
            if not fetched_before:
                conn.execute(
                    "UPDATE replies SET attempts = attempts + 1, error = ?, updated_at = ? WHERE tweet_id = ?",
                    (error, db.now_iso(), job.tweet_id),
                )
                conn.commit()
            tally["failed" if error else "ok"] += 1
            if on_progress:
                on_progress(done, len(jobs), job, error)
            if not error and _is_long(job.parent_id) and not full_path(job.parent_id).exists():
                time.sleep(random.uniform(*DELAY_S))
                # Not counted against the parent: the cut text stays, and the
                # next sync asks again.
                if (full_error := fetch_full(client, job.parent_id)) and on_progress:
                    on_progress(done, len(jobs), job, f"full text: {full_error}")
            if done < len(jobs):
                time.sleep(random.uniform(*DELAY_S))
    finally:
        load(conn)
        if own:
            client.close()
    return tally
