"""Fetch the rest of the thread around a bookmarked post.

The Bookmarks page holds only the saved post. When it opens a thread ("🧵",
"1/"), points below ("link in the replies", "👇"), or is itself a reply, the
substance is in the posts around it. This module opens the post's page with
the X session and reads the `TweetDetail` GraphQL response the page loads
anyway, so nothing is scraped from the DOM and nothing is scrolled.

Kept: the posts above the saved one (the context of a reply), and every post
X marks `SelfThread` by the saved post's author (the thread itself, and the
author's later "here's the link" replies). Other people's replies are left
out: in 9 of 10 threads sampled on 2026-12-11 they were noise.

X's whole response is saved to `data/raw/threads/<tweet_id>.json`, replies
included, and the document is derived from it. So a change to what is kept
applies to every thread already fetched (`rebuild`), with no second visit.

A thread is a `documents` row with kind 'thread', keyed by the post URL plus
`/thread`, so chunking, search, and read_document treat it like any page.
Links posted inside the thread go to `thread_links`, which extract fetches
like any other link.

Pacing follows X's own `x-rate-limit-remaining` and `x-rate-limit-reset`
headers. On 2026-12-11 X stopped answering after 43 posts in 6 minutes
without ever sending a 429, so two silent pages in a row also end the stage.
"""

from __future__ import annotations

import html
import json
import random
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from . import config, parse
from .extract import MAX_ATTEMPTS, Document, save

# Text that says the post continues: a thread marker, or a pointer below.
CONTINUES = re.compile(
    r"🧵|👇|⬇️|↓|\bthread\b|(^|\s)\(?1/\d*\)?(\s|$)|\bbelow\b|\bin (the )?(replies|reply|comments)\b",
    re.IGNORECASE,
)

# Pause between posts, so the pages read like a person's.
DELAY_S = (4.0, 7.0)
RESPONSE_WAIT_MS = 10_000
# Requests left in X's window at which to wait for the window to reset, and
# the longest wait worth making; past that the rest waits for the next sync.
RESERVE = 3
MAX_WAIT_S = 16 * 60
# Silent pages in a row that mean X has stopped serving this session.
SILENT_TO_STOP = 2


def raw_path(tweet_id: str) -> Path:
    return config.RAW_DIR / "threads" / f"{tweet_id}.json"


class RateLimited(RuntimeError):
    """X answered 429. The rest waits for the next sync."""


@dataclass
class Job:
    url: str  # the documents key: the post URL plus /thread
    page: str  # the post URL the browser opens
    tweet_id: str


def pending(conn: sqlite3.Connection, *, retry_failed: bool = False) -> list[Job]:
    """Bookmarks whose thread may hold more: replies, and posts that say so.

    A thread with a saved response is never fetched again. A failed one is
    retried until it runs out of attempts, like extract.
    """
    done = {
        row["url"]: -1 if not row["error"] else row["attempts"]
        for row in conn.execute("SELECT url, error, attempts FROM documents WHERE kind = 'thread'")
    }
    jobs: list[Job] = []
    for row in conn.execute(
        """
        SELECT b.tweet_id, b.text, b.conversation_id, a.screen_name
          FROM bookmarks b JOIN authors a USING(author_id)
         WHERE b.removed_at IS NULL
         ORDER BY b.sort_index DESC
        """
    ):
        is_reply = row["conversation_id"] and row["conversation_id"] != row["tweet_id"]
        if not (is_reply or CONTINUES.search(row["text"] or "")):
            continue
        page = f"https://x.com/{row['screen_name']}/status/{row['tweet_id']}"
        url = f"{page}/thread"
        if raw_path(row["tweet_id"]).exists():
            continue
        attempts = done.get(url, -1)
        if attempts < 0 or retry_failed or attempts < MAX_ATTEMPTS:
            jobs.append(Job(url, page, row["tweet_id"]))
    return jobs


# --------------------------------------------------------------------------
# Parsing. Network-free, so it is fully testable.
# --------------------------------------------------------------------------


def _items(payload: dict) -> Iterator[tuple[dict, str | None]]:
    """Every tweet in a TweetDetail response, in page order, with X's display type."""
    instructions = parse.dig(payload, "data", "threaded_conversation_with_injections_v2", "instructions") or []
    for instruction in instructions:
        for entry in instruction.get("entries") or []:
            content = entry.get("content") or {}
            items = [content] if content.get("entryType") == "TimelineTimelineItem" else [
                item.get("item") or {} for item in content.get("items") or []
            ]
            for item in items:
                item_content = item.get("itemContent") or {}
                tweet = parse.unwrap_tweet(parse.dig(item_content, "tweet_results", "result"))
                if tweet:
                    yield tweet, item_content.get("tweetDisplayType")


def posts(payload: dict, tweet_id: str) -> list[dict]:
    """The saved post, the posts above it, and its author's thread below it.

    Each post is {"tweet_id", "handle", "text", "links", "saved"}.
    """
    found = list(_items(payload))
    at = next((i for i, (tweet, _) in enumerate(found) if tweet.get("rest_id") == tweet_id), None)
    if at is None:
        return []
    author = parse.extract_author(found[at][0])["author_id"]

    kept = found[: at + 1] + [
        (tweet, kind)
        for tweet, kind in found[at + 1 :]
        if kind == "SelfThread" and parse.extract_author(tweet)["author_id"] == author
    ]
    out = []
    for tweet, _kind in kept:
        text, _long = parse.extract_text(tweet)
        out.append(
            {
                "tweet_id": tweet.get("rest_id"),
                "handle": parse.extract_author(tweet)["screen_name"],
                "text": text,
                "links": [link["url"] for link in parse.extract_links(tweet)],
                "saved": tweet.get("rest_id") == tweet_id,
            }
        )
    return out


def to_document(job: Job, found: list[dict]) -> Document:
    """One <p> per post. Only the posts other than the saved one count as words:
    a thread that adds nothing is stored with word_count 0, done and never served."""
    doc = Document(url=job.url, kind="thread", tweet_id=job.tweet_id, site="x.com")
    others = [post for post in found if not post["saved"]]
    handles = {post["handle"] for post in found}
    saved = next((post for post in found if post["saved"]), None)
    owner = saved["handle"] if saved else None
    doc.title = (
        f"Thread by @{owner} ({len(found)} posts)"
        if handles == {owner}
        else f"Conversation ({len(found)} posts)"
    )
    doc.author = owner
    doc.body = "\n".join(
        f"<p>@{html.escape(post['handle'] or 'unknown')}: {html.escape(post['text'])}</p>" for post in found
    )
    doc.word_count = sum(len(post["text"].split()) for post in others)
    return doc


def thread_links(found: list[dict]) -> list[str]:
    """Pages linked from the posts around the saved one. The saved post's own
    links are already in `links`."""
    seen: dict[str, None] = {}
    for post in found:
        if not post["saved"]:
            for url in post["links"]:
                seen.setdefault(url, None)
    return list(seen)


def save_links(conn: sqlite3.Connection, tweet_id: str, urls: list[str]) -> None:
    conn.execute("DELETE FROM thread_links WHERE tweet_id = ?", (tweet_id,))
    conn.executemany(
        "INSERT INTO thread_links(tweet_id, url) VALUES(?, ?)", [(tweet_id, url) for url in urls]
    )
    conn.commit()


# --------------------------------------------------------------------------
# Fetching. One browser with the X session, one post at a time (lesson 3).
# --------------------------------------------------------------------------


def derive(job: Job, payload: dict) -> tuple[Document, list[str]]:
    """The document and thread links for one saved response."""
    found = posts(payload, job.tweet_id)
    if not found:
        return Document(url=job.url, kind="thread", tweet_id=job.tweet_id, error="post not in the response"), []
    return to_document(job, found), thread_links(found)


def rebuild(conn: sqlite3.Connection) -> int:
    """Derive every thread again from its saved response. Returns how many changed."""
    changed = 0
    for row in conn.execute(
        "SELECT b.tweet_id, a.screen_name FROM bookmarks b JOIN authors a USING(author_id) "
        "WHERE b.removed_at IS NULL"
    ).fetchall():
        path = raw_path(row["tweet_id"])
        if not path.exists():
            continue
        page = f"https://x.com/{row['screen_name']}/status/{row['tweet_id']}"
        doc, links = derive(Job(f"{page}/thread", page, row["tweet_id"]), json.loads(path.read_text()))
        old = conn.execute(
            "SELECT title, body, word_count, error FROM documents WHERE url = ?", (doc.url,)
        ).fetchone()
        if old and tuple(old) == (doc.title, doc.body, doc.word_count, doc.error):
            continue
        save(conn, doc)
        save_links(conn, row["tweet_id"], links if not doc.error else [])
        changed += 1
    return changed


@dataclass
class Fetched:
    doc: Document
    links: list[str]
    silent: bool = False  # X sent no TweetDetail at all
    remaining: int | None = None  # requests left in X's window
    reset: float | None = None  # when the window resets, epoch seconds


def fetch(page, job: Job) -> Fetched:
    responses: list = []

    def handler(response) -> None:
        if "/i/api/graphql/" in response.url and response.url.split("?")[0].endswith("/TweetDetail"):
            responses.append(response)

    def failed(error: str, **extra) -> Fetched:
        return Fetched(Document(url=job.url, kind="thread", tweet_id=job.tweet_id, error=error), [], **extra)

    page.on("response", handler)
    try:
        page.goto(job.page, wait_until="domcontentloaded", timeout=30_000)
        waited = 0
        while not responses and waited < RESPONSE_WAIT_MS:
            page.wait_for_timeout(250)
            waited += 250
        if not responses:
            return failed("no TweetDetail response", silent=True)
        response = responses[0]
        headers = response.headers
        limits = {
            "remaining": int(headers["x-rate-limit-remaining"]) if "x-rate-limit-remaining" in headers else None,
            "reset": float(headers["x-rate-limit-reset"]) if "x-rate-limit-reset" in headers else None,
        }
        if response.status == 429:
            raise RateLimited("X rate-limited post pages; the rest waits for the next sync")
        if response.status != 200:
            return failed(f"TweetDetail answered {response.status}", **limits)
        text = response.text()
        path = raw_path(job.tweet_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        doc, links = derive(job, json.loads(text))
        return Fetched(doc, links, **limits)
    except RateLimited:
        raise
    except Exception as exc:
        return failed(str(exc).splitlines()[0][:200])
    finally:
        page.remove_listener("response", handler)


def pause(fetched: Fetched, log: Callable[[str], None] | None = None) -> None:
    """Wait before the next post: a person's pause, or X's window reset when it is nearly spent."""
    if fetched.remaining is not None and fetched.remaining <= RESERVE and fetched.reset:
        wait = fetched.reset - time.time() + 5
        if wait > MAX_WAIT_S:
            raise RateLimited(f"X's window resets in {wait / 60:.0f} min; the rest waits for the next sync")
        if wait > 0:
            if log:
                log(f"{fetched.remaining} requests left in X's window; waiting {wait / 60:.1f} min for it to reset")
            time.sleep(wait)
            return
    time.sleep(random.uniform(*DELAY_S))


def run(
    conn: sqlite3.Connection,
    jobs: list[Job],
    *,
    on_progress=None,
    log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    from playwright.sync_api import sync_playwright

    tally = {"ok": 0, "nothing_more": 0, "failed": 0}
    silent = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context(storage_state=str(config.STATE_PATH))
            page = context.new_page()
            for done, job in enumerate(jobs, 1):
                fetched = fetch(page, job)
                silent = silent + 1 if fetched.silent else 0
                if silent >= SILENT_TO_STOP:
                    # Not a fact about this post, so it costs no attempt.
                    raise RateLimited("X stopped answering post pages; the rest waits for the next sync")
                save(conn, fetched.doc)
                if not fetched.doc.error:
                    save_links(conn, job.tweet_id, fetched.links)
                doc = fetched.doc
                tally["failed" if doc.error else "ok" if doc.word_count else "nothing_more"] += 1
                if on_progress:
                    on_progress(done, len(jobs), doc, len(fetched.links))
                if done < len(jobs):
                    pause(fetched, log)
        finally:
            browser.close()
    return tally
