"""Extract readable documents with Defuddle inside a real browser.

A rendered page beats a fetched one: JavaScript sites return an empty shell to
plain HTTP, and Defuddle's site-specific extractors read the DOM. The library
covers X Articles, GitHub issues and pull requests, YouTube, Hacker News,
Substack, Reddit, and Wikipedia, so this module adds no per-site code.
"""

from __future__ import annotations

import csv
import html
import io
import re
import sqlite3
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from . import db, parse, session

BUNDLE = Path(__file__).parent / "vendor" / "defuddle.bundle.js"

# Below this, an extraction is treated as failed rather than stored as content.
THIN_WORDS = 60

# The documents worth serving. A short clip's transcript is real content at
# any length, so the floor applies to pages only.
READABLE_SQL = f"(d.word_count >= {THIN_WORDS} OR (d.kind = 'video' AND d.word_count > 0))"

# `Document.failed`, for a page's row. The error column alone does not mean
# failed: an article rescued from a short render keeps a note there.
FAILED_SQL = f"(d.error IS NOT NULL AND d.word_count < {THIN_WORDS})"


# Defuddle runs against `document`, so the page must already be rendered.
PARSE_JS = """(url) => {
    const p = new Defuddle(document, url, { markdown: true }).parse();
    return {
        title: p.title || null,
        author: p.author || null,
        site: p.site || null,
        published: p.published || null,
        language: p.language || null,
        wordCount: p.wordCount || 0,
        content: p.content || '',
    };
}"""

SHEET = re.compile(r"https://docs\.google\.com/spreadsheets/d/[\w-]+")

# An extraction below this share of the authoritative word count is truncated.
TRUNCATION_RATIO = 0.7


@dataclass
class Document:
    url: str
    kind: str
    depth: int = 0
    tweet_id: str | None = None
    title: str | None = None
    author: str | None = None
    site: str | None = None
    published: str | None = None
    body: str = ""
    word_count: int = 0
    lang: str | None = None
    error: str | None = None

    @property
    def failed(self) -> bool:
        """Nothing readable came back. A short render rescued by the GraphQL
        text carries an error too, but it is a whole document."""
        return bool(self.error) and self.word_count < THIN_WORDS


def looks_like_a_file(url: str) -> bool:
    """Binary targets make the browser download instead of render."""
    return bool(re.search(r"\.(pdf|zip|tar|gz|mp4|mp3|png|jpe?g|gif|webp|csv|xlsx?)$", urlparse(url).path, re.I))


def find_content_state(node) -> dict | None:
    """Locate `content_state` anywhere in a GraphQL payload."""
    if isinstance(node, dict):
        state = node.get("content_state")
        if isinstance(state, dict):
            return state
        for value in node.values():
            if (found := find_content_state(value)) is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            if (found := find_content_state(value)) is not None:
                return found
    return None


def article_text(payload: dict) -> str:
    state = find_content_state(payload)
    blocks = (state or {}).get("blocks") or []
    return "\n".join(block.get("text", "") for block in blocks).strip()


def connect() -> sqlite3.Connection:
    return db.connect()


def sheet_html(data: str) -> str:
    """One paragraph per spreadsheet row, without its empty cells."""
    rows = (" | ".join(cell.strip() for cell in row if cell.strip()) for row in csv.reader(io.StringIO(data)))
    return "".join(f"<p>{html.escape(row)}</p>" for row in rows if row)


def extract_sheet(doc: Document) -> Document:
    """A Sheet renders as a canvas with no text, but public ones export as CSV.

    ponytail: first tab only. Sending no cookies means private sheets fail here.
    """
    try:
        with urllib.request.urlopen(f"{SHEET.match(doc.url).group()}/export?format=csv", timeout=30) as reply:
            if "text/csv" not in reply.headers.get("Content-Type", ""):
                doc.error = "sheet is not public"
                return doc
            doc.body = sheet_html(reply.read().decode("utf-8", "replace"))
    except (OSError, csv.Error) as exc:
        doc.error = f"sheet export failed: {exc}"[:200]
        return doc
    doc.word_count = len(doc.body.split())
    if doc.word_count < THIN_WORDS:
        doc.error = f"thin extraction ({doc.word_count} words)"
    return doc


def extract_one(page, url: str, *, kind: str, tweet_id: str | None = None, depth: int = 0) -> Document:
    """Render a URL and pull the readable document out of it."""
    doc = Document(url=url, kind=kind, depth=depth, tweet_id=tweet_id)

    if looks_like_a_file(url):
        doc.error = "binary target, not a page"
        return doc

    if SHEET.match(url):
        return extract_sheet(doc)

    try:
        page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        page.wait_for_timeout(1_200)
        page.add_script_tag(path=str(BUNDLE))
        result = page.evaluate(PARSE_JS, url)

        # A JavaScript app can still be empty at domcontentloaded. Give it one
        # more chance to settle before calling the extraction a failure.
        if (result.get("wordCount") or 0) < THIN_WORDS:
            try:
                page.wait_for_load_state("networkidle", timeout=10_000)
            except Exception:
                pass
            page.add_script_tag(path=str(BUNDLE))
            retry = page.evaluate(PARSE_JS, url)
            if (retry.get("wordCount") or 0) > (result.get("wordCount") or 0):
                result = retry

        doc.title = result.get("title")
        doc.author = result.get("author")
        doc.site = result.get("site")
        doc.published = result.get("published")
        doc.lang = result.get("language")
        doc.body = result.get("content") or ""
        doc.word_count = result.get("wordCount") or 0

        if doc.word_count < THIN_WORDS:
            doc.error = f"thin extraction ({doc.word_count} words)"
    except Exception as exc:
        doc.error = str(exc).splitlines()[0][:200]

    return doc


def extract_x_article(page, url: str, tweet_id: str) -> Document:
    """Extract an X Article.

    Never scroll. The article view mounts and unmounts surrounding page
    elements as you move, so scrolling makes the extraction worse rather than
    fuller. The post page's HTML embeds the GraphQL copy of the text, which
    proves the rendered extraction was not truncated.
    """
    doc = Document(url=url, kind="x_article", tweet_id=tweet_id)

    try:
        response = page.goto(url, wait_until="domcontentloaded", timeout=30_000)
        embedded = parse.embedded_responses(response.text()) if response else []
        page.wait_for_timeout(3_500)
        page.add_script_tag(path=str(BUNDLE))
        result = page.evaluate(PARSE_JS, url)

        doc.title = result.get("title")
        doc.author = result.get("author")
        doc.site = result.get("site") or "X (Twitter)"
        doc.body = result.get("content") or ""
        doc.word_count = result.get("wordCount") or 0

        truth = max((article_text(payload) for payload in embedded), key=len, default="")

        if truth:
            expected = len(truth.split())
            if doc.word_count < expected * TRUNCATION_RATIO:
                # Keep the authoritative text rather than a partial render.
                doc.body = truth
                doc.word_count = expected
                doc.error = f"rendered extraction was short; used GraphQL text ({expected} words)"
        elif doc.word_count < THIN_WORDS:
            doc.error = f"thin extraction ({doc.word_count} words)"
    except Exception as exc:
        doc.error = str(exc).splitlines()[0][:200]

    return doc


def save(conn: sqlite3.Connection, doc: Document) -> None:
    conn.execute(
        """
        INSERT INTO documents(url, kind, depth, tweet_id, title, author, site,
                              published, body, word_count, lang, fetched_at,
                              attempts, error)
        VALUES(:url, :kind, :depth, :tweet_id, :title, :author, :site,
               :published, :body, :word_count, :lang, :now, 1, :error)
        ON CONFLICT(url) DO UPDATE SET
            title = excluded.title, author = excluded.author, site = excluded.site,
            published = excluded.published, body = excluded.body,
            word_count = excluded.word_count, lang = excluded.lang,
            fetched_at = excluded.fetched_at, error = excluded.error,
            attempts = documents.attempts + 1
        """,
        {**doc.__dict__, "now": db.now_iso()},
    )
    conn.commit()


# --------------------------------------------------------------------------
# Batch run
# --------------------------------------------------------------------------

# After two failures only a retry (weekly, or `--retry`) asks again. Most are
# 404s and paywalls, and another attempt costs 30 seconds to learn the same thing.
MAX_ATTEMPTS = 2

ARTICLE_SQL = """
SELECT b.tweet_id, a.screen_name AS handle
  FROM bookmarks b JOIN authors a ON a.author_id = b.author_id
 WHERE b.article_id IS NOT NULL AND b.removed_at IS NULL
 ORDER BY b.sort_index DESC
"""

LINK_SQL = """
SELECT DISTINCT l.url
  FROM links l JOIN bookmarks b ON b.tweet_id = l.tweet_id
 WHERE b.removed_at IS NULL
"""


@dataclass
class Job:
    url: str
    kind: str
    tweet_id: str | None = None


def pending(conn: sqlite3.Connection, *, retry_failed: bool = False) -> list[Job]:
    """List the documents still worth fetching.

    A URL that succeeded is never refetched, because a worse answer would
    overwrite the text. A URL that failed is retried until it runs out of
    attempts, so an interrupted run resumes where it stopped.
    """
    done: dict[str, int] = {}
    for row in conn.execute(f"SELECT url, attempts, {FAILED_SQL} AS failed FROM documents d"):
        done[row["url"]] = row["attempts"] if row["failed"] else -1

    def wanted(url: str) -> bool:
        attempts = done.get(url)
        if attempts is None:
            return True
        if attempts < 0:
            return False
        return retry_failed or attempts < MAX_ATTEMPTS

    jobs: list[Job] = []
    for row in conn.execute(ARTICLE_SQL):
        url = f"https://x.com/{row['handle']}/status/{row['tweet_id']}"
        if wanted(url):
            jobs.append(Job(url, "x_article", row["tweet_id"]))

    # A link document has no tweet_id: several bookmarks can share one page,
    # and the links table says which (see db.bookmark_documents).
    for row in conn.execute(LINK_SQL):
        if wanted(row["url"]):
            jobs.append(Job(row["url"], "link"))

    return jobs


# Fetching is almost all waiting on the network, so several browsers pay off.
# Four is where the gain flattened on this machine.
WORKERS = 4

# X throttles one session hitting it from several browsers at once: 61 of 153
# articles came back empty in parallel and every one of them succeeded on a
# serial retry. Links do not have this problem, because they are spread over
# hundreds of hosts. So articles get a single lane and links keep the rest.
ARTICLE_WORKERS = 1


def run(conn: sqlite3.Connection, jobs: list[Job], *, on_progress=None) -> dict[str, int]:
    """Fetch every job.

    Articles use the X session, one at a time. Links get contexts with no
    storage state, so an external site never sees the login.
    """
    import threading

    lock = threading.Lock()
    tally = {"ok": 0, "failed": 0}
    done = [0]
    total = len(jobs)
    crashes: list[Exception] = []

    def report(doc: Document) -> None:
        with lock:
            tally["failed" if doc.failed else "ok"] += 1
            done[0] += 1
            if on_progress:
                on_progress(done[0], total, doc)

    articles = [j for j in jobs if j.kind == "x_article"]
    links = [j for j in jobs if j.kind != "x_article"]
    lanes = [articles[i::ARTICLE_WORKERS] for i in range(ARTICLE_WORKERS)]
    lanes += [links[i::WORKERS] for i in range(WORKERS)]

    def lane_runner(lane: list[Job]) -> None:
        try:
            _worker(lane, report)
        except Exception as exc:
            crashes.append(exc)

    threads = [
        threading.Thread(target=lane_runner, args=(lane,), daemon=True)
        for lane in lanes
        if lane
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # A dead worker leaves its jobs unreported, so a tally alone would read as
    # a clean run with nothing to do.
    if crashes:
        raise RuntimeError(f"{len(crashes)} of {len(threads)} workers crashed: {crashes[0]}")
    return tally


def _worker(jobs: list[Job], report) -> None:
    """One browser, one database connection, one slice of the work.

    Playwright's sync API is bound to the thread that created it, so each
    worker builds its own from scratch.
    """
    from playwright.sync_api import sync_playwright

    conn = connect()
    with sync_playwright() as pw:
        browser = session.launch(pw, headless=True)
        contexts: dict[bool, object] = {}
        try:
            for job in jobs:
                needs_session = job.kind == "x_article"
                if needs_session not in contexts:
                    contexts[needs_session] = session.new_context(
                        browser, with_state=needs_session, bypass_csp=True
                    )
                page = contexts[needs_session].new_page()
                try:
                    if needs_session:
                        doc = extract_x_article(page, job.url, job.tweet_id)
                    else:
                        doc = extract_one(
                            page, job.url, kind=job.kind, tweet_id=job.tweet_id
                        )
                finally:
                    page.close()

                save(conn, doc)
                report(doc)
        finally:
            browser.close()
    conn.close()
