"""Run one sync at a time, and report how the last one went.

`xbm sync` holds an exclusive lock for its whole run, so launchd, the CLI, and
the MCP server can never run two at once. The OS releases the lock when the
process exits, even on a crash, so it never goes stale.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import config, db

# A full walk is the only way to notice un-bookmarked posts.
FULL_EVERY = timedelta(days=7)
LOG_TAIL = 40


class AlreadyRunning(RuntimeError):
    pass


@contextmanager
def lock() -> Iterator[None]:
    config.SYNC_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(config.SYNC_LOCK, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AlreadyRunning("A sync is already running.") from None
        yield


def running() -> bool:
    try:
        with lock():
            return False
    except AlreadyRunning:
        return True


def start() -> bool:
    """Start `xbm sync` detached, so it outlives the caller. False if one is running."""
    if running():
        return False
    xbm = Path(sys.executable).with_name("xbm")
    with open(config.SYNC_LOG, "a") as log:
        subprocess.Popen(
            [str(xbm), "sync"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return True


def record(**state: str) -> None:
    conn = db.connect()
    for key, value in state.items():
        db.set_state(conn, key, value)
    conn.commit()
    conn.close()


def full_due(conn: sqlite3.Connection) -> bool:
    last = db.get_state(conn, "last_full_at")
    return not last or datetime.now(timezone.utc) - datetime.fromisoformat(last) >= FULL_EVERY


def outcome(conn: sqlite3.Connection, is_running: bool) -> str:
    """running, ok, failed, interrupted (killed mid-run), or never."""
    started = db.get_state(conn, "sync_started_at")
    finished = db.get_state(conn, "sync_finished_at")
    if is_running:
        return "running"
    if not started:
        return "never"
    if not finished or finished < started:
        return "interrupted"
    return "failed" if db.get_state(conn, "sync_failed") else "ok"


def log_tail(lines: int = LOG_TAIL) -> list[str]:
    if not config.SYNC_LOG.exists():
        return []
    return config.SYNC_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]


def services() -> dict[str, str]:
    """Each outside thing a stage needs: "ready", or what is wrong."""
    import httpx

    from . import caption, session

    out = {
        "x_session": "ready" if session.session_exists() else "missing: the owner must run `xbm login`",
    }
    try:
        tags = {m["name"] for m in httpx.get("http://127.0.0.1:11434/api/tags", timeout=2).json()["models"]}
        missing = [m for m in ("embeddinggemma:latest", caption.LOCAL_MODEL) if m not in tags]
        out["ollama"] = f"missing: `ollama pull {' '.join(missing)}`" if missing else "ready"
    except Exception:
        out["ollama"] = "not running (caption, translate, index, search)"
    out["browser"] = _browser()
    out["ffmpeg"] = "ready" if shutil.which("ffprobe") else "missing: `brew install ffmpeg` (transcribe)"
    modal = (Path.home() / ".modal.toml").exists() or bool(os.environ.get("MODAL_TOKEN_ID"))
    out["modal"] = "ready" if modal else "not set up: only `--modal` backfills need it (`modal setup`)"
    out["backup"] = _backup()
    return out


def _backup() -> str:
    """Whether the backup command can run, and whether its last run failed."""
    from . import backup

    try:
        problem = backup.check(config.settings().backup)
    except ValueError as exc:
        return str(exc)
    if problem != "ready":
        return problem
    conn = db.connect()
    error = db.get_state(conn, "backup_error")
    conn.close()
    return f"failed last time: {error}" if error else "ready"


def _browser() -> str:
    """Launch the headless browser extract uses. A Playwright upgrade (say, a
    `uv tool install --force`) wants a browser build that is not downloaded yet."""
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as pw:
            pw.chromium.launch(headless=True).close()
        return "ready"
    except Exception:
        fix = Path(sys.executable).with_name("playwright")
        return f"missing: run `{fix} install chromium` (capture, extract)"


def coverage(conn: sqlite3.Connection) -> dict[str, int]:
    """What is captured, enriched, and indexed. `conn` must be index.connect()."""
    def count(sql: str) -> int:
        return conn.execute(sql).fetchone()[0]

    from .extract import READABLE_SQL

    live = "JOIN bookmarks b USING(tweet_id) WHERE b.removed_at IS NULL"
    return {
        "bookmarks": count("SELECT COUNT(*) FROM bookmarks WHERE removed_at IS NULL"),
        "pages": count(f"SELECT COUNT(*) FROM documents d WHERE kind IN ('link', 'x_article') AND {READABLE_SQL}"),
        "failed_pages": count("SELECT COUNT(*) FROM documents WHERE kind IN ('link', 'x_article') AND error IS NOT NULL"),
        "threads": count("SELECT COUNT(*) FROM documents WHERE kind = 'thread' AND word_count > 0"),
        "threads_checked": count("SELECT COUNT(*) FROM documents WHERE kind = 'thread' AND error IS NULL"),
        "photos": count(f"SELECT COUNT(*) FROM media m {live} AND m.kind = 'photo'"),
        "captioned": count("SELECT COUNT(*) FROM captions WHERE error IS NULL AND text != ''"),
        "videos": count(f"SELECT COUNT(*) FROM media m {live} AND m.kind = 'video'"),
        "transcribed": count("SELECT COUNT(*) FROM documents WHERE kind = 'video' AND error IS NULL"),
        "with_speech": count("SELECT COUNT(*) FROM documents WHERE kind = 'video' AND word_count > 0"),
        "translated": count("SELECT COUNT(*) FROM translations WHERE text IS NOT NULL"),
        "chunks": count("SELECT COUNT(*) FROM chunks"),
        "embedded": count("SELECT COUNT(*) FROM chunk_vec"),
    }
