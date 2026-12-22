"""Command line entry point."""

from __future__ import annotations

import plistlib
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import typer
from playwright.sync_api import sync_playwright
from rich.console import Console
from rich.markup import escape

from . import capture as capture_mod
from . import evaluate as evaluate_mod
from . import extract as extract_mod
from . import config, db, inspect as inspect_mod, normalize as normalize_mod, session
from . import index as index_mod
from . import search as search_mod
from . import sync as sync_mod

app = typer.Typer(
    add_completion=False,
    help="Search your X bookmarks in natural language.",
    no_args_is_help=True,
)
console = Console(log_path=False)


@app.command(rich_help_panel="Setup")
def login() -> None:
    """Open a browser, sign in to X by hand, and save the session."""
    console.print("[cyan]Opening a browser. Sign in to X, then leave the window alone.[/cyan]")
    with sync_playwright() as pw:
        try:
            session.login(pw)
        except TimeoutError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1)
    console.print(f"[green]Session saved to {config.STATE_PATH} (mode 0600).[/green]")


# A full walk marks what it did not see as removed. Weekly walks removed 2 to 5;
# far more means the walk missed bookmarks, not that the owner dropped them.
MAX_REMOVALS = 25
MAX_REMOVED_SHARE = 0.05


def _capture(full: bool, max_pages: int, headed: bool, accept_removals: bool = False) -> bool:
    """Capture new bookmarks, then load them into the database. True if a full
    walk reached the end."""
    if not session.session_exists():
        console.print("[red]No saved session. Run `xbm login` first.[/red]")
        raise typer.Exit(1)

    conn = db.connect()
    watermark = db.get_watermark(conn)
    conn.close()

    mode = "full walk" if full else ("incremental" if watermark else "first run")
    console.print(f"[cyan]Capturing bookmarks ({mode}).[/cyan]")

    console.log("Loading the bookmarks timeline.")

    def on_page(page_no: int, new: int, total: int) -> None:
        console.log(f"Page {page_no}: +{new} posts, {total} captured")

    try:
        result = capture_mod.capture(
            full=full,
            max_pages=max_pages or None,
            headless=not headed,
            on_page=on_page,
        )
    except session.SessionExpired as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)

    console.print(
        f"[green]Captured {result.entries} posts across {result.pages} pages[/green] "
        f"[dim](stopped: {result.stop_reason})[/dim]"
    )

    if not result.pages:
        raise typer.Exit(1)

    loaded = normalize_mod.normalize(result.paths)
    console.print(
        f"[green]Stored {loaded.bookmarks} posts, {loaded.media} media items, "
        f"{loaded.links} links.[/green]"
    )

    conn = db.connect()
    # Only a walk that reached the end saw every bookmark. One cut short would
    # mark everything it never reached as removed.
    walked = full and result.stop_reason == "end_of_list"
    if walked:
        missing = db.missing_from(conn, loaded.seen_ids)
        live = db.live_count(conn)
        if len(missing) > max(MAX_REMOVALS, live * MAX_REMOVED_SHARE) and not accept_removals:
            conn.close()
            raise RuntimeError(
                f"The full walk saw {len(loaded.seen_ids):,} bookmarks and would mark {len(missing):,} "
                f"of {live:,} removed, more than any real week. Nothing was marked. If you did "
                "un-bookmark them, run `xbm capture --full --accept-removals`."
            )
        removed = db.mark_removed(conn, loaded.seen_ids)
        if removed:
            console.print(f"[yellow]Marked {removed} bookmarks as removed.[/yellow]")
        db.set_state(conn, "last_full_at", db.now_iso())
    elif full:
        console.print("[yellow]The full walk ended early, so no bookmarks were marked removed.[/yellow]")

    if result.clean and result.max_sort_index:
        db.set_watermark(conn, result.max_sort_index)
        db.set_state(conn, "last_sync_at", db.now_iso())
        console.print("[dim]Watermark advanced. The next sync fetches only new bookmarks.[/dim]")
    else:
        console.print(
            "[yellow]The run did not reach a clean end, so the watermark was not moved. "
            "Run sync again to continue.[/yellow]"
        )
    conn.close()
    return walked


# Each flag skips its stage and keeps that content out of the index, on top
# of what config.toml already excludes. A flag holds for one run.
NoArticles = typer.Option(False, "--no-articles", help="Leave out X Articles.")
NoLinks = typer.Option(False, "--no-links", help="Leave out linked pages and link cards.")
NoImages = typer.Option(False, "--no-images", help="Leave out photo captions and OCR.")
NoVideos = typer.Option(False, "--no-videos", help="Leave out video transcripts.")
NoQuotes = typer.Option(False, "--no-quotes", help="Leave out quoted posts.")
NoReplies = typer.Option(False, "--no-replies", help="Leave out the posts that bookmarked replies answer.")
NoTranslate = typer.Option(False, "--no-translate", help="Index foreign text untranslated.")


def _resolve(
    articles: bool, links: bool, images: bool, videos: bool, quotes: bool, replies: bool, no_translate: bool
) -> tuple[frozenset[str], bool]:
    """Merge config.toml with this run's flags into (exclude, translate)."""
    try:
        saved = config.settings()
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    flags = {
        "article": articles, "link": links, "image": images, "video": videos, "quote": quotes, "reply_to": replies,
    }
    exclude = saved.exclude | {source for source, skip in flags.items() if skip}
    translate = saved.translate and not no_translate
    if exclude or not translate:
        left_out = sorted(exclude) + ([] if translate else ["translation"])
        console.print(f"[dim]Leaving out: {', '.join(left_out)}[/dim]")
    return frozenset(exclude), translate


@app.command(rich_help_panel="Daily")
def sync(
    full: bool = typer.Option(False, "--full", help="Walk every bookmark and detect removals."),
    max_pages: int = typer.Option(0, "--max-pages", help="Stop after N pages. 0 means no limit."),
    headed: bool = typer.Option(False, "--headed", help="Show the browser window."),
    no_articles: bool = NoArticles,
    no_links: bool = NoLinks,
    no_images: bool = NoImages,
    no_videos: bool = NoVideos,
    no_quotes: bool = NoQuotes,
    no_replies: bool = NoReplies,
    no_translate: bool = NoTranslate,
) -> None:
    """Capture new bookmarks, enrich them, and update the index.

    Runs capture, replies, extract, caption, transcribe, translate, and index. Every
    stage handles only what is new. A failed stage does not stop the rest, so
    new posts still reach the index; the run exits non-zero at the end. A
    week after the last full walk, the run walks every bookmark on its own.
    """
    try:
        with sync_mod.lock():
            console.rule(f"[bold]xbm sync {db.now_iso()}")
            exclude, translate = _resolve(
                no_articles, no_links, no_images, no_videos, no_quotes, no_replies, no_translate
            )
            _sync(full, max_pages, headed, exclude, translate)
    except sync_mod.AlreadyRunning as exc:
        console.print(f"[yellow]{exc} `xbm status` shows its progress.[/yellow]")
        raise typer.Exit(1)


def _sync(
    full: bool, max_pages: int, headed: bool, exclude: frozenset[str], translate: bool,
    index_early: bool = False,
) -> None:
    """Run every stage. `index_early` also indexes right after capture, so a
    first sync is searchable long before captions and transcripts finish."""
    sync_mod.record(sync_started_at=db.now_iso(), sync_stage="starting")
    conn = db.connect()
    if not full and not max_pages and sync_mod.full_due(conn):
        full = True
        console.print(
            "[dim]The last full walk was over a week ago, so this one walks every bookmark. "
            "If it reaches the end, every failed item is tried again.[/dim]"
        )
    conn.close()
    # A failure is often ours (a site that blocked the browser, a service X
    # closed) and fixed in the code later, so the weekly walk retries them all.
    # It costs a few minutes: on 2026-12-21, 106 pages and 1 photo. Only a walk
    # that finished counts: an unfinished one is due again on the next sync, so
    # an expired login would otherwise retry everything daily.
    retry = False

    def capture_stage() -> None:
        nonlocal retry
        retry = _capture(full, max_pages, headed)

    kinds = {k for k, source in (("x_article", "article"), ("link", "link")) if source not in exclude}
    stages = [
        ("capture", capture_stage),
        ("index", lambda: _index(exclude=exclude, translated=translate), index_early),
        ("replies", lambda: _replies(retry=retry), "reply_to" not in exclude),
        ("extract", lambda: _extract(kinds, retry=retry), bool(kinds)),
        ("caption", lambda: _caption(retry=retry), "image" not in exclude),
        ("transcribe", lambda: _transcribe(retry=retry), "video" not in exclude),
        ("translate", lambda: _translate(exclude), translate),
        ("index", lambda: _index(exclude=exclude, translated=translate)),
    ]
    failed = []
    for name, run, *enabled in stages:
        if enabled and not enabled[0]:
            continue
        console.rule(f"[bold]{name}", align="left")
        sync_mod.record(sync_stage=name)
        started = time.monotonic()
        try:
            run()
            console.log(f"[dim]{name} finished in {time.monotonic() - started:.0f}s[/dim]")
        except Exception as exc:  # typer.Exit included: one stage must not sink the rest
            if not isinstance(exc, typer.Exit):
                console.print(f"[red]{name} failed: {type(exc).__name__}: {exc}[/red]")
            failed.append(name)
    sync_mod.record(sync_finished_at=db.now_iso(), sync_stage="", sync_failed=",".join(failed))
    # Back up even when a stage failed: what the other stages stored is worth
    # keeping, and the backup keeps earlier snapshots. A backup problem must
    # never fail an otherwise good sync.
    try:
        _backup()
    except Exception as exc:
        console.log(f"[red]backup failed: {type(exc).__name__}: {exc}[/red]")
    if failed:
        console.print(f"[red]Failed stages: {', '.join(failed)}[/red]")
        raise typer.Exit(1)


def _backup() -> None:
    """Run the backup command from config.toml, if there is one, and record how it went."""
    from . import backup as backup_mod

    command = config.settings().backup
    if not command:
        return
    try:
        summary = backup_mod.run(command)
    except Exception as exc:
        sync_mod.record(backup_error=f"{type(exc).__name__}: {exc}"[:300])
        raise
    sync_mod.record(backup_at=db.now_iso(), backup_error="")
    console.log(f"[dim]backup: {summary}[/dim]")


@app.command(rich_help_panel="Maintenance")
def backup() -> None:
    """Back up the database, raw pages, and eval set now, with the `backup` command in config.toml."""
    if not config.settings().backup:
        console.print(
            f"[yellow]No backup command is set. Add one to {config.SETTINGS_PATH}, such as\n"
            'backup = ["restic", "-r", "/path/to/repo", "backup"][/yellow]'
        )
        raise typer.Exit(1)
    try:
        with sync_mod.lock():
            _backup()
    except sync_mod.AlreadyRunning as exc:
        console.print(f"[yellow]{exc} It backs up when it finishes.[/yellow]")
        raise typer.Exit(1)
    except Exception as exc:
        console.print(f"[red]backup failed: {type(exc).__name__}: {exc}[/red]")
        raise typer.Exit(1)


@app.command(rich_help_panel="Maintenance")
def restore(
    source: Path = typer.Argument(..., exists=True, file_okay=False, help="A folder a backup was restored into."),
    replace: bool = typer.Option(False, "--replace", help="Move today's data aside to data/replaced-<time>/ first."),
) -> None:
    """Install a restored backup as data/. Restore it with your backup tool first."""
    from . import backup as backup_mod

    try:
        with sync_mod.lock():
            aside = backup_mod.restore(source, replace=replace)
    except (sync_mod.AlreadyRunning, RuntimeError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    if aside:
        console.print(f"[dim]Today's data moved to {aside}[/dim]")
    console.print(f"[green]Restored into {config.DATA_DIR}.[/green] `xbm status` shows what it holds.")


@app.command(rich_help_panel="Pipeline stages")
def capture(
    full: bool = typer.Option(False, "--full", help="Walk every bookmark and detect removals."),
    max_pages: int = typer.Option(0, "--max-pages", help="Stop after N pages. 0 means no limit."),
    headed: bool = typer.Option(False, "--headed", help="Show the browser window."),
    accept_removals: bool = typer.Option(
        False, "--accept-removals", help="Mark removed however many bookmarks a full walk did not see."
    ),
) -> None:
    """Capture new bookmarks only. No enrichment, no index."""
    _capture(full, max_pages, headed, accept_removals)


@app.command(rich_help_panel="Maintenance")
def normalize() -> None:
    """Rebuild the database from every raw page already on disk."""
    result = normalize_mod.normalize()
    console.print(
        f"[green]Read {result.pages} pages: {result.bookmarks} posts, "
        f"{result.media} media items, {result.links} links.[/green]"
    )
    for path in result.failed_pages:
        console.print(f"[red]Unreadable: {path}[/red]")


@app.command(rich_help_panel="Maintenance")
def inspect() -> None:
    """Report what the captured data actually contains."""
    conn = db.connect()
    stats = inspect_mod.gather(conn)
    conn.close()
    if not stats["total"]:
        console.print("[yellow]No bookmarks stored yet. Run `xbm sync` first.[/yellow]")
        raise typer.Exit(1)
    inspect_mod.render(stats, console)


@app.command(rich_help_panel="Daily")
def status() -> None:
    """Show the last sync, what is captured, enriched, and indexed, and what each stage needs."""
    conn = index_mod.connect()
    c = sync_mod.coverage(conn)
    state = sync_mod.outcome(conn, sync_mod.running())
    stage = db.get_state(conn, "sync_stage")
    started = db.get_state(conn, "sync_started_at")
    finished = db.get_state(conn, "sync_finished_at")
    failed = db.get_state(conn, "sync_failed")
    last_sync = db.get_state(conn, "last_sync_at")
    conn.close()

    run = {
        "running": f"[cyan]running[/cyan]  [dim]{stage} stage, started {started}[/dim]",
        "ok": f"[green]ok[/green]  [dim]finished {finished}[/dim]",
        "failed": f"[red]failed: {failed}[/red]  [dim]finished {finished}, log {config.SYNC_LOG}[/dim]",
        "interrupted": f"[yellow]interrupted in {stage or 'an unknown'} stage[/yellow]  [dim]started {started}[/dim]",
        "never": "[dim]never run[/dim]",
    }[state]
    try:
        saved = config.settings()
        excluded = ", ".join(sorted(saved.exclude)) or "nothing"
        if not saved.translate:
            excluded += " (translation off)"
    except ValueError as exc:
        excluded = f"[red]{exc}[/red]"

    rows = [
        ("Sync", run),
        ("Bookmarks", f"{c['bookmarks']:,}  [dim]last capture {last_sync or 'never'}[/dim]"),
        ("Pages", f"{c['pages']:,} readable  [dim]{c['failed_pages']:,} failed[/dim]"),
        ("Captions", f"{c['captioned']:,} / {c['photos']:,} photos"),
        ("Transcripts", f"{c['transcribed']:,} / {c['videos']:,} videos  [dim]{c['with_speech']:,} with speech[/dim]"),
        ("Replies", f"{c['replied_to']:,} / {c['replies']:,} with the post they answer"),
        ("Translations", f"{c['translated']:,} chunks"),
        ("Index", f"{c['embedded']:,} / {c['chunks']:,} chunks embedded"),
        ("Excluded", f"{excluded}  [dim]{config.SETTINGS_PATH}[/dim]"),
        ("", ""),
    ]
    for name, value in sync_mod.services().items():
        rows.append((name.replace("_", " ").capitalize(), "[green]ready[/green]" if value == "ready" else f"[red]{escape(value)}[/red]"))
    for label, value in rows:
        console.print(f"{label:<13}{value}" if label else "")


def _extract(kinds: set[str], limit: int | None = None, retry: bool = False) -> None:
    conn = extract_mod.connect()
    jobs = [j for j in extract_mod.pending(conn, retry_failed=retry) if j.kind in kinds]
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        console.print("[green]Everything is extracted.[/green]")
        return

    articles = sum(1 for j in jobs if j.kind == "x_article")
    console.print(f"[dim]{articles} articles, {len(jobs) - articles} links[/dim]")

    def on_progress(done: int, total: int, doc) -> None:
        mark = f"[red]x {escape(doc.error)}[/red]" if doc.failed else f"[green]ok[/green] {doc.word_count:,} words"
        console.log(f"{done}/{total} {escape(doc.url)} {mark}")

    tally = extract_mod.run(conn, jobs, on_progress=on_progress)
    conn.close()
    console.print(f"[green]{tally['ok']:,} extracted[/green] [dim]{tally['failed']:,} failed[/dim]")


def _replies(limit: int | None = None, retry: bool = False) -> None:
    from . import replies as replies_mod

    conn = db.connect()
    changed = replies_mod.load(conn)
    if changed:
        console.print(f"[dim]{changed} replies derived again from their saved answers[/dim]")
    jobs = replies_mod.pending(conn, retry_failed=retry)
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        console.print("[green]Every reply has the post it answers.[/green]")
        conn.close()
        return
    console.print(f"[dim]{len(jobs)} replies to fetch the post above from FxTwitter, without the login[/dim]")

    def on_progress(done: int, total: int, job, error: str | None) -> None:
        mark = f"[red]x {escape(error)}[/red]" if error else "[green]ok[/green]"
        console.log(f"{done}/{total} {job.tweet_id} replies to {job.parent_id} {mark}")

    try:
        tally = replies_mod.run(conn, jobs, on_progress=on_progress)
    finally:
        conn.close()
    console.print(f"[green]{tally['ok']:,} fetched[/green] [dim]{tally['failed']:,} failed[/dim]")


def _caption(limit: int | None = None, retry: bool = False, use_modal: bool = False) -> None:
    from . import caption as caption_mod

    conn = db.connect()
    jobs = caption_mod.pending(conn, retry_failed=retry)
    if limit:
        jobs = jobs[:limit]
    if not jobs:
        console.print("[green]Every photo is captioned.[/green]")
        return

    if use_modal:
        console.log(f"{len(jobs)} photos. Starting an H100; vLLM takes 5 to 8 minutes to load.")
    else:
        console.log(f"{len(jobs)} photos with {caption_mod.LOCAL_MODEL} in Ollama.")

    # Plain lines, not a status spinner: Modal draws its own live output.
    def on_progress(done: int, total: int, cap) -> None:
        if cap.error:
            console.log(f"[red]x[/red] {cap.media_key}: {escape(cap.error)}")
        elif not use_modal or done % caption_mod.MODAL_BATCH == 0 or done == total:
            console.log(f"{done}/{total} photos")

    tally = caption_mod.run(conn, jobs, use_modal=use_modal, on_progress=on_progress)
    conn.close()
    console.print(f"[green]{tally['ok']:,} captioned[/green] [dim]{tally['failed']:,} failed[/dim]")


def _transcribe(limit: int | None = None, retry: bool = False, use_modal: bool = False) -> None:
    from . import transcribe as transcribe_mod

    conn = db.connect()
    jobs = transcribe_mod.pending(conn, retry_failed=retry)
    if limit:
        jobs = jobs[-limit:]  # the shortest, so a trial run is cheap
    if not jobs:
        console.print("[green]Every video is transcribed.[/green]")
        return

    hours = sum(j.duration_ms for j in jobs) / 3_600_000
    where = "Starting L4 GPUs; about a minute to load." if use_modal else "Whisper runs on this Mac."
    console.log(f"{len(jobs)} videos, {hours:.1f} hours. {where}")

    # Plain lines, not a status spinner: Modal draws its own live output.
    def on_progress(done: int, total: int, doc) -> None:
        mark = "[red]x[/red]" if doc.error else "ok" if doc.word_count else "silent"
        detail = escape(doc.error or f"{doc.word_count:,} words")
        console.log(f"{done}/{total} {mark} {escape(doc.url)} {detail}")

    tally = transcribe_mod.run(conn, jobs, use_modal=use_modal, on_progress=on_progress)
    conn.close()
    console.print(
        f"[green]{tally['ok']:,} transcribed[/green] [dim]{tally['silent']:,} silent, "
        f"{tally['failed']:,} failed[/dim]"
    )


def _translate(exclude: frozenset[str] = frozenset()) -> None:
    from . import translate as translate_mod

    conn = db.connect()
    jobs = translate_mod.pending(conn, exclude=exclude)
    if not jobs:
        console.print("[green]Nothing new to translate.[/green]")
        return

    console.log(f"{len(jobs)} candidate chunks")

    def on_progress(done: int, total: int, piece, error) -> None:
        mark = f"[red]x {escape(error)}[/red]" if error else "ok"
        console.log(f"{done}/{total} {mark} {piece.source} {piece.tweet_id} {piece.lang}")

    tally = translate_mod.run(conn, jobs, on_progress=on_progress)
    conn.close()
    console.print(
        f"[green]{tally['translated']:,} translated[/green] [dim]{tally['english']:,} already "
        f"English, {tally['failed']:,} failed[/dim]"
    )


def _index(rebuild: bool = False, exclude: frozenset[str] = frozenset(), translated: bool = True) -> None:
    conn = index_mod.connect()
    console.log("Comparing chunks with the index.")

    def on_progress(stage: str, done: int, total: int) -> None:
        console.log(f"{stage}: {done}/{total}")

    stats = index_mod.build(
        conn, rebuild=rebuild, exclude=exclude, translated=translated, on_progress=on_progress
    )
    conn.close()
    console.print(
        f"[green]{stats['chunks']:,} chunks, {stats['embedded']:,} embedded[/green] "
        f"[dim](+{stats['added']} new, -{stats['removed']} stale)[/dim]"
    )


Limit = typer.Option(None, "--limit", "-n", help="Stop after this many items.")
Retry = typer.Option(False, "--retry", help="Try the failed items again.")
UseModal = typer.Option(False, "--modal", help="Run on Modal GPUs instead of this Mac. Pays off only for a big backfill.")


@app.command(rich_help_panel="Pipeline stages")
def extract(limit: int = Limit, retry: bool = Retry) -> None:
    """Fetch the full text behind articles and links."""
    _extract({"x_article", "link"}, limit, retry)


@app.command(rich_help_panel="Pipeline stages")
def replies(limit: int = Limit, retry: bool = Retry) -> None:
    """Fetch the post each bookmarked reply answers, from FxTwitter (no login)."""
    _replies(limit, retry)


@app.command(rich_help_panel="Pipeline stages")
def caption(limit: int = Limit, retry: bool = Retry, use_modal: bool = UseModal) -> None:
    """Caption bookmark photos with a local vision model, or on Modal."""
    _caption(limit, retry, use_modal)


@app.command(rich_help_panel="Pipeline stages")
def transcribe(limit: int = Limit, retry: bool = Retry, use_modal: bool = UseModal) -> None:
    """Transcribe bookmark videos with Whisper on this Mac, or on Modal."""
    _transcribe(limit, retry, use_modal)


@app.command(rich_help_panel="Pipeline stages")
def translate() -> None:
    """Translate foreign chunks into English with gemma4 in Ollama. Run `xbm index` after."""
    _translate(_resolve(False, False, False, False, False, False, False)[0])


@app.command(rich_help_panel="Pipeline stages")
def index(
    rebuild: bool = typer.Option(False, "--rebuild", help="Discard chunks and embed everything again."),
    no_articles: bool = NoArticles,
    no_links: bool = NoLinks,
    no_images: bool = NoImages,
    no_videos: bool = NoVideos,
    no_quotes: bool = NoQuotes,
    no_replies: bool = NoReplies,
    no_translate: bool = NoTranslate,
) -> None:
    """Chunk and embed the captured bookmarks."""
    exclude, translate = _resolve(
        no_articles, no_links, no_images, no_videos, no_quotes, no_replies, no_translate
    )
    _index(rebuild, exclude, translated=translate)


@app.command(rich_help_panel="Daily")
def search(
    query: list[str] = typer.Argument(..., help="What you are looking for."),
    limit: int = typer.Option(10, "--limit", "-n"),
    author: str = typer.Option(None, "--author", "-a", help="Restrict to one handle."),
    source: str = typer.Option(None, "--source", help="post, quote, reply_to, article, link, image, or video."),
    after: datetime = typer.Option(None, "--after", formats=["%Y-%m-%d"], help="Posts on or after this date."),
    before: datetime = typer.Option(None, "--before", formats=["%Y-%m-%d"], help="Posts before this date."),
) -> None:
    """Search your bookmarks in natural language."""
    text = " ".join(query)
    conn = index_mod.connect()
    if not conn.execute("SELECT COUNT(*) FROM chunk_vec").fetchone()[0]:
        console.print("[yellow]Nothing indexed yet. Run `xbm index` first.[/yellow]")
        raise typer.Exit(1)
    hits = search_mod.search(
        conn, text, limit=limit, author=author, source=source,
        after=after.date() if after else None, before=before.date() if before else None,
    )
    conn.close()

    if not hits:
        console.print("[yellow]No matches.[/yellow]")
        raise typer.Exit(1)

    for rank, hit in enumerate(hits, 1):
        when = (hit.created_at or "")[:10]
        tags = [hit.best_source]
        if hit.media:
            tags.append(hit.media)
        if hit.lang and hit.lang != "en":
            tags.append(hit.lang)
        console.print(
            f"[bold cyan]{rank:2}.[/bold cyan] [bold]{hit.author}[/bold] "
            f"[dim]{when} · {' · '.join(tags)} · {hit.matched}[/dim]"
        )
        # Show the passage that actually matched. Printing the post instead
        # hides why a hit ranked, which is the whole question being asked.
        passage = " ".join(search_mod.snippet(hit.best_chunk, text, 280).split())
        console.print(f"    {escape(passage)}")
        if hit.best_ref:
            console.print(f"    [dim]from {hit.best_ref}[/dim]")
        console.print(f"    [blue]{hit.url}[/blue]\n")


def launchd_plist(xbm: str, log: Path, hour: int, path: str) -> bytes:
    """A launchd job that syncs daily and raises a notification when sync fails.

    launchd starts jobs with a bare PATH, so `path` must reach ffprobe and
    ffmpeg, which transcription runs.
    """
    alert = 'display notification "Check the log. Run xbm login if the session expired." with title "xbm sync failed"'
    command = f"{shlex.quote(xbm)} sync >> {shlex.quote(str(log))} 2>&1 || osascript -e {shlex.quote(alert)}"
    return plistlib.dumps(
        {
            "Label": "com.x-bookmarks.sync",
            "ProgramArguments": ["/bin/sh", "-c", command],
            "StartCalendarInterval": {"Hour": hour, "Minute": 0},
            "EnvironmentVariables": {"PATH": path},
        }
    )


def _daily_job(hour: int) -> bytes:
    xbm = Path(sys.executable).with_name("xbm")
    ffprobe = shutil.which("ffprobe")
    brew_bin = Path(ffprobe).parent if ffprobe else Path("/opt/homebrew/bin")
    return launchd_plist(str(xbm), config.SYNC_LOG, hour, f"{brew_bin}:/usr/bin:/bin:/usr/sbin:/sbin")


@app.command(rich_help_panel="Setup")
def schedule(hour: int = typer.Option(3, "--hour", min=0, max=23, help="Hour of the day to sync.")) -> None:
    """Sync every day at this hour, with a launchd job. Replaces an earlier one."""
    from . import wizard

    wizard.install_schedule(_daily_job(hour))
    console.print(f"[green]xbm sync runs every day at {hour}:00.[/green] [dim]{wizard.PLIST}, log {config.SYNC_LOG}[/dim]")


@app.command(rich_help_panel="Setup")
def setup(
    yes: bool = typer.Option(False, "--yes", "-y", help="Take every default instead of asking."),
) -> None:
    """Set everything up: what to index, models, X login, agents, a daily sync, and the first index.

    Run it again any time to change an answer; finished steps are skipped.
    """
    from . import wizard

    steps = iter(["What to index", "Models and tools", "X login", "Agents", "Daily sync", "First sync"])

    def step() -> None:
        console.rule(f"[bold]{next(steps)}", align="left")

    try:
        wizard.check_platform()
        step()
        answers = wizard.ask(console, assume_yes=yes or not sys.stdin.isatty())
        wizard.save_settings(answers)
        console.print(f"[dim]Saved to {config.SETTINGS_PATH}. Change it with `xbm setup` again.[/dim]")

        step()
        wizard.start_ollama(console)
        missing = wizard.missing_models(wizard.models_needed(answers))
        wizard.check_disk(missing)
        for model in missing:
            wizard.pull(console, model)
        if "video" not in answers.exclude and not shutil.which("ffprobe"):
            wizard.brew(console, "ffmpeg")
        wizard.install_browser(console)
        console.print("[green]Models and tools are ready.[/green]")

        step()
        if session.session_exists():
            console.print("[green]Already signed in.[/green] [dim]`xbm login` signs in again.[/dim]")
        else:
            login()

        step()
        for agent in answers.agents:
            problem = wizard.connect_agent(agent)
            if problem:
                console.print(f"[red]{agent.title}: {escape(problem)}[/red]")
            else:
                console.print(f"[green]{agent.title}[/green] [dim]has the x-bookmarks tools in new sessions.[/dim]")
        if not answers.agents:
            console.print("[dim]No agents chosen. `xbm-mcp` is the stdio server to add to any agent.[/dim]")

        step()
        if answers.schedule:
            schedule(hour=3)
        else:
            console.print("[dim]No daily sync. `xbm schedule` adds one, `xbm sync` runs one now.[/dim]")

        step()
        console.print(
            "[dim]The first sync captures every bookmark, indexes the posts, then reads pages, photos, "
            "and videos. Search works once the first index finishes; Ctrl-C after that is safe, "
            "and the next `xbm sync` carries on.[/dim]"
        )
        with sync_mod.lock():
            exclude, translate = _resolve(False, False, False, False, False, False, False)
            _sync(False, 0, False, exclude, translate, index_early=True)
    except wizard.SetupFailed as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1)
    except subprocess.CalledProcessError as exc:
        console.print(f"[red]`{shlex.join(map(str, exc.cmd))}` failed with exit {exc.returncode}.[/red]")
        raise typer.Exit(1)
    except sync_mod.AlreadyRunning:
        console.print("[yellow]A sync is already running, so setup stops here. `xbm status` shows its progress.[/yellow]")
        raise typer.Exit(1)
    console.print('\n[bold green]Done.[/bold green] Try [bold]xbm search "the article about kv caching"[/bold], or ask an agent about your bookmarks.')


@app.command(name="eval", rich_help_panel="Pipeline stages")
def eval_(
    grade: bool = typer.Option(False, "--grade", help="Grade the top-10 results no one has judged yet."),
    pool: bool = typer.Option(False, "--pool", help="Grade every unjudged bookmark in each query's pool."),
) -> None:
    """Score search: known-item queries (eval.tsv) and graded real queries (eval_queries.jsonl).

    Grading runs headless `claude -p` on the owner's subscription and caches
    every grade in data/judgments.jsonl.
    """
    known = config.DATA_DIR / "eval.tsv"
    queries_path = config.DATA_DIR / "eval_queries.jsonl"
    judgments_path = config.DATA_DIR / "judgments.jsonl"
    if not known.exists() and not queries_path.exists():
        console.print(f"[red]No test set at {known} or {queries_path}.[/red]")
        raise typer.Exit(1)
    conn = index_mod.connect()
    if known.exists():
        for label, row in evaluate_mod.run(conn, evaluate_mod.load(known)).items():
            console.print(
                f"{label:8} n={row['n']:3}  R@1 {row['r@1']:.3f}  R@5 {row['r@5']:.3f}  MRR {row['mrr']:.3f}",
                markup=False,
            )
    if queries_path.exists():
        queries = evaluate_mod.load_queries(queries_path)
        judgments = evaluate_mod.load_judgments(judgments_path)
        if grade or pool:
            if pool:
                candidates = {q.query: evaluate_mod.pool(conn, q) for q in queries}
            else:
                scored = evaluate_mod.run_graded(conn, queries, judgments)
                candidates = {row["query"]: row["unjudged"] for row in scored.per_query}
            pairs = {
                query: [t for t in ids if (query, t) not in judgments]
                for query, ids in candidates.items()
            }
            pairs = {query: ids for query, ids in pairs.items() if ids}
            evaluate_mod.grade_pairs(conn, pairs, judgments_path, log=console.log)
            judgments = evaluate_mod.load_judgments(judgments_path)
        result = evaluate_mod.run_graded(conn, queries, judgments)
        console.print(
            f"graded   n={result.n:3}  nDCG@10 {result.ndcg:.3f}  R@25 {result.recall:.3f}  "
            f"unjudged in top 10: {result.unjudged}"
            + ("  (run xbm eval --grade)" if result.unjudged else ""),
            markup=False,
        )
    conn.close()


@app.command(name="agent-eval", rich_help_panel="Pipeline stages")
def agent_eval(
    runs: int = typer.Option(1, "--runs", min=1, help="Runs per task. Agents vary, so 2 or more shows the spread."),
    task: list[str] = typer.Option(None, "--task", help="Only these task ids."),
    server_src: Path = typer.Option(None, "--server-src", help="Run the MCP server from this source tree, e.g. a checkout of an older commit."),
    label: str = typer.Option("run", "--label", help="Name for the saved results."),
    show_history: bool = typer.Option(False, "--history", help="Print the summary of every saved run and exit."),
) -> None:
    """Run real tasks through headless Claude Code with only the bookmark tools, and score the answers.

    Tasks are in data/agent_tasks.jsonl. Results go to data/agent_eval/. It
    runs on the owner's Claude subscription and takes several minutes.
    """
    from . import agent_eval as agent_mod

    if show_history:
        for row in agent_mod.history():
            console.print(
                f"{row['file']:34} calls {row['tool_calls']:5.1f}  get_bookmark {row['get_bookmark']:4.1f}  "
                f"tokens {row['tokens']:9,.0f}  result chars {row['result_chars']:8,.0f}  "
                f"cited {row['cited']:4.1f}  precision {row['precision']:.2f}  grade-2 {row['highly_relevant']:4.1f}  "
                f"failed {row['failed']}",
                markup=False,
            )
        return
    tasks = agent_mod.load_tasks(config.DATA_DIR / "agent_tasks.jsonl")
    if task:
        tasks = [t for t in tasks if t.id in task]
    queries = {q.query: q for q in evaluate_mod.load_queries(config.DATA_DIR / "eval_queries.jsonl")}
    conn = index_mod.connect()
    outcomes = agent_mod.run(conn, tasks, queries, runs=runs, server_src=server_src, log=console.log)
    conn.close()
    path = agent_mod.save(outcomes, label)
    summary = agent_mod.summarize(outcomes)
    console.print(" ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items()), markup=False)
    console.print(f"Saved {path}")


if __name__ == "__main__":
    app()
