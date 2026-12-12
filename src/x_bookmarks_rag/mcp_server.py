"""MCP tools for searching and reading X bookmarks."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from . import chunk as chunk_mod
from . import db
from . import index as index_mod
from . import search as search_mod
from . import sync as sync_mod
from .extract import READABLE_SQL
from .parse import normalize_url

PAGE_CHARS = 12_000
PASSAGE_LIMIT = 5
LIST_TEXT_CHARS = 280

Source = Literal["post", "quote", "reply_to", "article", "link", "image", "video"]
SOURCES = (
    "post: the bookmarked post's own text. quote: the post it quotes. "
    "reply_to: the post a bookmarked reply answers (a long one cut to about 275 characters). "
    "article: an X Article (long-form post). link: a page the post links to, "
    "extracted in full. image: a photo's OCR text and description. "
    "video: a video's spoken words, with [m:ss] timestamps."
)
SearchLimit = Annotated[int, Field(ge=1, le=50, description="Maximum number of bookmarks to return.")]
SavedAfter = Annotated[
    date | None,
    Field(description="Bookmarks first seen by a sync on or after this date. Only as exact as the sync schedule."),
]
Offset = Annotated[int, Field(ge=0, description="Character offset for document paging.")]
MAX_BOOKMARKS = 50


class SearchHit(BaseModel):
    tweet_id: str
    url: str
    author: str
    created_at: str | None
    # The post itself, trimmed, so a hit says what the bookmark is.
    text: str
    # Title of the page, X Article, or video the snippet came from.
    title: str | None
    matched: str
    best_source: str
    snippet: str
    best_source_text: str | None
    best_ref: str | None
    best_position: int
    chunk_count: int
    word_count: int
    media: list[str]


class SearchResponse(BaseModel):
    query: str
    # When the owner last synced. Bookmarks saved after this are not searchable yet.
    last_sync: str | None
    hits: list[SearchHit]


class BookmarkSummary(BaseModel):
    tweet_id: str
    url: str
    author: str
    created_at: str | None
    # The sync that first saw it. Bookmarks from the first sync share its date.
    saved_by: str
    text: str
    chunk_count: int


class BookmarkList(BaseModel):
    bookmarks: list[BookmarkSummary]
    next_offset: int | None


class Post(BaseModel):
    tweet_id: str | None
    text: str


class Link(BaseModel):
    url: str
    title: str | None
    description: str | None


class Media(BaseModel):
    kind: str
    url: str
    alt_text: str | None
    duration_ms: int | None
    # OCR text and a description, for photos.
    caption: str | None


class DocumentInfo(BaseModel):
    url: str
    kind: str
    title: str | None
    word_count: int


class Bookmark(BaseModel):
    tweet_id: str
    url: str
    author: str
    author_name: str | None
    created_at: str | None
    text: str
    quoted_post: Post | None
    # The post this bookmark replies to, when it is a reply.
    reply_to: Post | None
    links: list[Link]
    media: list[Media]
    # What read_document can read for this bookmark.
    documents: list[DocumentInfo]


class Bookmarks(BaseModel):
    bookmarks: list[Bookmark]
    # Requested IDs that are not bookmarked.
    missing: list[str]


class DocumentPassage(BaseModel):
    source: str
    ref: str
    position: int
    matched: str | None = None
    text: str
    source_text: str | None = None


class DocumentRead(BaseModel):
    mode: Literal["page", "search", "around"]
    documents: list[DocumentInfo]
    query: str | None = None
    passages: list[DocumentPassage] = Field(default_factory=list)
    offset: int | None = None
    next_offset: int | None = None
    has_more: bool | None = None
    text: str | None = None


class SyncStatus(BaseModel):
    # running, ok, failed, interrupted (the process died mid-run), or never.
    state: Literal["running", "ok", "failed", "interrupted", "never"]
    stage: str | None
    started_at: str | None
    finished_at: str | None
    failed_stages: list[str]
    # When a capture last finished cleanly. Bookmarks saved later are not searchable yet.
    last_sync: str | None
    counts: dict[str, int]
    # "ready", or what is wrong and who can fix it.
    services: dict[str, str]
    # The end of the sync log, when the last run failed or was interrupted.
    log_tail: list[str] | None


class SyncStarted(BaseModel):
    started: bool
    message: str
    status: SyncStatus


server = MCPServer(
    "x-bookmarks",
    description=(
        "Search and read the owner's X bookmarks: posts, quoted posts, the posts replies answer, linked pages, "
        "X Articles, photo text, and video transcripts."
    ),
    instructions=(
        "The corpus is the owner's X bookmarks. Beyond post text it holds the post a saved "
        "reply answers, the full text of linked pages and X Articles, OCR text and descriptions of photos, and timestamped "
        "transcripts of videos. Foreign text is indexed in English; best_source_text and "
        "source_text hold the original.\n"
        "1. search_bookmarks finds bookmarks. It returns one snippet per bookmark, cut from "
        "the passage that matched best, and says whether it matched by keyword, meaning, or "
        "both. Filter by author, source, post date (after, before), or saved_after.\n"
        "2. list_bookmarks browses without a query, newest saved first, with the same filters.\n"
        "Each hit carries the post text (trimmed) and the title of the page, article, or video "
        "its snippet came from, which is often enough to know what the bookmark is.\n"
        "3. get_bookmark returns the full post, quoted post, the post it replies to, links, media with captions, and the "
        "documents read_document can read. Pass every ID you need in one call.\n"
        "4. read_document reads the page or transcript behind a bookmark. For a hit from an "
        "article, link, or video, pass best_ref and best_position to read that whole passage "
        "and its neighbours; for a post, quote, reply_to, or image hit, get_bookmark has the full text. "
        "A hit whose chunk_count is above 1 or whose word_count is large "
        "holds more: call it with a query to get the best passages inside, or page through "
        "with offset. Never page through a long document when a query would do.\n"
        "Search results carry last_sync. Bookmarks saved after it are not indexed yet; say so "
        "when it matters.\n"
        "5. sync_bookmarks fetches new bookmarks and indexes them in the background, which takes "
        "minutes. Call sync_status to follow it; a failed run says which stage broke and why. "
        "Some fixes need the owner, such as `xbm login` when the X session expires."
    ),
)


def _open_index():
    conn = index_mod.connect()
    if not conn.execute("SELECT COUNT(*) FROM chunk_vec").fetchone()[0]:
        conn.close()
        raise ValueError("The bookmark index is empty. Run `xbm index` first.")
    return conn


@server.tool()
def search_bookmarks(
    query: Annotated[str, Field(min_length=1, description="Natural-language search query.")],
    limit: SearchLimit = 10,
    author: Annotated[str | None, Field(description="X handle, with or without @.")] = None,
    source: Annotated[Source | None, Field(description=f"Search one content type. {SOURCES}")] = None,
    after: Annotated[date | None, Field(description="Posts made on or after this date.")] = None,
    before: Annotated[date | None, Field(description="Posts made before this date.")] = None,
    saved_after: SavedAfter = None,
) -> SearchResponse:
    """Search bookmarks in natural language. Hybrid: meaning and exact words.

    Returns one snippet per bookmark, from its best match, with chunk_count and
    word_count telling how much more the bookmark holds.
    """
    conn = _open_index()
    try:
        hits = search_mod.search(
            conn, query, limit=limit, author=author, source=source, after=after, before=before,
            saved_after=saved_after,
        )
        last_sync = db.get_state(conn, "last_sync_at")
    finally:
        conn.close()
    return SearchResponse(
        query=query,
        last_sync=last_sync,
        hits=[
            SearchHit(
                tweet_id=hit.tweet_id,
                url=hit.url,
                author=hit.author,
                created_at=hit.created_at,
                text=search_mod.snippet(hit.text or "", "", LIST_TEXT_CHARS),
                title=hit.title,
                matched=hit.matched,
                best_source=hit.best_source,
                snippet=search_mod.snippet(hit.best_chunk, query),
                best_source_text=(
                    search_mod.snippet(hit.best_source_text, query) if hit.best_source_text else None
                ),
                best_ref=hit.best_ref,
                best_position=hit.best_position,
                chunk_count=hit.chunk_count,
                word_count=hit.word_count,
                media=hit.media.split(",") if hit.media else [],
            )
            for hit in hits
        ],
    )


@server.tool()
def list_bookmarks(
    limit: Annotated[int, Field(ge=1, le=50, description="Maximum number of bookmarks to return.")] = 20,
    offset: Offset = 0,
    author: Annotated[str | None, Field(description="X handle, with or without @.")] = None,
    source: Annotated[Source | None, Field(description=f"Only bookmarks with this content. {SOURCES}")] = None,
    after: Annotated[date | None, Field(description="Posts made on or after this date.")] = None,
    before: Annotated[date | None, Field(description="Posts made before this date.")] = None,
    saved_after: SavedAfter = None,
) -> BookmarkList:
    """Browse bookmarks without a query, in the order they were saved, newest first."""
    conn = _open_index()
    try:
        rows = search_mod.browse(
            conn, limit=limit, offset=offset, author=author, source=source,
            after=after, before=before, saved_after=saved_after,
        )
    finally:
        conn.close()
    return BookmarkList(
        bookmarks=[
            BookmarkSummary(
                tweet_id=row["tweet_id"],
                url=row["url"],
                author=f"@{row['screen_name']}" if row["screen_name"] else "@unknown",
                created_at=row["created_at"],
                saved_by=row["captured_at"],
                text=search_mod.snippet(row["text"], "", LIST_TEXT_CHARS),
                chunk_count=row["chunk_count"],
            )
            for row in rows
        ],
        next_offset=offset + limit if len(rows) == limit else None,
    )


@server.tool()
def get_bookmark(
    tweet_ids: Annotated[
        list[str],
        Field(min_length=1, max_length=MAX_BOOKMARKS, description="Numeric X post IDs. Pass every ID you need in one call."),
    ],
) -> Bookmarks:
    """Get bookmarks in full: post, quoted post, author, links, media, and documents.

    Photos carry their caption (OCR text and description). Page and transcript
    bodies are left out; read them with read_document.
    """
    ids = list(dict.fromkeys(tweet_ids))
    placeholders = ",".join("?" * len(ids))
    conn = db.connect()
    try:
        rows = conn.execute(
            f"""
            SELECT b.tweet_id, b.url, b.text, b.created_at, b.quoted_tweet_id, b.quoted_text,
                   a.screen_name, a.name, r.parent_id, r.author AS reply_author, r.text AS reply_text
            FROM bookmarks b
            LEFT JOIN authors a USING(author_id)
            LEFT JOIN replies r ON r.tweet_id = b.tweet_id AND r.error IS NULL
            WHERE b.tweet_id IN ({placeholders}) AND b.removed_at IS NULL
            """,
            ids,
        ).fetchall()
        links = conn.execute(
            f"SELECT tweet_id, url, title, description FROM links WHERE tweet_id IN ({placeholders}) ORDER BY url",
            ids,
        ).fetchall()
        media = conn.execute(
            f"""
            SELECT m.tweet_id, m.kind, m.url, m.alt_text, m.duration_ms,
                   CASE WHEN c.error IS NULL THEN c.text END AS caption
              FROM media m
              LEFT JOIN captions c ON c.media_key = m.media_key
             WHERE m.tweet_id IN ({placeholders})
             ORDER BY m.position, m.media_key
            """,
            ids,
        ).fetchall()
        documents = conn.execute(
            f"""
            SELECT bd.tweet_id, d.url, d.kind, d.title, d.word_count
            FROM bookmark_documents bd JOIN documents d USING(url)
            WHERE bd.tweet_id IN ({placeholders}) AND {READABLE_SQL}
            ORDER BY d.kind = 'x_article' DESC, d.url
            """,
            ids,
        ).fetchall()
    finally:
        conn.close()

    def owned(items, tweet_id):
        return [{k: item[k] for k in item.keys() if k != "tweet_id"} for item in items if item["tweet_id"] == tweet_id]

    found = {row["tweet_id"]: row for row in rows}
    return Bookmarks(
        bookmarks=[
            Bookmark(
                tweet_id=row["tweet_id"],
                url=row["url"],
                author=f"@{row['screen_name']}" if row["screen_name"] else "@unknown",
                author_name=row["name"],
                created_at=row["created_at"],
                text=row["text"],
                quoted_post=(
                    Post(tweet_id=row["quoted_tweet_id"], text=row["quoted_text"])
                    if row["quoted_text"] else None
                ),
                reply_to=(
                    Post(tweet_id=row["parent_id"], text=f"@{row['reply_author'] or 'unknown'}: {row['reply_text']}")
                    if row["reply_text"] else None
                ),
                links=[Link(**item) for item in owned(links, row["tweet_id"])],
                media=[Media(**item) for item in owned(media, row["tweet_id"])],
                documents=[DocumentInfo(**item) for item in owned(documents, row["tweet_id"])],
            )
            for row in (found[t] for t in ids if t in found)
        ],
        missing=[t for t in ids if t not in found],
    )


def _find_documents(conn, target: str):
    if "://" in target:
        urls = {target, normalize_url(target)}
        placeholders = ",".join("?" for _ in urls)
        rows = conn.execute(
            f"""
            SELECT DISTINCT d.url, d.kind, d.title, d.body, d.word_count
            FROM documents d
            JOIN bookmark_documents bd USING(url)
            JOIN bookmarks b ON b.tweet_id = bd.tweet_id
            WHERE d.url IN ({placeholders}) AND b.removed_at IS NULL
                  AND {READABLE_SQL}
            ORDER BY d.url
            """,
            sorted(urls),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT d.url, d.kind, d.title, d.body, d.word_count
            FROM documents d
            JOIN bookmark_documents bd USING(url)
            JOIN bookmarks b ON b.tweet_id = bd.tweet_id
            WHERE bd.tweet_id = ? AND b.removed_at IS NULL
                  AND {READABLE_SQL}
            ORDER BY d.kind = 'x_article' DESC, d.url
            """,
            (target,),
        ).fetchall()
    if not rows:
        raise ValueError(f"No readable document was found for {target!r}.")
    return rows


def _document_info(rows) -> list[DocumentInfo]:
    return [
        DocumentInfo(
            url=row["url"],
            kind=row["kind"],
            title=row["title"],
            word_count=row["word_count"],
        )
        for row in rows
    ]


@server.tool()
def read_document(
    tweet_id_or_url: Annotated[
        str,
        Field(
            min_length=1,
            description="A bookmark's numeric post ID (reads all its pages and transcripts) or one page or video URL.",
        ),
    ],
    query: Annotated[
        str | None,
        Field(description="Return the five best passages inside these documents for this query."),
    ] = None,
    offset: Offset = 0,
    position: Annotated[
        int | None,
        Field(ge=0, description="A best_position or passage position. Returns that passage and the ones on each side. Needs a single page or video URL."),
    ] = None,
) -> DocumentRead:
    """Read the pages, X Articles, and video transcripts behind a bookmark.

    With query: the best passages inside them. With position: that passage and
    its neighbours. Otherwise: 12,000-character pages; pass next_offset back
    while has_more is true.
    """
    conn = index_mod.connect()
    try:
        rows = _find_documents(conn, tweet_id_or_url)
        documents = _document_info(rows)
        urls = {row["url"] for row in rows}

        if position is not None:
            if len(rows) > 1:
                raise ValueError("position needs one document. Pass its URL, such as best_ref.")
            # A shared page is chunked once per bookmark, so keep one copy of each.
            around = conn.execute(
                """
                SELECT source, ref, position, text, source_text FROM chunks
                WHERE id IN (
                    SELECT MIN(id) FROM chunks
                    WHERE ref = ? AND position BETWEEN ? AND ? GROUP BY position
                )
                ORDER BY position
                """,
                (rows[0]["url"], max(0, position - 1), position + 1),
            ).fetchall()
            if not any(row["position"] == position for row in around):
                raise ValueError(f"{rows[0]['url']} has no passage at position {position}.")
            return DocumentRead(
                mode="around",
                documents=documents,
                passages=[DocumentPassage(**dict(row)) for row in around],
            )

        if query and query.strip():
            if not conn.execute("SELECT COUNT(*) FROM chunk_vec").fetchone()[0]:
                raise ValueError("The bookmark index is empty. Run `xbm index` first.")
            placeholders = ",".join("?" for _ in urls)
            chunk_ids = {
                row["id"]
                for row in conn.execute(
                    f"""
                    SELECT MIN(id) AS id FROM chunks
                    WHERE ref IN ({placeholders}) AND source IN ('article', 'link', 'video')
                    GROUP BY ref, position
                    """,
                    sorted(urls),
                )
            }
            if not chunk_ids:
                raise ValueError("The selected document is not indexed. Run `xbm index`.")
            hits = search_mod.search_chunks(conn, query.strip(), chunk_ids, limit=PASSAGE_LIMIT)
            return DocumentRead(
                mode="search",
                documents=documents,
                query=query.strip(),
                passages=[
                    DocumentPassage(
                        source=hit.source,
                        ref=hit.ref or "",
                        position=hit.position,
                        matched=hit.matched,
                        text=hit.text,
                        source_text=hit.source_text,
                    )
                    for hit in hits
                ],
            )

        sections = []
        for row in rows:
            title = row["title"] or row["url"]
            sections.append(f"# {title}\n\nSource: {row['url']}\n\n{chunk_mod.to_text(row['body'])}")
        text = "\n\n".join(sections)
        page = text[offset : offset + PAGE_CHARS]
        next_offset = offset + len(page)
        has_more = next_offset < len(text)
        return DocumentRead(
            mode="page",
            documents=documents,
            offset=offset,
            next_offset=next_offset if has_more else None,
            has_more=has_more,
            text=page,
        )
    finally:
        conn.close()


def _sync_status() -> SyncStatus:
    conn = index_mod.connect()
    try:
        state = sync_mod.outcome(conn, sync_mod.running())
        failed = db.get_state(conn, "sync_failed")
        return SyncStatus(
            state=state,
            stage=db.get_state(conn, "sync_stage") or None,
            started_at=db.get_state(conn, "sync_started_at"),
            finished_at=db.get_state(conn, "sync_finished_at"),
            failed_stages=failed.split(",") if failed else [],
            last_sync=db.get_state(conn, "last_sync_at"),
            counts=sync_mod.coverage(conn),
            services=sync_mod.services(),
            log_tail=sync_mod.log_tail() if state in ("failed", "interrupted") else None,
        )
    finally:
        conn.close()


@server.tool()
def sync_status() -> SyncStatus:
    """Whether a sync is running, how the last one ended, and what is indexed.

    counts covers bookmarks, readable pages, captioned photos, transcribed
    videos, and embedded chunks. services says which outside services are
    ready; anything else names the fix.
    """
    return _sync_status()


@server.tool()
def sync_bookmarks() -> SyncStarted:
    """Fetch new bookmarks from X, enrich them, and index them.

    Starts the sync in the background and returns at once; it takes minutes.
    Follow it with sync_status. Only one sync runs at a time.
    """
    started = sync_mod.start()
    message = (
        "Sync started. Call sync_status to follow it."
        if started
        else "A sync is already running. Call sync_status to follow it."
    )
    return SyncStarted(started=started, message=message, status=_sync_status())


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
