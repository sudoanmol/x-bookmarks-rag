"""MCP tool behavior with a synthetic offline index."""

from __future__ import annotations

import hashlib
import json
from datetime import date

import anyio
import pytest

from x_bookmarks_rag import config, embed
from x_bookmarks_rag import index as index_mod
from x_bookmarks_rag import mcp_server
from x_bookmarks_rag import normalize as normalize_mod
from x_bookmarks_rag import search as search_mod

from . import fixtures


def fake_vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    return [((digest[i % len(digest)] + i) % 255) / 255.0 for i in range(embed.DIMENSIONS)]


def _sort_index(tweet_id: str) -> str:
    from x_bookmarks_rag import db

    conn = db.connect()
    try:
        return conn.execute(
            "SELECT sort_index FROM bookmarks WHERE tweet_id = ?", (tweet_id,)
        ).fetchone()[0]
    finally:
        conn.close()


@pytest.fixture
def mcp_index(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "data" / "raw")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "bookmarks.db")
    monkeypatch.setattr(config, "SYNC_LOG", tmp_path / "data" / "sync.log")
    monkeypatch.setattr(config, "SYNC_LOCK", tmp_path / "data" / "sync.lock")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(config, "STATE_PATH", tmp_path / "cfg" / "state.json")
    monkeypatch.setattr(
        index_mod.embed,
        "embed_documents",
        lambda texts, batch=32: [fake_vector(text) for text in texts],
    )
    monkeypatch.setattr(search_mod.embed, "embed_query", fake_vector)
    config.ensure_dirs()

    run = config.RAW_DIR / "run1"
    run.mkdir(parents=True)
    (run / "page-0001.json").write_text(json.dumps(fixtures.page()))
    normalize_mod.normalize()

    conn = index_mod.connect()
    long_body = "<p>Needle cache method. " + "filler " * 2_500 + "</p>"
    conn.execute(
        """
        INSERT INTO documents(
            url, kind, tweet_id, title, site, body, word_count, attempts
        ) VALUES(?, 'link', '1001', 'Cache Notes', 'Example', ?, 2503, 1)
        """,
        ("https://example.com/post", long_body),
    )
    conn.commit()
    index_mod.build(conn)
    conn.close()
    return config.DB_PATH


def test_server_lists_the_tools():
    async def list_names():
        return {tool.name for tool in await mcp_server.server.list_tools()}

    assert anyio.run(list_names) == {
        "search_bookmarks",
        "list_bookmarks",
        "get_bookmark",
        "read_document",
        "sync_bookmarks",
        "sync_status",
    }


def test_search_returns_the_passage_and_size(mcp_index):
    result = mcp_server.search_bookmarks("needle cache", limit=4)
    hit = next(hit for hit in result.hits if hit.tweet_id == "1001")

    assert hit.best_ref == "https://example.com/post"
    assert hit.best_source == "link"
    assert hit.chunk_count > 1
    assert hit.word_count == 2503
    assert hit.media == ["photo"]


def test_a_hit_says_what_the_bookmark_is(mcp_index):
    hit = next(h for h in mcp_server.search_bookmarks("needle cache", limit=4).hits if h.tweet_id == "1001")

    assert hit.text.startswith("A chart worth keeping")
    assert hit.title == "Cache Notes"


def test_a_post_hit_has_no_title(mcp_index):
    hit = next(h for h in mcp_server.search_bookmarks("demo clip", source="post").hits if h.tweet_id == "1002")
    assert hit.title is None
    assert hit.text == "Demo clip"


def test_get_bookmark_returns_attachments_but_not_document_body(mcp_index):
    [result] = mcp_server.get_bookmark(["1001"]).bookmarks

    assert result.author == "@alice"
    assert result.links[0].url == "https://example.com/post"
    assert result.media[0].alt_text == "a line chart"
    assert result.media[0].caption is None
    assert result.documents[0].title == "Cache Notes"
    assert result.documents[0].word_count == 2503
    assert "Needle cache method" not in result.model_dump_json()


def test_get_bookmark_takes_many_ids_in_order_and_names_the_missing(mcp_index):
    result = mcp_server.get_bookmark(["1002", "999", "1001", "1002"])

    assert [b.tweet_id for b in result.bookmarks] == ["1002", "1001"]
    assert result.missing == ["999"]
    assert result.bookmarks[0].documents == []


def test_get_bookmark_leaves_out_what_agents_do_not_use(mcp_index):
    dumped = mcp_server.get_bookmark(["1001"]).model_dump_json()
    for unused in ("avatar_url", "thumb_url", "bitrate", "small_url", "width", "media_key", "from_card"):
        assert unused not in dumped


def test_get_bookmark_includes_the_caption(mcp_index):
    from x_bookmarks_rag import db

    conn = db.connect()
    conn.execute(
        "INSERT INTO captions(media_key, text, attempts) VALUES('m1', 'Image: a line chart', 1)"
    )
    conn.commit()
    conn.close()
    [result] = mcp_server.get_bookmark(["1001"]).bookmarks
    assert result.media[0].caption == "Image: a line chart"


def test_read_document_pages_plain_text(mcp_index):
    first = mcp_server.read_document("1001")

    assert first.mode == "page"
    assert first.has_more is True
    assert first.next_offset == mcp_server.PAGE_CHARS
    assert "Needle cache method" in first.text
    assert "<p>" not in first.text

    second = mcp_server.read_document("1001", offset=first.next_offset)
    assert second.mode == "page"
    assert second.offset == mcp_server.PAGE_CHARS
    assert second.has_more is False


def test_read_document_search_stays_inside_the_selected_page(mcp_index):
    result = mcp_server.read_document(
        "https://www.example.com/post?utm_source=x",
        query="needle cache",
    )

    assert result.mode == "search"
    assert result.passages
    assert {passage.ref for passage in result.passages} == {"https://example.com/post"}
    assert "Needle cache method" in result.passages[0].text


def test_a_short_transcript_is_indexed_searchable_and_readable(mcp_index):
    from x_bookmarks_rag import transcribe as transcribe_mod

    conn = index_mod.connect()
    jobs = transcribe_mod.pending(conn)
    transcribe_mod.run(
        conn,
        jobs,
        transcriber=lambda jobs: iter(
            [{"url": jobs[0].url, "segments": [(0.0, 3.0, "Quantized kernels ship today.")], "lang": "en"}]
        ),
    )
    index_mod.build(conn)
    conn.close()

    hits = mcp_server.search_bookmarks("quantized kernels", source="video").hits
    assert [h.tweet_id for h in hits] == ["1002"]
    assert "[0:00] Quantized kernels ship today." in hits[0].snippet

    page = mcp_server.read_document("1002")
    assert page.documents[0].url == "https://x.com/bob/status/1002/video/1"
    assert "[0:00] Quantized kernels ship today." in page.text


def test_search_reports_last_sync_and_translated_originals(mcp_index):
    from x_bookmarks_rag import db, translate as translate_mod

    conn = index_mod.connect()
    db.set_state(conn, "last_sync_at", "2026-10-03T00:00:00+00:00")
    jobs = dict(translate_mod.pending(conn))
    original = next(p.text for p in jobs.values() if p.tweet_id == "1002" and p.source == "post")
    translate_mod.run(
        conn, list(jobs.items()),
        translator=lambda text: "@bob: Demo clip in English" if text == original else None,
    )
    index_mod.build(conn)
    conn.commit()
    conn.close()

    result = mcp_server.search_bookmarks("demo clip english", source="post")
    assert result.last_sync == "2026-10-03T00:00:00+00:00"
    hit = next(h for h in result.hits if h.tweet_id == "1002")
    assert hit.snippet == "@bob: Demo clip in English"
    assert hit.best_source_text == original


def test_mcp_call_returns_structured_content(mcp_index):
    async def call():
        return await mcp_server.server.call_tool("get_bookmark", {"tweet_ids": ["1001"]})

    result = anyio.run(call)
    [bookmark] = result.structured_content["bookmarks"]
    assert bookmark["tweet_id"] == "1001"
    assert bookmark["author"] == "@alice"


def test_a_page_shared_by_two_bookmarks_belongs_to_both(mcp_index):
    conn = index_mod.connect()
    conn.execute(
        "INSERT INTO links(tweet_id, url, domain) VALUES('1002', 'https://example.com/post', 'example.com')"
    )
    conn.commit()
    index_mod.build(conn)
    conn.close()

    hits = {hit.tweet_id: hit for hit in mcp_server.search_bookmarks("needle cache", limit=10).hits}
    assert hits["1002"].best_ref == "https://example.com/post"
    assert mcp_server.read_document("1002").documents[0].url == "https://example.com/post"

    # The page is chunked once per bookmark, but read once.
    passages = mcp_server.read_document("https://example.com/post", query="needle cache").passages
    assert len({p.position for p in passages}) == len(passages)


def test_search_trims_the_passage_around_the_match(mcp_index):
    hit = next(h for h in mcp_server.search_bookmarks("needle cache", limit=4).hits if h.tweet_id == "1001")

    assert len(hit.snippet) <= search_mod.SNIPPET_CHARS + 2
    assert "Needle" in hit.snippet
    assert hit.matched in ("keyword", "both")


def test_snippet_finds_the_densest_stretch_and_stems():
    text = "cache " + "filler " * 400 + "caching and eviction together " + "filler " * 400

    assert "eviction" in search_mod.snippet(text, "caching eviction", 200)
    assert search_mod.snippet("short", "anything") == "short"
    assert search_mod.snippet(text, "unrelated", 100).startswith("cache")


def test_a_passage_leads_to_its_neighbours(mcp_index):
    hit = next(h for h in mcp_server.search_bookmarks("needle cache", limit=4).hits if h.tweet_id == "1001")

    result = mcp_server.read_document(hit.best_ref, position=1)

    assert result.mode == "around"
    assert [p.position for p in result.passages] == [0, 1, 2]
    with pytest.raises(ValueError, match="no passage"):
        mcp_server.read_document(hit.best_ref, position=9_999)


def test_list_bookmarks_is_newest_saved_first_and_filters(mcp_index):
    everything = mcp_server.list_bookmarks().bookmarks
    assert len(everything) > 1
    assert [b.tweet_id for b in everything] == [
        row.tweet_id
        for row in sorted(everything, key=lambda b: _sort_index(b.tweet_id), reverse=True)
    ]

    assert {b.author for b in mcp_server.list_bookmarks(author="alice").bookmarks} == {"@alice"}
    assert mcp_server.list_bookmarks(saved_after=date(2999, 1, 1)).bookmarks == []
    assert mcp_server.list_bookmarks(limit=1).next_offset == 1


def test_sync_status_shows_why_the_last_run_failed(mcp_index, monkeypatch):
    from x_bookmarks_rag import sync as sync_mod

    monkeypatch.setattr(sync_mod, "services", lambda: {"x_session": "ready"})
    sync_mod.record(
        sync_started_at="2026-11-20T10:00:00+00:00", sync_finished_at="2026-11-20T10:05:00+00:00",
        sync_stage="", sync_failed="capture",
    )
    config.SYNC_LOG.write_text("capture\nSession expired. Run `xbm login`.\n")

    status = mcp_server.sync_status()
    assert status.state == "failed"
    assert status.failed_stages == ["capture"]
    assert status.log_tail[-1] == "Session expired. Run `xbm login`."
    assert status.counts["bookmarks"] > 0


def test_sync_bookmarks_starts_one_detached_sync(mcp_index, monkeypatch):
    from x_bookmarks_rag import sync as sync_mod

    started = []
    monkeypatch.setattr(sync_mod, "services", lambda: {})
    monkeypatch.setattr(sync_mod.subprocess, "Popen", lambda args, **kw: started.append((args, kw)))

    assert mcp_server.sync_bookmarks().started
    args, kw = started[0]
    assert args[0].endswith("/xbm") and args[1:] == ["sync"]
    assert kw["start_new_session"]

    with sync_mod.lock():
        assert not mcp_server.sync_bookmarks().started
    assert len(started) == 1
