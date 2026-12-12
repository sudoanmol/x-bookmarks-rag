"""The post a bookmarked reply answers: parsing, pacing rules, and what it feeds."""

from __future__ import annotations

import json

import httpx
import pytest

from x_bookmarks_rag import config, db, index, mcp_server, normalize, replies

from . import fixtures


def answer(text: str, *, handle: str = "carol", urls: list[dict] | None = None, start: int = 0) -> dict:
    """Shaped like a cdn.syndication.twimg.com/tweet-result answer."""
    return {
        "__typename": "Tweet",
        "id_str": "900",
        "text": text,
        "display_text_range": [start, len(text)],
        "entities": {"urls": urls or []},
        "user": {"screen_name": handle},
    }


@pytest.mark.parametrize(
    ("text", "start", "urls", "expected"),
    [
        # X's display range skips the @handles it added to a reply...
        ("@alice @bob What do you use for evals?", 12, None, "What do you use for evals?"),
        ("@alice", 7, None, ""),
        # ...but keeps one the author wrote.
        ("@alice is right", 0, None, "@alice is right"),
        ("Q&amp;A at 5 -&gt; join", 0, None, "Q&A at 5 -> join"),
        ("Read this https://t.co/abc", 0, [{"url": "https://t.co/abc", "expanded_url": "https://example.com/a"}],
         "Read this https://example.com/a"),
        ("A chart https://t.co/pic", 0, None, "A chart"),  # a photo link says nothing
    ],
)
def test_parse_cleans_the_parent_text(text, start, urls, expected):
    assert replies.parse(answer(text, urls=urls, start=start)) == ("carol", expected, None)


def test_a_deleted_parent_is_an_error_not_text():
    author, text, error = replies.parse({"__typename": "TweetTombstone"})
    assert (author, text) == (None, None)
    assert error.startswith("no post")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "data" / "raw")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "bookmarks.db")
    monkeypatch.setattr(index.embed, "embed_documents", lambda texts, batch=32: [[0.1] * 768 for _ in texts])
    monkeypatch.setattr(replies.time, "sleep", lambda s: None)
    config.ensure_dirs()
    page = fixtures.page()
    # Make 1001 a reply to post 900.
    tweet = page["data"]["bookmark_timeline_v2"]["timeline"]["instructions"][0]["entries"][0][
        "content"]["itemContent"]["tweet_results"]["result"]
    tweet["legacy"]["in_reply_to_status_id_str"] = "900"
    run = config.RAW_DIR / "20200101T000000Z"
    run.mkdir(parents=True)
    (run / "page-0001.json").write_text(json.dumps(page))
    normalize.normalize()
    conn = db.connect()
    yield conn
    conn.close()


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_normalize_records_which_post_a_reply_answers(workspace):
    rows = workspace.execute("SELECT tweet_id, parent_id FROM replies").fetchall()
    assert [tuple(r) for r in rows] == [("1001", "900")]
    assert [(j.tweet_id, j.parent_id) for j in replies.pending(workspace)] == [("1001", "900")]


def test_a_fetched_parent_feeds_search_and_get_bookmark(workspace, monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.params["id"])
        return httpx.Response(200, json=answer("@alice What do you use for evals?", start=7))

    tally = replies.run(workspace, replies.pending(workspace), client=client(handler))
    assert tally == {"ok": 1, "failed": 0}
    assert seen == ["900"]
    assert replies.raw_path("900").exists()
    assert replies.pending(workspace) == []

    # A rebuild keeps what was fetched.
    normalize.normalize()
    row = workspace.execute("SELECT author, text FROM replies WHERE tweet_id = '1001'").fetchone()
    assert tuple(row) == ("carol", "What do you use for evals?")

    conn = index.connect()
    index.build(conn)
    [chunk] = conn.execute("SELECT text FROM chunks WHERE source = 'reply_to'").fetchall()
    assert chunk[0] == "@alice: replying to @carol: What do you use for evals?"
    conn.close()

    [bookmark] = mcp_server.get_bookmark(["1001"]).bookmarks
    assert bookmark.reply_to.model_dump() == {"tweet_id": "900", "text": "@carol: What do you use for evals?"}
    [other] = mcp_server.get_bookmark(["1002"]).bookmarks
    assert other.reply_to is None


def test_a_missing_parent_is_tried_again_until_it_runs_out(workspace):
    gone = client(lambda request: httpx.Response(404))
    for _ in range(replies.MAX_ATTEMPTS):
        assert replies.run(workspace, replies.pending(workspace), client=gone) == {"ok": 0, "failed": 1}
    assert replies.pending(workspace) == []
    assert len(replies.pending(workspace, retry_failed=True)) == 1


def test_a_429_stops_the_stage(workspace):
    with pytest.raises(replies.Refused):
        replies.run(workspace, replies.pending(workspace), client=client(lambda request: httpx.Response(429)))


def test_failures_in_a_row_stop_the_stage_without_costing_attempts(workspace):
    workspace.execute("INSERT INTO replies(tweet_id, parent_id) VALUES('1002', '901')")
    workspace.commit()
    calls = []

    def handler(request):
        calls.append(request.url.params["id"])
        return httpx.Response(503)

    with pytest.raises(replies.Refused):
        replies.run(workspace, replies.pending(workspace), client=client(handler))
    assert len(calls) == replies.FAILURES_TO_STOP
    attempts = [r[0] for r in workspace.execute("SELECT attempts FROM replies ORDER BY tweet_id")]
    assert sorted(attempts) == [0, 1]  # the request that stopped the stage is not counted


def test_an_empty_answer_is_not_saved_as_fetched(workspace):
    # Without a token the endpoint answers 200 with `{}`.
    empty = client(lambda request: httpx.Response(200, json={}))
    assert replies.run(workspace, replies.pending(workspace), client=empty) == {"ok": 0, "failed": 1}
    assert not replies.raw_path("900").exists()
    assert len(replies.pending(workspace)) == 1


def test_every_request_carries_a_token(workspace):
    sent = []

    def handler(request):
        sent.append(dict(request.url.params))
        return httpx.Response(200, json=answer("hi"))

    replies.run(workspace, replies.pending(workspace), client=client(handler))
    assert sent[0]["id"] == "900" and sent[0]["token"]
    assert "0" not in replies.token("2125587951979553025") and "." not in replies.token("2125587951979553025")


def test_a_long_parent_gets_its_full_text_from_fxtwitter(workspace):
    cut = {**answer("The first 275 characters of a long post"), "note_tweet": {"id": "x"}}
    full = {"code": 200, "tweet": {"text": "The first 275 characters of a long post, and the rest of it."}}
    asked = []

    def handler(request):
        asked.append(request.url.host)
        if request.url.host == "api.fxtwitter.com":
            return httpx.Response(200, json=full)
        return httpx.Response(200, json=cut)

    replies.run(workspace, replies.pending(workspace), client=client(handler))
    assert asked == ["cdn.syndication.twimg.com", "api.fxtwitter.com"]
    text = workspace.execute("SELECT text FROM replies WHERE tweet_id = '1001'").fetchone()[0]
    assert text.endswith("and the rest of it.")
    assert replies.pending(workspace) == []


def test_a_failed_full_text_keeps_the_cut_text_and_asks_again_next_time(workspace):
    cut = {**answer("The cut text"), "note_tweet": {"id": "x"}}

    def handler(request):
        if request.url.host == "api.fxtwitter.com":
            return httpx.Response(200, text="<!DOCTYPE html>")  # how a missing post looks
        return httpx.Response(200, json=cut)

    replies.run(workspace, replies.pending(workspace), client=client(handler))
    row = workspace.execute("SELECT text, attempts, error FROM replies WHERE tweet_id = '1001'").fetchone()
    assert tuple(row) == ("The cut text", 1, None)
    [job] = replies.pending(workspace)

    # Next sync: only FxTwitter is asked, and the parent's attempts stay.
    later = client(lambda request: httpx.Response(200, json={"tweet": {"text": "The whole text"}}))
    replies.run(workspace, [job], client=later)
    row = workspace.execute("SELECT text, attempts FROM replies WHERE tweet_id = '1001'").fetchone()
    assert tuple(row) == ("The whole text", 1)
