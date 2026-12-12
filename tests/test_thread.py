"""Thread capture: what is kept from a TweetDetail response, and what it feeds."""

from __future__ import annotations

import json

import pytest

from x_bookmarks_rag import config, db, extract, index, normalize, thread

from . import fixtures
from .fixtures import _tweet, _user

ALICE, BOB, CAROL = _user("u1", "alice"), _user("u2", "bob"), _user("u3", "carol")


def _post(rest_id: str, user: dict, text: str, *, reply_to: str | None = None, link: str | None = None) -> dict:
    legacy = {"full_text": text, "entities": {}, "in_reply_to_status_id_str": reply_to}
    if link:
        legacy["full_text"] += " https://t.co/x"
        legacy["entities"] = {"urls": [{"url": "https://t.co/x", "expanded_url": link}]}
    return _tweet(rest_id, user, legacy)


def _item(tweet: dict, display: str) -> dict:
    return {"itemType": "TimelineTweet", "tweet_results": {"result": tweet}, "tweetDisplayType": display}


def tweet_detail(*, focal: str = "20", above: bool = True, thread_below: bool = True) -> dict:
    """Shaped like the real response: posts above as items, the saved post, then
    modules of replies, the author's own marked SelfThread."""
    entries = []
    if above:
        entries.append({"entryId": "tweet-10", "content": {"entryType": "TimelineTimelineItem",
                        "itemContent": _item(_post("10", CAROL, "What do you all use for evals?"), "Tweet")}})
    entries.append({"entryId": f"tweet-{focal}", "content": {"entryType": "TimelineTimelineItem",
                    "itemContent": _item(_post(focal, ALICE, "Here is my setup 🧵", reply_to="10" if above else None), "SelfThread")}})
    if thread_below:
        entries.append({"entryId": "conversationthread-21", "content": {"entryType": "TimelineTimelineModule", "items": [
            {"entryId": "conversationthread-21-tweet-21", "item": {"itemContent": _item(
                _post("21", ALICE, "The repo:", reply_to=focal, link="https://github.com/alice/evals"), "SelfThread")}},
        ]}})
    entries.append({"entryId": "conversationthread-30", "content": {"entryType": "TimelineTimelineModule", "items": [
        {"entryId": "conversationthread-30-tweet-30", "item": {"itemContent": _item(
            _post("30", BOB, "so cool", reply_to=focal, link="https://spam.example"), "Tweet")}},
        {"entryId": "conversationthread-30-tweet-31", "item": {"itemContent": _item(
            _post("31", ALICE, "thanks!", reply_to="30"), "Tweet")}},
        {"entryId": "conversationthread-30-cursor", "item": {"itemContent": {"itemType": "TimelineTimelineCursor"}}},
    ]}})
    return {"data": {"threaded_conversation_with_injections_v2": {"instructions": [
        {"type": "TimelineClearCache"}, {"type": "TimelineAddEntries", "entries": entries}]}}}


JOB = thread.Job("https://x.com/alice/status/20/thread", "https://x.com/alice/status/20", "20")


def test_keeps_the_post_above_and_the_authors_thread_but_not_other_replies():
    found = thread.posts(tweet_detail(), "20")
    assert [(p["tweet_id"], p["handle"], p["saved"]) for p in found] == [
        ("10", "carol", False), ("20", "alice", True), ("21", "alice", False),
    ]
    assert found[2]["text"] == "The repo: https://github.com/alice/evals"


def test_links_come_from_the_thread_not_from_other_replies():
    assert thread.thread_links(thread.posts(tweet_detail(), "20")) == ["https://github.com/alice/evals"]


def test_a_thread_becomes_a_document_that_counts_only_the_new_words():
    doc = thread.to_document(JOB, thread.posts(tweet_detail(above=False), "20"))
    assert doc.title == "Thread by @alice (2 posts)"
    assert doc.word_count == 3  # "The repo: <link>"
    assert "<p>@alice: Here is my setup 🧵</p>" in doc.body
    assert doc.kind == "thread" and doc.tweet_id == "20"


def test_a_reply_is_titled_as_a_conversation():
    doc = thread.to_document(JOB, thread.posts(tweet_detail(thread_below=False), "20"))
    assert doc.title == "Conversation (2 posts)"
    assert doc.word_count == 7  # "What do you all use for evals?"


def test_a_post_with_nothing_around_it_is_done_with_no_words():
    doc = thread.to_document(JOB, thread.posts(tweet_detail(above=False, thread_below=False), "20"))
    assert doc.word_count == 0


def test_a_response_without_the_saved_post_yields_nothing():
    assert thread.posts(tweet_detail(), "999") == []


@pytest.mark.parametrize("text, expected", [
    ("Here's the journey 🧵", True),
    ("1/ Chrome quietly shipped a feature", True),
    ("the secret behind good cold emails 1/6", True),
    ("Link in the thread below :)", True),
    ("Prompt below ⬇️", True),
    ("link in the replies", True),
    ("Shipped v2 of my plugin", False),
    ("Saved 10/10 would read again", False),
])
def test_text_that_says_the_post_continues(text, expected):
    assert bool(thread.CONTINUES.search(text)) is expected


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "data" / "raw")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "data" / "bookmarks.db")
    config.ensure_dirs()
    run_dir = config.RAW_DIR / "run1"
    run_dir.mkdir(parents=True)
    (run_dir / "page-0001.json").write_text(json.dumps(fixtures.page()))
    normalize.normalize()
    conn = db.connect()
    # 1001 is a reply; 1002 opens a thread; 1003 and 1004 are neither.
    conn.execute("UPDATE bookmarks SET conversation_id = '900' WHERE tweet_id = '1001'")
    conn.execute("UPDATE bookmarks SET text = 'How I ship 🧵' WHERE tweet_id = '1002'")
    conn.commit()
    return conn


def test_pending_picks_replies_and_posts_that_continue(workspace):
    assert {job.tweet_id for job in thread.pending(workspace)} == {"1001", "1002"}
    assert thread.pending(workspace)[0].url.endswith("/thread")


def test_a_thread_with_a_saved_response_is_not_fetched_again(workspace):
    job = next(j for j in thread.pending(workspace) if j.tweet_id == "1002")
    # A document alone is not enough: it may predate saved responses.
    extract.save(workspace, extract.Document(url=job.url, kind="thread", tweet_id="1002"))
    assert {j.tweet_id for j in thread.pending(workspace)} == {"1001", "1002"}
    thread.raw_path("1002").parent.mkdir(parents=True)
    thread.raw_path("1002").write_text("{}")
    assert {j.tweet_id for j in thread.pending(workspace)} == {"1001"}


def test_a_failed_thread_is_retried_until_it_runs_out_of_attempts(workspace):
    job = next(j for j in thread.pending(workspace) if j.tweet_id == "1002")
    failed = extract.Document(url=job.url, kind="thread", tweet_id="1002", error="no TweetDetail response")
    for _ in range(extract.MAX_ATTEMPTS):
        assert "1002" in {j.tweet_id for j in thread.pending(workspace)}
        extract.save(workspace, failed)
    assert "1002" not in {j.tweet_id for j in thread.pending(workspace)}
    assert "1002" in {j.tweet_id for j in thread.pending(workspace, retry_failed=True)}


def test_rebuild_derives_threads_from_saved_responses(workspace, monkeypatch):
    thread.raw_path("1002").parent.mkdir(parents=True)
    thread.raw_path("1002").write_text(json.dumps(tweet_detail(focal="1002", above=False)))
    assert thread.rebuild(workspace) == 1
    body = workspace.execute("SELECT body FROM documents WHERE tweet_id = '1002' AND kind = 'thread'").fetchone()[0]
    assert "The repo:" in body
    assert thread.rebuild(workspace) == 0  # nothing changed, nothing written

    # A change to what is kept reaches threads fetched before it.
    monkeypatch.setattr(thread, "to_document", lambda job, found: extract.Document(
        url=job.url, kind="thread", tweet_id=job.tweet_id, body="changed", word_count=1))
    assert thread.rebuild(workspace) == 1


def test_pause_waits_for_x_window_when_it_is_nearly_spent(monkeypatch):
    slept = []
    monkeypatch.setattr(thread.time, "sleep", slept.append)
    monkeypatch.setattr(thread.time, "time", lambda: 1000.0)
    doc = extract.Document(url="u", kind="thread")

    thread.pause(thread.Fetched(doc, [], remaining=50, reset=1600.0))
    assert thread.DELAY_S[0] <= slept[-1] <= thread.DELAY_S[1]

    thread.pause(thread.Fetched(doc, [], remaining=thread.RESERVE, reset=1600.0))
    assert slept[-1] == 605.0

    with pytest.raises(thread.RateLimited):
        thread.pause(thread.Fetched(doc, [], remaining=0, reset=1000.0 + thread.MAX_WAIT_S + 60))


def test_two_silent_pages_stop_the_run_without_costing_attempts(workspace, monkeypatch):
    import playwright.sync_api

    class Fake:  # stands in for Playwright: every attribute and call returns itself
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(playwright.sync_api, "sync_playwright", Fake)
    monkeypatch.setattr(thread.time, "sleep", lambda s: None)
    fetched = []

    def silent(page, job):
        fetched.append(job.tweet_id)
        return thread.Fetched(extract.Document(url=job.url, kind="thread", tweet_id=job.tweet_id,
                                               error="no TweetDetail response"), [], silent=True)

    monkeypatch.setattr(thread, "fetch", silent)
    jobs = thread.pending(workspace)
    with pytest.raises(thread.RateLimited):
        thread.run(workspace, jobs)
    assert fetched == [j.tweet_id for j in jobs[:2]]
    # The first silent page is recorded; the second, which stopped the run, is not.
    errors = workspace.execute("SELECT count(*) FROM documents WHERE kind = 'thread'").fetchone()[0]
    assert errors == 1


def test_a_thread_is_indexed_and_its_links_are_extracted(workspace):
    job = next(j for j in thread.pending(workspace) if j.tweet_id == "1002")
    found = thread.posts(tweet_detail(focal="1002", above=False), "1002")
    extract.save(workspace, thread.to_document(job, found))
    thread.save_links(workspace, "1002", thread.thread_links(found))

    assert "https://github.com/alice/evals" in {j.url for j in extract.pending(workspace)}
    owned = {r["url"] for r in workspace.execute("SELECT url FROM bookmark_documents WHERE tweet_id = '1002'")}
    assert {job.url, "https://github.com/alice/evals"} <= owned

    pieces = index._collect(workspace)["1002"]
    [chunk] = [p for p in pieces if p.source == "thread"]
    assert chunk.ref == job.url and "The repo: https://github.com/alice/evals" in chunk.text
