"""Extraction helpers. Pure functions, no browser, no network."""

from __future__ import annotations

import pytest

from x_bookmarks_rag import config, db, extract, parse


# --------------------------------------------------------------------------
# URL normalization. arXiv PDF links made the browser start a download instead
# of rendering, which is how this rule was found.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("https://arxiv.org/pdf/2401.00001", "https://arxiv.org/abs/2401.00001"),
        ("https://arxiv.org/pdf/2401.00001.pdf", "https://arxiv.org/abs/2401.00001"),
        ("https://arxiv.org/abs/2401.00001", "https://arxiv.org/abs/2401.00001"),
        ("https://www.example.com/post", "https://example.com/post"),
    ],
)
def test_normalize_url(raw, expected):
    assert parse.normalize_url(raw) == expected


def test_tracking_parameters_are_dropped_so_duplicates_collapse():
    a = parse.normalize_url("https://example.com/a?utm_source=x&utm_medium=y")
    b = parse.normalize_url("https://example.com/a")
    assert a == b


def test_meaningful_query_parameters_survive():
    url = parse.normalize_url("https://example.com/search?q=rust&page=2")
    assert "q=rust" in url and "page=2" in url


def test_fragments_are_dropped():
    assert "#" not in parse.normalize_url("https://example.com/a#section")


@pytest.mark.parametrize(
    "url, is_file",
    [
        ("https://example.com/paper.pdf", True),
        ("https://example.com/clip.mp4", True),
        ("https://example.com/photo.JPEG", True),
        ("https://example.com/article", False),
        ("https://example.com/a.pdf/not-really", False),
    ],
)
def test_binary_targets_are_recognized(url, is_file):
    assert extract.looks_like_a_file(url) is is_file


# --------------------------------------------------------------------------
# X Article text. content_state is the authoritative copy and proves a rendered
# extraction was not truncated.
# --------------------------------------------------------------------------


def _payload(blocks):
    return {"data": {"tweetResult": {"result": {"article": {"article_results": {
        "result": {"content_state": {"blocks": blocks}}}}}}}}


def test_content_state_is_found_however_deeply_nested():
    payload = _payload([{"text": "first"}, {"text": "second"}])
    assert extract.article_text(payload) == "first\nsecond"


def test_missing_content_state_returns_empty_not_an_error():
    assert extract.article_text({"data": {"nothing": 1}}) == ""
    assert extract.find_content_state({"a": [1, 2, {"b": None}]}) is None


def test_blocks_without_text_are_tolerated():
    assert extract.article_text(_payload([{"text": "a"}, {}, {"text": "b"}])) == "a\n\nb"


def test_content_state_survives_a_list_in_the_path():
    payload = {"data": {"items": [{"x": 1}, _payload([{"text": "deep"}])]}}
    assert extract.article_text(payload) == "deep"


def test_run_raises_when_a_worker_crashes(monkeypatch):
    def crash(_lane, _report):
        raise OSError("no browser")

    monkeypatch.setattr(extract, "_worker", crash)
    job = extract.Job(url="https://example.com", kind="link", tweet_id="1")
    with pytest.raises(RuntimeError, match="no browser"):
        extract.run(None, [job])


def test_a_sheet_becomes_one_paragraph_per_row():
    from x_bookmarks_rag.extract import sheet_html

    assert sheet_html('Name,,Site\n,,\n"A & B",,a.com\n') == "<p>Name | Site</p><p>A &amp; B | a.com</p>"


# --------------------------------------------------------------------------
# Retries. A refetch overwrites the row, so a document that is being served
# must never be fetched again, whatever note it carries.
# --------------------------------------------------------------------------

POST = "https://x.com/alice/status/1"
LINK = "https://example.com/a"


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "bookmarks.db")
    conn = db.connect()
    conn.execute("INSERT INTO authors(author_id, screen_name) VALUES('a', 'alice')")
    conn.execute(
        "INSERT INTO bookmarks(tweet_id, sort_index, author_id, text, url, captured_at, last_seen_at, article_id)"
        " VALUES('1', '1', 'a', 'post', ?, '2026', '2026', 'art')", (POST,),
    )
    conn.execute("INSERT INTO links(tweet_id, url) VALUES('1', ?)", (LINK,))
    conn.commit()
    yield conn
    conn.close()


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("attempts", [1, 2, 9])
@pytest.mark.parametrize("error", [None, "a note"])
@pytest.mark.parametrize("words", [0, extract.THIN_WORDS - 1, extract.THIN_WORDS, 500])
@pytest.mark.parametrize(("url", "kind"), [(POST, "x_article"), (LINK, "link")])
def test_a_served_document_is_never_fetched_again(conn, url, kind, words, error, attempts, retry):
    for _ in range(attempts):
        extract.save(conn, extract.Document(url, kind, body="text", word_count=words, error=error))

    fetching = url in {job.url for job in extract.pending(conn, retry_failed=retry)}
    served = conn.execute(f"SELECT 1 FROM documents d WHERE url = ? AND {extract.READABLE_SQL}", (url,)).fetchone()
    if served or not error:
        assert not fetching
    else:
        assert fetching == (retry or attempts < extract.MAX_ATTEMPTS)


def test_an_article_rescued_from_a_short_render_is_done(conn, monkeypatch):
    class Page:
        """Renders 5 words of an article whose HTML embeds all 500."""

        def goto(self, *args, **kwargs):
            return self

        def text(self):
            return ""

        def wait_for_timeout(self, ms):
            pass

        def add_script_tag(self, path):
            pass

        def evaluate(self, js, url):
            return {"content": "<p>only a few words here</p>", "wordCount": 5}

    monkeypatch.setattr(parse, "embedded_responses", lambda html: [_payload([{"text": "word " * 500}])])
    doc = extract.extract_x_article(Page(), POST, "1")
    assert doc.word_count == 500 and not doc.failed
    extract.save(conn, doc)
    assert POST not in {job.url for job in extract.pending(conn, retry_failed=True)}
