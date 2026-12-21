"""Parser tests. These run offline against the synthetic fixture."""

from __future__ import annotations

import copy

import pytest

from x_bookmarks_rag import parse

from . import fixtures


@pytest.fixture
def records() -> dict[str, dict]:
    page = fixtures.page()
    parsed = [r for e in parse.iter_entries(page) if (r := parse.parse_entry(e))]
    return {r["bookmark"]["tweet_id"]: r for r in parsed}


def test_cursors_and_ads_are_skipped(records):
    assert set(records) == {"1001", "1002", "1003", "1004"}


def test_bottom_cursor_is_found():
    assert parse.bottom_cursor(fixtures.page()) == "NEXT"
    assert parse.bottom_cursor(fixtures.empty_page()) is None


def test_author_reads_the_new_field_location(records):
    author = records["1001"]["author"]
    assert author["screen_name"] == "alice"
    assert author["verified"] == 1


def test_author_falls_back_to_legacy_fields(records):
    author = records["1002"]["author"]
    assert author["screen_name"] == "bob"
    assert author["verified"] == 0


def test_tco_links_are_expanded_and_media_links_dropped(records):
    text = records["1001"]["bookmark"]["text"]
    assert "https://example.com/post" in text
    assert "t.co" not in text


def test_note_tweet_beats_truncated_full_text(records):
    bookmark = records["1003"]["bookmark"]
    assert bookmark["is_long"] == 1
    assert "well past the old limit" in bookmark["text"]
    assert "https://arxiv.org/abs/2401.00001" in bookmark["text"]


def test_visibility_wrapper_is_unwrapped(records):
    assert records["1003"]["bookmark"]["tweet_id"] == "1003"


def test_quoted_post_text_is_carried(records):
    bookmark = records["1003"]["bookmark"]
    assert bookmark["quoted_tweet_id"] == "999"
    assert "@dave: The original claim" == bookmark["quoted_text"]


def test_highest_bitrate_mp4_wins_over_hls(records):
    video = records["1002"]["media"][0]
    assert video["url"] == "https://video.twimg.com/high.mp4"
    assert video["bitrate"] == 2_176_000
    assert video["duration_ms"] == 92_000
    assert video["thumb_url"] == "https://pbs.twimg.com/poster.jpg"


def test_photo_keeps_alt_text_and_size(records):
    photo = records["1001"]["media"][0]
    assert photo["kind"] == "photo"
    assert photo["alt_text"] == "a line chart"
    assert (photo["width"], photo["height"]) == (1200, 800)


def test_card_enriches_the_matching_link(records):
    links = {link["url"]: link for link in records["1003"]["links"]}
    card = links["https://arxiv.org/abs/2401.00001"]
    assert card["title"] == "A Paper"
    assert card["domain"] == "arxiv.org"
    assert card["from_card"] == 1


def test_language_is_captured_for_translation(records):
    assert records["1002"]["bookmark"]["lang"] == "ja"


def test_created_at_becomes_iso(records):
    assert records["1001"]["bookmark"]["created_at"].startswith("2018-10-10T20:19:24")


def test_url_is_built_from_the_author_handle(records):
    assert records["1001"]["bookmark"]["url"] == "https://x.com/alice/status/1001"


# --------------------------------------------------------------------------
# Cards name their target by t.co. Guessing which link a card describes was a
# real bug; these lock the resolution behaviour.
# --------------------------------------------------------------------------


def _tweet_with_card(card_url: str, url_entities: list[dict]) -> dict:
    return {
        "__typename": "Tweet",
        "rest_id": "2001",
        "core": {"user_results": {"result": {"rest_id": "u9", "core": {"screen_name": "eve", "name": "Eve"}}}},
        "legacy": {"full_text": "two links", "lang": "en", "entities": {"urls": url_entities}},
        "card": {
            "legacy": {
                "url": card_url,
                "binding_values": [{"key": "title", "value": {"string_value": "Card Title"}}],
            }
        },
    }


def test_card_resolves_through_the_tco_short_link():
    tweet = _tweet_with_card(
        "https://t.co/second",
        [
            {"url": "https://t.co/first", "expanded_url": "https://first.example/a"},
            {"url": "https://t.co/second", "expanded_url": "https://second.example/b"},
        ],
    )
    links = {link["url"]: link for link in parse.extract_links(tweet)}
    assert len(links) == 2
    assert links["https://second.example/b"]["title"] == "Card Title"
    assert links["https://first.example/a"]["title"] is None


def test_unmatched_card_becomes_its_own_link_instead_of_hijacking_one():
    tweet = _tweet_with_card(
        "https://elsewhere.example/c",
        [{"url": "https://t.co/first", "expanded_url": "https://first.example/a"}],
    )
    links = {link["url"]: link for link in parse.extract_links(tweet)}
    assert links["https://first.example/a"]["from_card"] == 0
    assert links["https://elsewhere.example/c"]["title"] == "Card Title"


def test_self_referencing_x_links_are_ignored():
    tweet = _tweet_with_card(
        "card://internal",
        [{"url": "https://t.co/q", "expanded_url": "https://x.com/alice/status/5"}],
    )
    assert parse.extract_links(tweet) == []


# --------------------------------------------------------------------------
# Transcription downloads the smallest variant. A 44-minute clip is 3.3 GB at
# the top bitrate and 81 MB at the bottom one, for the same speech.
# --------------------------------------------------------------------------


def test_smallest_mp4_is_kept_for_transcription(records):
    video = records["1002"]["media"][0]
    assert video["small_url"] == "https://video.twimg.com/low.mp4"
    assert video["small_bitrate"] == 832_000
    assert video["small_bitrate"] < video["bitrate"]


def test_photos_have_no_small_variant(records):
    assert records["1001"]["media"][0]["small_url"] is None


def test_video_variants_ignores_hls_and_handles_empty():
    assert parse.video_variants({"variants": []}) == (None, None, None, None)
    assert parse.video_variants(
        {"variants": [{"content_type": "application/x-mpegURL", "url": "x.m3u8"}]}
    ) == (None, None, None, None)


# --------------------------------------------------------------------------
# X Articles arrive as a stub. The body needs a second visit.
# --------------------------------------------------------------------------


def test_article_stub_is_captured(records):
    bookmark = records["1004"]["bookmark"]
    assert bookmark["article_id"] == "77"
    assert bookmark["article_title"] == "Step-By-Step LLM Engineering"
    assert bookmark["article_preview"].startswith("At some point")


def test_ordinary_posts_have_no_article_fields(records):
    assert records["1001"]["bookmark"]["article_id"] is None


def test_internal_x_article_link_is_not_a_link_row(records):
    """The article is tracked by article_id, so its x.com URL is not a link."""
    assert records["1004"]["links"] == []


def test_links_are_stored_under_the_document_key():
    # Documents are keyed by normalize_url, so links must be too, or the two
    # stop joining.
    tweet = {
        "rest_id": "1",
        "legacy": {"entities": {"urls": [
            {"url": "https://t.co/x", "expanded_url": "https://www.example.com/a?utm_source=x"},
        ]}},
    }
    assert [link["url"] for link in parse.extract_links(tweet)] == ["https://example.com/a"]


@pytest.mark.parametrize(
    ("escaped", "plain"),
    [
        ("Q&amp;A", "Q&A"),
        ("a &lt;b&gt; c", "a <b> c"),
        ("x -&gt; y &amp;&amp; z", "x -> y && z"),
        ("typed &amp;amp; literally", "typed &amp; literally"),
        ("no entities", "no entities"),
    ],
)
def test_full_text_is_unescaped_but_note_tweet_is_not(escaped, plain):
    # X escapes legacy.full_text only; note_tweet text arrives plain, so a
    # literal "&amp;" in a long post is real text and must survive.
    short = {"legacy": {"full_text": escaped, "entities": {}}}
    assert parse.extract_text(short) == (plain, False)
    long = {"legacy": {"full_text": "cut"}, "note_tweet": {"note_tweet_results": {"result": {"text": escaped}}}}
    assert parse.extract_text(long) == (escaped, True)


# --------------------------------------------------------------------------
# BookmarkTimeline, the shape X's web client sends since December 2026
# --------------------------------------------------------------------------


@pytest.fixture
def new_records() -> dict[str, dict]:
    page = fixtures.new_page()
    parsed = [r for e in parse.iter_entries(page) if (r := parse.parse_entry(e))]
    return {r["bookmark"]["tweet_id"]: r for r in parsed}


def test_new_shape_reads_entries_and_cursor(new_records):
    assert set(new_records) == {"2001", "2002"}
    assert new_records["2001"]["bookmark"]["sort_index"] == "1885096691091292071"
    assert parse.bottom_cursor(fixtures.new_page()) == "NEXT2"


def test_new_shape_text_dates_and_counts(new_records):
    bookmark = new_records["2001"]["bookmark"]
    assert bookmark["text"] == "Tom & Jerry chart https://example.com/post"
    assert bookmark["created_at"] == "2026-12-20T07:16:59+00:00"
    assert (bookmark["favorite_count"], bookmark["bookmark_count"]) == (7, 4)
    assert bookmark["lang"] == "en"
    assert new_records["2001"]["author"]["verified"] == 1


def test_new_shape_media_keep_their_caption_keys(new_records):
    photo = new_records["2001"]["media"][0]
    assert (photo["media_key"], photo["alt_text"], photo["width"]) == ("3_555", "a line chart", 1200)
    video = new_records["2002"]["media"][0]
    assert video["media_key"] == "13_777"
    assert (video["url"], video["small_url"]) == (
        "https://video.twimg.com/amplify_video/777/vid/big.mp4",
        "https://video.twimg.com/amplify_video/777/vid/small.mp4",
    )


def test_new_shape_reply_quote_and_links(new_records):
    bookmark = new_records["2002"]["bookmark"]
    assert bookmark["reply_to_id"] == "1999"
    assert bookmark["quoted_text"] == "@erin: the quoted post"
    assert [link["url"] for link in new_records["2001"]["links"]] == ["https://example.com/post"]


def test_embedded_page_is_read_from_the_history_html():
    article = {"data": {"tweet_result": {"content_state": {"blocks": []}}}}
    html_text = fixtures.embed_in_html(article, fixtures.new_page())
    assert parse.embedded_page(html_text) == fixtures.new_page()
    assert parse.embedded_responses(html_text)[0] == article
    assert parse.embedded_page("<html>signed out</html>") is None


# --------------------------------------------------------------------------
# Format changes are caught, not stored
# --------------------------------------------------------------------------


def _posts(page: dict) -> list[dict]:
    return [e for e in parse.iter_entries(page) if not (e.get("entryId") or e.get("entry_id")).startswith("cursor-")]


def test_both_shapes_read_cleanly():
    assert parse.unreadable_entries(fixtures.page()) == []
    assert parse.unreadable_entries(fixtures.new_page()) == []


def _result(entry: dict) -> dict:
    return entry["content"]["itemContent"]["tweet_results"]["result"]


def _real_tweet(entry: dict) -> dict:
    result = _result(entry)
    return result.get("tweet") or result


# Each is a way X could move a field the parser needs.
FORMAT_CHANGES = {
    "date moved": lambda e: (_real_tweet(e).pop("details", None), (_real_tweet(e).get("legacy") or {}).pop("created_at", None)),
    "author moved": lambda e: _real_tweet(e)["core"].pop("user_results"),
    "sort index renamed": lambda e: (e.pop("sortIndex", None), e.pop("sort_index", None), e.__setitem__("sortKey", "5")),
    "post moved": lambda e: e["content"]["itemContent"].__setitem__("post_results", e["content"]["itemContent"].pop("tweet_results")),
    "item type renamed": lambda e: (e["content"]["itemContent"].pop("itemType", None), e["content"]["itemContent"].__setitem__("__typename", "TimelinePost")),
}


@pytest.mark.parametrize("change", FORMAT_CHANGES)
@pytest.mark.parametrize("make_page", [fixtures.page, fixtures.new_page], ids=["old shape", "new shape"])
def test_every_post_with_a_moved_field_is_flagged(make_page, change):
    page = copy.deepcopy(make_page())
    posts = _posts(page)
    for entry in posts:
        FORMAT_CHANGES[change](entry)
    assert len(parse.unreadable_entries(page)) == len(posts)


def test_a_deleted_post_is_not_a_format_change():
    page = copy.deepcopy(fixtures.new_page())
    _posts(page)[0]["content"]["itemContent"]["tweet_results"]["result"] = {"__typename": "TweetTombstone"}
    assert parse.unreadable_entries(page) == []


def test_bookmark_pages_are_recognised_by_content():
    page = copy.deepcopy(fixtures.new_page())
    assert parse.is_bookmarks_page(page)
    page["data"]["bookmark_timeline_v3"] = page["data"].pop("bookmark_timeline_v2")
    assert parse.is_bookmarks_page(page) and len(list(parse.iter_entries(page))) == 4
    assert not parse.is_bookmarks_page({"data": {"home_timeline": {"timeline": {"instructions": []}}}})
    assert not parse.is_bookmarks_page({"data": {"viewer": {}}})
    assert not parse.is_bookmarks_page([1, 2])
