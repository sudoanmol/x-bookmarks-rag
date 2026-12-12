"""Graded eval and the grader's plumbing. No call reaches Claude."""

from __future__ import annotations

import json
from datetime import date

import pytest

from x_bookmarks_rag import evaluate, judge
from x_bookmarks_rag import index as index_mod

from .test_index import indexed  # noqa: F401  (pytest fixture)


def test_ndcg_is_one_for_the_ideal_order_and_less_when_reversed():
    grades = {"a": 2, "b": 1, "c": 0}
    assert evaluate.ndcg(["a", "b", "c"], grades) == pytest.approx(1.0)
    assert evaluate.ndcg(["c", "b", "a"], grades) < 0.7


def test_ndcg_scores_an_unjudged_result_as_irrelevant():
    assert evaluate.ndcg(["x", "a"], {"a": 2}) == pytest.approx(1 / 1.5849625, rel=1e-6)


def test_recall_counts_grades_one_and_two():
    grades = {"a": 2, "b": 1, "c": 0}
    assert evaluate.recall(["a", "c"], grades) == 0.5
    assert evaluate.recall(["b", "a"], grades) == 1.0


def test_queries_keep_their_filters_as_dates(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"query": "skills", "limit": 25, "saved_after": "2026-11-10"}) + "\n\n")
    [q] = evaluate.load_queries(path)
    assert q.limit == 25
    assert q.filters()["saved_after"] == date(2026, 11, 10)


def test_the_latest_grade_wins(tmp_path):
    path = tmp_path / "j.jsonl"
    evaluate.append_judgments(path, "q", {"1": 0})
    evaluate.append_judgments(path, "q", {"1": 2, "2": 1})
    assert evaluate.load_judgments(path) == {("q", "1"): 2, ("q", "2"): 1}


def test_unjudged_top_results_are_reported():
    queries = [evaluate.Query("q")]
    result = evaluate.run_graded(None, queries, {("q", "a"): 2}, ranker=lambda conn, q, depth: ["a", "b"])
    assert result.unjudged == 1
    assert result.per_query[0]["unjudged"] == ["b"]
    assert result.ndcg == pytest.approx(1.0)


def test_grade_maps_labels_back_to_tweet_ids(monkeypatch):
    seen = {}

    def fake_claude(text, system=judge.SYSTEM):
        seen["prompt"] = text
        return 'Sure: {"b1": 2, "b2": 0}'

    monkeypatch.setattr(judge, "claude", fake_claude)
    assert judge.grade("kv cache", {"111": "about kv caches", "222": "about cats"}) == {"111": 2, "222": 0}
    assert "Request: kv cache" in seen["prompt"]


@pytest.mark.parametrize("reply", ["no json", '{"b1": 2}', '{"b1": 2, "b2": 5}'])
def test_a_bad_reply_raises(reply):
    with pytest.raises(ValueError):
        judge.parse(reply, ["b1", "b2"])


def test_pooled_pairs_are_graded_and_a_failed_batch_is_skipped(indexed, tmp_path, monkeypatch):  # noqa: F811
    index_mod.build(indexed)
    monkeypatch.setattr(judge, "BATCH", 1)

    def grader(query, docs):
        if "1002" in docs:
            raise RuntimeError("claude timed out")
        assert all("Post:" in text for text in docs.values())
        return dict.fromkeys(docs, 1)

    path = tmp_path / "j.jsonl"
    q = evaluate.Query("chart")
    ids = evaluate.pool(indexed, q)
    assert "1001" in ids

    graded = evaluate.grade_pairs(indexed, {"chart": ids}, path, log=lambda _: None, grader=grader)
    judged = evaluate.load_judgments(path)
    assert graded == len(ids) - ("1002" in ids)
    assert ("chart", "1002") not in judged
    assert judged[("chart", "1001")] == 1
