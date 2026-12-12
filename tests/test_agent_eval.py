"""Agent eval plumbing: stream parsing, citations, and their grades. No agent runs."""

from __future__ import annotations

import json
from pathlib import Path

from x_bookmarks_rag import agent_eval, evaluate
from x_bookmarks_rag import index as index_mod

from .test_index import indexed  # noqa: F401  (pytest fixture)


def test_citations_come_from_urls_and_bare_ids_once_each():
    answer = (
        "See https://x.com/alice/status/1234567890123456789 and "
        "https://x.com/bob/status/2234567890123456789?s=20, again 1234567890123456789. "
        "Not a year 2026 or a count 123456."
    )
    assert agent_eval.cited_ids(answer) == ["1234567890123456789", "2234567890123456789"]


def test_the_stream_gives_calls_sizes_tokens_and_the_answer():
    lines = [
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "mcp__x-bookmarks__search_bookmarks", "input": {"query": "q"}},
        ]}}),
        json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "x" * 40}]},
        ]}}),
        "not json",
        json.dumps({
            "type": "result", "subtype": "success", "is_error": False, "num_turns": 2, "result": "done",
            "modelUsage": {"m": {"inputTokens": 5, "outputTokens": 7, "cacheReadInputTokens": 100, "cacheCreationInputTokens": 10}},
        }),
    ]
    parsed = agent_eval.parse_stream(lines)
    assert parsed["calls"] == {"search_bookmarks": 1}
    assert parsed["result_chars"] == 40
    assert parsed["trace"] == [{"tool": "search_bookmarks", "input": {"query": "q"}, "chars": 40}]
    assert parsed["tokens"] == 122
    assert parsed["answer"] == "done" and parsed["ok"]


def test_the_server_runs_from_another_tree_only_when_asked():
    env = agent_eval.mcp_config(None)["mcpServers"]["x-bookmarks"]["env"]
    assert "PYTHONPATH" not in env and env["XBM_DATA_DIR"]
    other = agent_eval.mcp_config(Path("/old"))["mcpServers"]["x-bookmarks"]["env"]
    assert other["PYTHONPATH"] == "/old/src"


def _outcome(*cited):
    return agent_eval.Outcome(
        task="t", ok=True, answer="", tool_calls={}, result_chars=0, tokens=0, turns=1, seconds=0,
        cited=list(cited),
    )


def test_citations_are_graded_from_cache_filters_and_the_grader(indexed, tmp_path):  # noqa: F811
    index_mod.build(indexed)
    path = tmp_path / "j.jsonl"
    evaluate.append_judgments(path, "chart", {"1001": 2})
    asked = []

    def grader(query, docs):
        asked.extend(docs)
        return dict.fromkeys(docs, 1)

    # 1002 is @bob's, outside the author filter: wrong without asking anyone.
    scoped = _outcome("1001", "1002", "999")
    agent_eval.grade_citations(indexed, scoped, evaluate.Query("chart", author="alice"), path, grader)
    assert scoped.grades == {"1001": 2, "1002": 0, "999": 0}
    assert asked == []
    assert scoped.precision == 1 / 3

    open_ = _outcome("1002")
    agent_eval.grade_citations(indexed, open_, evaluate.Query("chart"), path, grader)
    assert asked == ["1002"]
    assert evaluate.load_judgments(path)[("chart", "1002")] == 1
