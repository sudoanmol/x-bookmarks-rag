"""End-to-end agent eval: real tasks, run by headless Claude Code over the MCP server.

Each task in data/agent_tasks.jsonl is `{"id", "prompt", "query"}`, where
`query` names a query in eval_queries.jsonl. That query's filters and graded
judgments decide whether the bookmarks the answer cites are the right ones. A
cited bookmark no one has graded is graded on the spot and cached, and one
outside the query's filters (saved too early, say) counts as wrong.

The agent gets only the read-only x-bookmarks tools: no sync, no built-ins,
no settings or hooks. `--server-src` runs the server from another source tree,
such as a checkout of an older commit, against this data directory, so two
versions can be compared on the same data.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config, evaluate, judge
from . import search as search_mod

TOOLS = ("search_bookmarks", "get_bookmark", "list_bookmarks", "read_document")
WORKERS = 3
TIMEOUT_S = 900
INSTRUCTION = (
    "\n\nUse the x-bookmarks tools. Cite every bookmark you mention by its x.com URL."
)

STATUS_ID = re.compile(r"/status/(\d{10,25})")
BARE_ID = re.compile(r"(?<![\d/])(\d{15,25})(?!\d)")


@dataclass
class Task:
    id: str
    prompt: str
    query: str


@dataclass
class Outcome:
    task: str
    ok: bool
    answer: str
    tool_calls: dict[str, int]
    # Characters of tool results the agent read: what the tools cost it.
    result_chars: int
    # Input (fresh, cache write, cache read) plus output, over every turn.
    tokens: int
    turns: int
    seconds: float
    cited: list[str]
    # Each tool call: name, input, and the characters it returned.
    trace: list[dict] = field(default_factory=list)
    grades: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    @property
    def relevant(self) -> int:
        return sum(g > 0 for g in self.grades.values())

    @property
    def precision(self) -> float:
        return self.relevant / len(self.cited) if self.cited else 0.0


def load_tasks(path: Path) -> list[Task]:
    return [Task(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mcp_config(server_src: Path | None) -> dict:
    env = {"XBM_DATA_DIR": str(config.DATA_DIR)}
    if server_src:
        env["PYTHONPATH"] = str(server_src / "src")
    return {
        "mcpServers": {
            "x-bookmarks": {
                "command": sys.executable,
                "args": ["-m", "x_bookmarks_rag.mcp_server"],
                "env": env,
            }
        }
    }


def cited_ids(answer: str) -> list[str]:
    """Tweet IDs the answer cites, by URL or bare, in order, without repeats."""
    found = STATUS_ID.findall(answer) + BARE_ID.findall(answer)
    return list(dict.fromkeys(found))


def parse_stream(lines: list[str]) -> dict:
    """Pull tool calls, result sizes, usage, and the answer out of stream-json."""
    calls: Counter[str] = Counter()
    trace: dict[str, dict] = {}
    result_chars = 0
    final: dict = {}
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        content = (event.get("message") or {}).get("content")
        if event.get("type") == "assistant" and isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_use":
                    name = block["name"].rsplit("__", 1)[-1]
                    calls[name] += 1
                    trace[block["id"]] = {"tool": name, "input": block.get("input"), "chars": 0}
        elif event.get("type") == "user" and isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_result":
                    body = block.get("content")
                    if isinstance(body, list):
                        size = sum(len(part.get("text", "")) for part in body)
                    else:
                        size = len(body or "")
                    result_chars += size
                    if block.get("tool_use_id") in trace:
                        trace[block["tool_use_id"]]["chars"] = size
        elif event.get("type") == "result":
            final = event
    tokens = 0
    for usage in (final.get("modelUsage") or {}).values():
        tokens += sum(
            usage.get(key, 0)
            for key in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens")
        )
    return {
        "calls": dict(calls),
        "trace": list(trace.values()),
        "result_chars": result_chars,
        "tokens": tokens,
        "turns": final.get("num_turns", 0),
        "answer": final.get("result") or "",
        "ok": final.get("subtype") == "success" and not final.get("is_error"),
    }


def run_task(task: Task, server_src: Path | None, model: str) -> Outcome:
    allowed = ",".join(f"mcp__x-bookmarks__{name}" for name in TOOLS)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as cwd:
        try:
            done = subprocess.run(
                [
                    "claude", "-p", "--model", model, "--tools", "",
                    "--strict-mcp-config", "--mcp-config", json.dumps(mcp_config(server_src)),
                    "--allowedTools", allowed, "--setting-sources", "",
                    "--no-session-persistence", "--output-format", "stream-json", "--verbose",
                ],
                input=task.prompt + INSTRUCTION, capture_output=True, text=True, cwd=cwd,
                timeout=TIMEOUT_S,
            )
            stdout, error = done.stdout, (done.stderr[-500:] if done.returncode else None)
        except subprocess.TimeoutExpired as exc:
            stdout, error = (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""), "timed out"
    parsed = parse_stream(stdout.splitlines())
    return Outcome(
        task=task.id,
        ok=parsed["ok"] and not error,
        answer=parsed["answer"],
        tool_calls=parsed["calls"],
        result_chars=parsed["result_chars"],
        tokens=parsed["tokens"],
        turns=parsed["turns"],
        seconds=round(time.monotonic() - started, 1),
        cited=cited_ids(parsed["answer"]),
        trace=parsed["trace"],
        error=error,
    )


def grade_citations(
    conn: sqlite3.Connection,
    outcome: Outcome,
    query: evaluate.Query,
    judgments_path: Path,
    grader=judge.grade,
) -> None:
    """Grade each cited bookmark: from the cache, else 0 when it does not exist
    or fails the query's filters, else ask the grader and cache the answer."""
    judgments = evaluate.load_judgments(judgments_path)
    allowed = search_mod.allowed_chunks(conn, **query.filters())
    fresh = []
    for tweet_id in outcome.cited:
        chunk_ids = {
            row["id"]
            for row in conn.execute(
                "SELECT c.id FROM chunks c JOIN bookmarks b USING(tweet_id)"
                " WHERE c.tweet_id = ? AND b.removed_at IS NULL",
                (tweet_id,),
            )
        }
        in_scope = bool(chunk_ids) and (allowed is None or bool(chunk_ids & allowed))
        if not in_scope:
            outcome.grades[tweet_id] = 0
        elif (query.query, tweet_id) in judgments:
            outcome.grades[tweet_id] = judgments[(query.query, tweet_id)]
        else:
            fresh.append(tweet_id)
    for start in range(0, len(fresh), judge.BATCH):
        batch = fresh[start : start + judge.BATCH]
        grades = grader(query.query, {t: evaluate.describe(conn, t, query.query) for t in batch})
        evaluate.append_judgments(judgments_path, query.query, grades)
        outcome.grades.update(grades)


def summarize(outcomes: list[Outcome]) -> dict:
    count = len(outcomes) or 1
    return {
        "tasks": len(outcomes),
        "failed": sum(not o.ok for o in outcomes),
        "tool_calls": sum(sum(o.tool_calls.values()) for o in outcomes) / count,
        "get_bookmark": sum(o.tool_calls.get("get_bookmark", 0) for o in outcomes) / count,
        "tokens": sum(o.tokens for o in outcomes) / count,
        "result_chars": sum(o.result_chars for o in outcomes) / count,
        "seconds": sum(o.seconds for o in outcomes) / count,
        "cited": sum(len(o.cited) for o in outcomes) / count,
        "precision": sum(o.precision for o in outcomes) / count,
        "highly_relevant": sum(sum(g == 2 for g in o.grades.values()) for o in outcomes) / count,
    }


def run(
    conn: sqlite3.Connection,
    tasks: list[Task],
    queries: dict[str, evaluate.Query],
    *,
    runs: int = 1,
    server_src: Path | None = None,
    model: str = judge.MODEL,
    log=print,
) -> list[Outcome]:
    jobs = [task for task in tasks for _ in range(runs)]
    log(f"Running {len(jobs)} agent tasks with {model}, {WORKERS} at a time.")
    with ThreadPoolExecutor(WORKERS) as pool:
        outcomes = list(pool.map(lambda task: run_task(task, server_src, model), jobs))
    judgments_path = config.DATA_DIR / "judgments.jsonl"
    for task, outcome in zip(jobs, outcomes):
        grade_citations(conn, outcome, queries[task.query], judgments_path)
        log(
            f"{task.id:12} calls {sum(outcome.tool_calls.values()):2}  tokens {outcome.tokens:7,}  "
            f"cited {len(outcome.cited):2}  relevant {outcome.relevant:2}"
            + (f"  ERROR {outcome.error}" if outcome.error else "")
        )
    return outcomes


def save(outcomes: list[Outcome], label: str) -> Path:
    folder = config.DATA_DIR / "agent_eval"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}.json"
    path.write_text(
        json.dumps({"label": label, "summary": summarize(outcomes), "outcomes": [asdict(o) for o in outcomes]}, indent=1),
        encoding="utf-8",
    )
    return path


def history() -> list[dict]:
    folder = config.DATA_DIR / "agent_eval"
    out = []
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        data = json.loads(path.read_text(encoding="utf-8"))
        out.append({"file": path.name, "label": data["label"], **data["summary"]})
    return out
