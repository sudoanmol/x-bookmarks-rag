"""Relevance grades from a headless Claude Code run.

`claude -p` runs on the owner's Claude subscription, so grading costs no API
money. It starts with no tools, no MCP servers, and no settings, so it reads
only the prompt it is given.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile

MODEL = "claude-sonnet-5-5"
BATCH = 20
TIMEOUT_S = 600

SYSTEM = """\
You grade search results for a personal search engine over one person's X \
(Twitter) bookmarks. Each bookmark is a post, plus what it carries: a quoted \
post, the full text of linked pages and X Articles, photo text, and video \
transcripts.

For the searcher's request, grade every bookmark:
2 = highly relevant: it is directly about what the request asks for, and the \
searcher would want to open it.
1 = somewhat relevant: on the topic but tangential, or it matches only part of \
the request.
0 = not relevant.

Judge what the bookmark is about, not whether it shares words with the \
request. Reply with one JSON object mapping every label to its grade, and \
nothing else. Example: {"b1": 2, "b2": 0}"""

JSON_OBJECT = re.compile(r"\{.*\}", re.S)


def prompt(query: str, items: list[tuple[str, str]]) -> str:
    """`items` holds (label, description) pairs."""
    blocks = "\n\n".join(f"<bookmark label=\"{label}\">\n{text}\n</bookmark>" for label, text in items)
    return f"Request: {query}\n\n{blocks}\n\nGrade every label: " + ", ".join(label for label, _ in items)


def parse(reply: str, labels: list[str]) -> dict[str, int]:
    """Grades by label. Raises when any label is missing or out of range."""
    match = JSON_OBJECT.search(reply)
    if not match:
        raise ValueError(f"No JSON object in the reply: {reply[:200]!r}")
    raw = json.loads(match.group())
    grades = {label: int(raw[label]) for label in labels if label in raw}
    missing = [label for label in labels if label not in grades]
    if missing or any(grade not in (0, 1, 2) for grade in grades.values()):
        raise ValueError(f"Bad grades {raw!r}; missing {missing}")
    return grades


def claude(prompt_text: str, system: str = SYSTEM) -> str:
    """One headless Claude Code turn with nothing but the prompt."""
    with tempfile.TemporaryDirectory() as cwd:
        done = subprocess.run(
            [
                "claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config",
                "--mcp-config", '{"mcpServers":{}}', "--setting-sources", "",
                "--no-session-persistence", "--output-format", "json",
                "--system-prompt", system,
            ],
            input=prompt_text, capture_output=True, text=True, cwd=cwd, timeout=TIMEOUT_S,
        )
    if done.returncode:
        raise RuntimeError(f"claude exited {done.returncode}: {(done.stderr or done.stdout)[-500:]}")
    return json.loads(done.stdout)["result"]


def grade(query: str, docs: dict[str, str]) -> dict[str, int]:
    """Grade one batch: `docs` maps tweet_id to its description."""
    labels = {f"b{i}": tweet_id for i, tweet_id in enumerate(docs, 1)}
    items = [(label, docs[tweet_id]) for label, tweet_id in labels.items()]
    reply = claude(prompt(query, items))
    return {labels[label]: value for label, value in parse(reply, list(labels)).items()}
