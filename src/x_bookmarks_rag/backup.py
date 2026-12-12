"""Back up what cannot be rebuilt, with whatever backup tool the user names.

`backup` in config.toml is a command, such as
`["restic", "-r", "/Volumes/Backup/xbm", "backup"]`. After a successful sync
this module makes a consistent copy of the live database, because a plain copy
of a WAL SQLite file can be torn, then runs the command with the paths to save
added to the end. With no command set, nothing is backed up.

What is saved: the database (captions, transcripts, and translations cost
compute to redo), `data/raw` (X stops returning a bookmark once it is removed,
so its raw page is the only copy), and the eval sets in `EVALS`: hand-written
queries, and graded judgments that cost model calls to redo.
The database holds the embeddings too, so a restore needs no reindex.

`xbm restore <folder>` puts a backup back: restore it with the backup tool
into a folder first, such as `restic restore latest --target <folder>`.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path

from . import config

# A stable staging path keeps the snapshot's tree the same on every run.
STAGE = Path.home() / ".cache" / "x-bookmarks" / "bookmarks.db"

# Eval sets and results in data/, saved and restored as they are.
EVALS = ("eval.tsv", "eval_queries.jsonl", "judgments.jsonl", "agent_tasks.jsonl", "agent_eval")


def paths() -> list[Path]:
    """What a backup saves, once the database is staged."""
    found = [STAGE, config.RAW_DIR, *(config.DATA_DIR / name for name in EVALS)]
    return [path for path in found if path.exists()]


def check(command: tuple[str, ...]) -> str:
    """"ready", or why the backup cannot run. Shown by `xbm status`."""
    if not command:
        return "off: optional, set `backup` in config.toml"
    if not shutil.which(command[0]):
        return f"missing: {command[0]} is not installed or not on PATH"
    return "ready"


def run(command: tuple[str, ...]) -> str:
    """Stage the database and run `command` over it. Returns the command's last line of output."""
    problem = check(command)
    if problem != "ready":
        raise RuntimeError(problem)

    STAGE.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(config.DB_PATH, timeout=30)
    target = sqlite3.connect(STAGE)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()

    done = subprocess.run(
        [*command, *(str(path) for path in paths())], capture_output=True, text=True
    )
    if done.returncode:
        error = done.stderr.strip().splitlines()
        raise RuntimeError(error[-1] if error else f"{command[0]} exited {done.returncode}")
    lines = done.stdout.strip().splitlines()
    return lines[-1] if lines else "done"


def restore(source: Path, *, replace: bool = False) -> Path | None:
    """Install a restored backup as `data/`.

    `source` is a folder a backup tool restored into. restic keeps absolute
    paths, so the files sit deep inside it; they are found by name. Today's
    data is never deleted: with `replace` it moves to `data/replaced-<time>/`,
    which is returned. Without it, an existing database stops the restore.
    """
    db = _only(source, "bookmarks.db", lambda p: p.is_file())
    # The data folder is wherever its raw pages are, whatever it is called:
    # `data/` beside the code before 2026-12-11, `~/.local/share/x-bookmarks` after.
    raw = _only(source, "raw", lambda p: p.is_dir() and any(p.glob("*/page-*.json")))
    evals = [raw.parent / name for name in EVALS if (raw.parent / name).exists()]

    check = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        if check.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError(f"{db} is damaged")
    finally:
        check.close()

    current = [
        path
        for path in (
            config.DB_PATH,
            config.DB_PATH.with_name(config.DB_PATH.name + "-wal"),
            config.DB_PATH.with_name(config.DB_PATH.name + "-shm"),
            config.RAW_DIR,
            *(config.DATA_DIR / name for name in EVALS),
        )
        if path.exists()
    ]
    aside = None
    if config.DB_PATH.exists():
        if not replace:
            raise RuntimeError(f"{config.DB_PATH} exists. Pass --replace to move today's data aside first.")
        aside = config.DATA_DIR / f"replaced-{datetime.now():%Y%m%dT%H%M%S}"
        aside.mkdir(parents=True)
        for path in current:
            path.rename(aside / path.name)

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(db, config.DB_PATH)
    shutil.copytree(raw, config.RAW_DIR, dirs_exist_ok=True)
    for path in evals:
        if path.is_dir():
            shutil.copytree(path, config.DATA_DIR / path.name, dirs_exist_ok=True)
        else:
            shutil.copy2(path, config.DATA_DIR / path.name)
    return aside


def _only(source: Path, name: str, keep) -> Path:
    found = [path for path in source.rglob(name) if keep(path)]
    if len(found) != 1:
        raise RuntimeError(f"expected one {name} in {source}, found {len(found)}")
    return found[0]
