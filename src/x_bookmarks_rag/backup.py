"""Back up `data/` to the encrypted restic repo in R2 after a sync.

`~/.local/bin/backup` is a restic wrapper: given arguments, it runs that
restic command against the repo. This module makes a consistent copy of the
live database first, because a plain copy of a WAL SQLite file can be torn,
then commits the copy plus the rest of `data/` as one snapshot.

Nothing is pruned or forgotten. Credentials stay inside the wrapper.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from . import config

# launchd starts sync with a bare PATH, so find the wrapper by its full path.
BACKUP = Path.home() / ".local" / "bin" / "backup"
TAG = "x-bookmarks"
# A stable staging path keeps the snapshot's tree the same on every run.
STAGE = Path.home() / ".cache" / "x-bookmarks" / "bookmarks.db"
# restic exit 3: some files changed or vanished mid-read; the snapshot is saved.
PARTIAL = 3


def run() -> str:
    """Back up `data/`. Returns restic's summary line, such as "snapshot 1a2b3c saved"."""
    if not BACKUP.exists():
        raise RuntimeError(f"{BACKUP} is missing")

    STAGE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["sqlite3", "-cmd", ".timeout 30000", str(config.DB_PATH), f".backup '{STAGE}'"],
        check=True,
        capture_output=True,
        text=True,
    )

    done = subprocess.run(
        [
            str(BACKUP),
            "backup",
            "--tag",
            TAG,
            str(STAGE),
            str(config.MEDIA_DIR),
            str(config.RAW_DIR),
            str(config.DATA_DIR / "eval.tsv"),
        ],
        capture_output=True,
        text=True,
    )
    if done.returncode not in (0, PARTIAL):
        error = done.stderr.strip().splitlines()
        raise RuntimeError(error[-1] if error else f"restic exited {done.returncode}")
    lines = done.stdout.strip().splitlines()
    return lines[-1] if lines else "snapshot saved"
