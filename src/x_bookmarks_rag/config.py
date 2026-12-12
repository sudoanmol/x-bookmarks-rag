"""Paths, URLs, and environment configuration."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

# The session file holds a live X login. It stays outside the repository so a
# stray `git add -f` can never commit it.
CONFIG_DIR = Path(
    os.environ.get("XBM_CONFIG_DIR", Path.home() / ".config" / "x-bookmarks")
)
STATE_PATH = CONFIG_DIR / "state.json"
SETTINGS_PATH = CONFIG_DIR / "config.toml"

# Chunk sources a user can leave out of the index. Posts always stay.
EXCLUDABLE = ("article", "link", "image", "video", "quote", "reply_to")

# Data lives outside the install, so `uv tool install` can replace the code
# without touching it.
DATA_DIR = Path(
    os.environ.get("XBM_DATA_DIR", Path.home() / ".local" / "share" / "x-bookmarks")
)
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "bookmarks.db"
SYNC_LOG = DATA_DIR / "sync.log"
SYNC_LOCK = DATA_DIR / "sync.lock"

BOOKMARKS_URL = "https://x.com/i/bookmarks"
LOGIN_URL = "https://x.com/login"

# Pacing for the capture scroll loop, in milliseconds.
SCROLL_DELAY_MIN_MS = 800
SCROLL_DELAY_MAX_MS = 2000
RESPONSE_TIMEOUT_MS = 20_000


def ensure_dirs() -> None:
    """Create the data and config directories with safe permissions."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.chmod(0o700)
    for directory in (DATA_DIR, RAW_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    exclude: frozenset[str] = frozenset()
    translate: bool = True
    # The backup command, run after a good sync with the paths to save added.
    # Empty means no backup.
    backup: tuple[str, ...] = ()


def settings() -> Settings:
    """Read config.toml. A missing file means index everything."""
    if not SETTINGS_PATH.exists():
        return Settings()
    raw = tomllib.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    exclude = frozenset(raw.get("exclude", []))
    unknown = exclude - set(EXCLUDABLE)
    if unknown:
        raise ValueError(
            f"{SETTINGS_PATH}: unknown exclude {sorted(unknown)}. Choose from {list(EXCLUDABLE)}."
        )
    backup = raw.get("backup", [])
    if not isinstance(backup, list) or not all(isinstance(part, str) for part in backup):
        raise ValueError(
            f'{SETTINGS_PATH}: backup must be a list of strings, such as ["restic", "-r", "/path/to/repo", "backup"].'
        )
    return Settings(
        exclude=exclude,
        translate=bool(raw.get("translate", True)),
        backup=tuple(os.path.expanduser(part) for part in backup),
    )
