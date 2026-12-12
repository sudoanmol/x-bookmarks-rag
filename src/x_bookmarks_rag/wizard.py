"""`xbm setup`: everything between `uv tool install` and a searchable index.

It asks what to index and which agents to connect, then installs what those
answers need (Ollama and its models, Whisper, ffmpeg, a browser), signs in to
X, registers the MCP server, schedules a daily sync, and runs the first one.
Every step checks before it acts, so running it again repairs or changes a
setup without redoing the rest.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
import questionary
import tomlkit
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

from . import config, sync as sync_mod

OLLAMA_URL = "http://127.0.0.1:11434"
MCP_NAME = "x-bookmarks"
PLIST = Path.home() / "Library" / "LaunchAgents" / "com.x-bookmarks.sync.plist"


@dataclass(frozen=True)
class Source:
    key: str  # a config.EXCLUDABLE source, or "translate"
    title: str
    detail: str


# Each line fits an 80-column terminal next to questionary's checkbox.
SOURCES = (
    Source("link", "Linked pages", "full text of the pages bookmarks link to"),
    Source("article", "X Articles", "long-form posts written on X"),
    Source("image", "Photos", "descriptions and text in images (gemma4, 9.5 GB)"),
    Source("video", "Videos", "transcripts of speech (Whisper 1.6 GB, ffmpeg)"),
    Source("quote", "Quoted posts", "the post a bookmark quotes"),
    Source("reply_to", "Replied-to posts", "the post a saved reply answers, fetched without login"),
    Source("translate", "Translation", "foreign text indexed in English (gemma4)"),
)


@dataclass(frozen=True)
class Model:
    name: str
    gigabytes: float


EMBEDDING = Model("embeddinggemma", 0.6)
GEMMA = Model("gemma4:e4b", 9.5)
WHISPER = Model("mlx-community/whisper-large-v3-turbo", 1.6)


@dataclass(frozen=True)
class Agent:
    key: str
    title: str
    binary: str
    # Each agent's own CLI writes its config. Only Claude Code refuses to
    # overwrite an entry, so it removes the old one first.
    commands: Callable[[str], list[list[str]]]


AGENTS = (
    Agent("claude", "Claude Code", "claude", lambda mcp: [
        ["claude", "mcp", "remove", MCP_NAME, "--scope", "user"],
        ["claude", "mcp", "add", "--scope", "user", MCP_NAME, "--", mcp],
    ]),
    Agent("codex", "Codex", "codex", lambda mcp: [["codex", "mcp", "add", MCP_NAME, "--", mcp]]),
    Agent("pi", "pi", "pi", lambda mcp: [["pi", "mcp", "add", MCP_NAME, "--", mcp]]),
    Agent("opencode", "OpenCode", "opencode", lambda mcp: [
        ["opencode", "mcp", "add", "--global", MCP_NAME, "--", mcp],
    ]),
)


class SetupFailed(RuntimeError):
    """A step that cannot go on. The message says what the user must do."""


@dataclass(frozen=True)
class Answers:
    exclude: frozenset[str]
    translate: bool
    agents: tuple[Agent, ...]
    schedule: bool


# --- Questions ----------------------------------------------------------------


def ask(console: Console, assume_yes: bool) -> Answers:
    """Ask what to index, which agents to connect, and whether to sync daily.

    With `assume_yes` (or no terminal to ask on) every default is taken: the
    current config.toml, every installed agent, and a daily sync.
    """
    saved = config.settings()
    included = {s.key for s in SOURCES if s.key not in saved.exclude}
    if not saved.translate:
        included.discard("translate")
    installed = [a for a in AGENTS if shutil.which(a.binary)]

    if assume_yes:
        chosen, agents, schedule = included, installed, True
    else:
        chosen = _answer(questionary.checkbox(
            "Posts are always searchable. What else should be?",
            choices=[
                questionary.Choice(f"{s.title}: {s.detail}", value=s.key, checked=s.key in included)
                for s in SOURCES
            ],
        ))
        agents = _answer(questionary.checkbox(
            "Which coding agents should get the bookmark tools?",
            choices=[
                questionary.Choice(
                    a.title, value=a, checked=a in installed,
                    disabled=None if a in installed else "not installed",
                )
                for a in AGENTS
            ],
        ))
        schedule = _answer(questionary.confirm("Sync new bookmarks every day at 3 am?", default=True))

    answers = Answers(
        exclude=frozenset(s.key for s in SOURCES if s.key != "translate" and s.key not in chosen),
        translate="translate" in chosen,
        agents=tuple(agents),
        schedule=schedule,
    )
    if assume_yes:
        searchable = ["Posts", *(s.title for s in SOURCES if s.key in chosen)]
        console.print(f"Indexing: {', '.join(searchable)}.")
        console.print(f"Connecting {', '.join(a.title for a in answers.agents) or 'no agents'}.")
    return answers


def _answer(question: questionary.Question):
    reply = question.ask()  # None means Ctrl-C
    if reply is None:
        raise KeyboardInterrupt
    return reply


def save_settings(answers: Answers) -> None:
    """Write the choices to config.toml, keeping every other key and comment."""
    path = config.SETTINGS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = tomlkit.parse(path.read_text(encoding="utf-8")) if path.exists() else tomlkit.document()
    doc["exclude"] = sorted(answers.exclude)
    doc["translate"] = answers.translate
    path.write_text(tomlkit.dumps(doc), encoding="utf-8")


# --- What the answers need ----------------------------------------------------


def models_needed(answers: Answers) -> list[Model]:
    models = [EMBEDDING]
    if "image" not in answers.exclude or answers.translate:
        models.append(GEMMA)
    if "video" not in answers.exclude:
        models.append(WHISPER)
    return models


def check_platform() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SetupFailed("xbm needs an Apple Silicon Mac: transcripts run on MLX.")


def brew(console: Console, formula: str) -> None:
    if not shutil.which("brew"):
        raise SetupFailed(f"Install Homebrew from https://brew.sh, then run `xbm setup` again. It installs {formula}.")
    console.log(f"brew install {formula}")
    subprocess.run(["brew", "install", formula], check=True)


def ollama_running() -> bool:
    try:
        return httpx.get(f"{OLLAMA_URL}/api/version", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def start_ollama(console: Console) -> None:
    """Install Ollama if it is missing, and start it if it is not running."""
    if ollama_running():
        return
    app = Path("/Applications/Ollama.app")
    if not app.exists() and not shutil.which("ollama"):
        brew(console, "ollama")
    console.log("Starting Ollama.")
    if app.exists():
        subprocess.run(["open", "-a", str(app)], check=True)
    else:
        # A Homebrew service starts again at login, as the app would.
        subprocess.run(["brew", "services", "start", "ollama"], check=True)
    deadline = time.monotonic() + 30
    while not ollama_running():
        if time.monotonic() > deadline:
            raise SetupFailed("Ollama did not start within 30 seconds. Start it, then run `xbm setup` again.")
        time.sleep(1)


def installed_ollama_models() -> set[str]:
    tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json()["models"]
    # Ollama names a pull of `embeddinggemma` as `embeddinggemma:latest`.
    return {m["name"] for m in tags} | {m["name"].removesuffix(":latest") for m in tags}


def whisper_downloaded() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(WHISPER.name, "config.json"), str)


def missing_models(models: list[Model]) -> list[Model]:
    have = installed_ollama_models()
    return [
        m for m in models
        if (m is WHISPER and not whisper_downloaded()) or (m is not WHISPER and m.name not in have)
    ]


def check_disk(models: list[Model]) -> None:
    need = sum(m.gigabytes for m in models)
    free = shutil.disk_usage(Path.home()).free / 1e9
    # Leave room for the bookmarks themselves and the OS.
    if need + 5 > free:
        raise SetupFailed(
            f"The models need {need:.1f} GB and the disk has {free:.1f} GB free. "
            "Free some space, or leave photos, videos, and translation out."
        )


def pull(console: Console, model: Model) -> None:
    """Download one model, with a progress bar."""
    if model is WHISPER:
        from huggingface_hub import snapshot_download

        console.log(f"Downloading Whisper ({model.gigabytes} GB).")
        snapshot_download(model.name)
        return

    import ollama

    columns = (TextColumn("{task.description}"), BarColumn(), DownloadColumn(), TransferSpeedColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task(model.name, total=None)
        # Ollama reports each layer on its own, so sum them for one bar.
        totals: dict[str, int] = {}
        done: dict[str, int] = {}
        for event in ollama.pull(model.name, stream=True):
            if event.digest and event.total:
                totals[event.digest] = event.total
                done[event.digest] = event.completed or 0
                progress.update(task, total=sum(totals.values()), completed=sum(done.values()))
            progress.update(task, description=f"{model.name}: {event.status}")
        # A layer already on disk never reports its last bytes.
        progress.update(task, completed=sum(totals.values()))


def install_browser(console: Console) -> None:
    """The browser capture and extract run. A Playwright upgrade wants a new build."""
    if sync_mod._browser() == "ready":
        return
    console.log("Installing the Chromium build Playwright uses.")
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)


# --- Agents and the daily sync ------------------------------------------------


def mcp_command() -> str:
    """The absolute path, so agents started without the user's PATH still find it."""
    return str(Path(sys.executable).with_name("xbm-mcp"))


def connect_agent(agent: Agent) -> str | None:
    """Register the MCP server with one agent. None, or what went wrong."""
    *prepare, add = agent.commands(mcp_command())
    for command in prepare:
        subprocess.run(command, capture_output=True)  # nothing to remove is fine
    done = subprocess.run(add, capture_output=True, text=True)
    if not done.returncode:
        return None
    lines = (done.stderr or done.stdout).strip().splitlines()
    return lines[-1] if lines else f"exit {done.returncode}"


def install_schedule(plist: bytes) -> None:
    """Load the daily launchd job, replacing an older one."""
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", f"{domain}/com.x-bookmarks.sync"], capture_output=True)
    PLIST.write_bytes(plist)
    subprocess.run(["launchctl", "bootstrap", domain, str(PLIST)], check=True, capture_output=True)
