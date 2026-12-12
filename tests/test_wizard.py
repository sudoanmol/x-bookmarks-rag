"""`xbm setup`. Every install, download, login, and agent CLI is stubbed."""

from __future__ import annotations

import subprocess

import pytest
from typer.testing import CliRunner

from x_bookmarks_rag import cli, config, session, wizard

from .test_cli import data_dir, settings_file, stages  # noqa: F401  (fixtures)


def answers(exclude=(), translate=True, agents=(), schedule=False) -> wizard.Answers:
    return wizard.Answers(frozenset(exclude), translate, tuple(agents), schedule)


def test_saving_choices_keeps_the_backup_command_and_comments(settings_file):
    settings_file.write_text('# mine\nbackup = ["restic", "backup"]\nexclude = ["video"]\n')
    wizard.save_settings(answers(exclude={"quote", "image"}, translate=False))
    text = settings_file.read_text()
    assert "# mine" in text
    saved = config.settings()
    assert saved.exclude == {"quote", "image"}
    assert saved.translate is False
    assert saved.backup == ("restic", "backup")


def test_models_follow_what_is_indexed():
    names = lambda a: [m.name for m in wizard.models_needed(a)]  # noqa: E731
    assert names(answers()) == ["embeddinggemma", "gemma4:e4b", wizard.WHISPER.name]
    assert names(answers(exclude={"image", "video"}, translate=False)) == ["embeddinggemma"]
    # Translation alone still needs gemma4.
    assert names(answers(exclude={"image", "video"})) == ["embeddinggemma", "gemma4:e4b"]


def test_defaults_keep_the_saved_choices_and_pick_installed_agents(settings_file, monkeypatch, capsys):
    settings_file.write_text('exclude = ["video"]\ntranslate = false\n')
    monkeypatch.setattr(wizard.shutil, "which", lambda name: name if name in {"codex", "pi"} else None)
    got = wizard.ask(wizard.Console(), assume_yes=True)
    assert got.exclude == {"video"}
    assert got.translate is False
    assert [a.key for a in got.agents] == ["codex", "pi"]
    assert got.schedule is True


def test_claude_code_replaces_an_existing_entry(monkeypatch):
    ran = []
    monkeypatch.setattr(wizard.subprocess, "run", lambda cmd, **kw: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    claude = next(a for a in wizard.AGENTS if a.key == "claude")
    assert wizard.connect_agent(claude) is None
    assert [cmd[:3] for cmd in ran] == [["claude", "mcp", "remove"], ["claude", "mcp", "add"]]
    assert ran[1][-1].endswith("/xbm-mcp")


def test_a_failed_agent_reports_its_last_line(monkeypatch):
    monkeypatch.setattr(
        wizard.subprocess, "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "loading\nconfig is not valid JSON\n"),
    )
    codex = next(a for a in wizard.AGENTS if a.key == "codex")
    assert wizard.connect_agent(codex) == "config is not valid JSON"


def test_not_enough_disk_stops_before_downloading(monkeypatch):
    monkeypatch.setattr(wizard.shutil, "disk_usage", lambda _: type("U", (), {"free": 8e9})())
    with pytest.raises(wizard.SetupFailed, match="9.5 GB"):
        wizard.check_disk([wizard.GEMMA])


@pytest.fixture
def machine(monkeypatch, stages):  # noqa: F811
    """A Mac where everything is installed and signed in, recording what setup does."""
    done = []
    monkeypatch.setattr(wizard, "check_platform", lambda: None)
    monkeypatch.setattr(wizard, "start_ollama", lambda console: None)
    monkeypatch.setattr(wizard, "missing_models", lambda models: [m for m in models if m is wizard.GEMMA])
    monkeypatch.setattr(wizard, "check_disk", lambda models: None)
    monkeypatch.setattr(wizard, "pull", lambda console, m: done.append(("pull", m.name)))
    monkeypatch.setattr(wizard, "install_browser", lambda console: None)
    monkeypatch.setattr(wizard, "connect_agent", lambda a: done.append(("agent", a.key)))
    monkeypatch.setattr(wizard, "install_schedule", lambda plist: done.append(("schedule",)))
    monkeypatch.setattr(wizard.shutil, "which", lambda name: name if name in {"claude", "ffprobe"} else None)
    monkeypatch.setattr(session, "session_exists", lambda: True)
    return done


def test_setup_installs_connects_schedules_and_indexes_early(machine, stages):  # noqa: F811
    result = CliRunner().invoke(cli.app, ["setup", "--yes"])
    assert result.exit_code == 0, result.output
    assert machine == [("pull", "gemma4:e4b"), ("agent", "claude"), ("schedule",)]
    assert [name for name, _ in stages] == [
        "capture", "index", "replies", "extract", "caption", "transcribe", "translate", "index"
    ]
    assert "Done." in result.output


def test_setup_stops_with_the_fix_when_a_step_cannot_go_on(machine, monkeypatch, stages):  # noqa: F811
    def no_space(models):
        raise wizard.SetupFailed("The models need 9.5 GB")

    monkeypatch.setattr(wizard, "check_disk", no_space)
    result = CliRunner().invoke(cli.app, ["setup", "--yes"])
    assert result.exit_code == 1
    assert "The models need 9.5 GB" in result.output
    assert stages == []
