"""The sync pipeline and its settings. Every stage is stubbed."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from x_bookmarks_rag import cli, config, db
from x_bookmarks_rag import sync as sync_mod


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    return path


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Keep the DB, the sync lock, and the sync log out of the real data/."""
    data = tmp_path / "data"
    for name, path in {
        "DATA_DIR": data, "RAW_DIR": data / "raw", "MEDIA_DIR": data / "media",
        "DB_PATH": data / "bookmarks.db", "SYNC_LOG": data / "sync.log", "SYNC_LOCK": data / "sync.lock",
    }.items():
        monkeypatch.setattr(config, name, path)
    return data


@pytest.fixture
def stages(monkeypatch, settings_file, data_dir):
    calls = []

    def stub(name):
        def run(*args, **kwargs):
            calls.append((name, kwargs))
        return run

    for name in ("capture", "extract", "caption", "transcribe", "translate", "index"):
        monkeypatch.setattr(cli, f"_{name}", stub(name))
    # The backup step talks to restic; keep it out of the suite.
    monkeypatch.setattr(cli, "_backup", lambda: None)
    return calls


def test_a_missing_settings_file_indexes_everything(settings_file):
    assert config.settings() == config.Settings()


def test_settings_reject_an_unknown_source(settings_file):
    settings_file.write_text('exclude = ["vidoes"]\n')
    with pytest.raises(ValueError, match="vidoes"):
        config.settings()


def test_sync_runs_every_stage_in_order(stages):
    result = CliRunner().invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert [name for name, _ in stages] == [
        "capture", "extract", "caption", "transcribe", "translate", "index"
    ]


def test_config_and_flags_both_exclude(stages, settings_file):
    settings_file.write_text('exclude = ["video"]\n')
    result = CliRunner().invoke(cli.app, ["sync", "--no-images", "--no-translate"])
    assert result.exit_code == 0, result.output
    assert [name for name, _ in stages] == ["capture", "extract", "index"]
    assert stages[-1][1] == {"exclude": frozenset({"video", "image"}), "translated": False}


def test_a_failed_stage_does_not_stop_the_index(stages, monkeypatch):
    def boom():
        raise RuntimeError("modal is not logged in")

    monkeypatch.setattr(cli, "_caption", boom)
    result = CliRunner().invoke(cli.app, ["sync"])
    assert result.exit_code == 1
    assert "caption failed" in result.output
    assert [name for name, _ in stages][-1] == "index"


def test_a_backup_failure_does_not_fail_the_sync(stages, monkeypatch):
    def boom():
        raise RuntimeError("restic cannot reach the bucket")

    monkeypatch.setattr(cli, "_backup", boom)
    result = CliRunner().invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert "backup failed" in result.output


def test_a_failed_sync_does_not_back_up(stages, monkeypatch):
    ran = []

    def boom():
        raise RuntimeError("no GPU")

    monkeypatch.setattr(cli, "_caption", boom)
    monkeypatch.setattr(cli, "_backup", lambda: ran.append(True))
    CliRunner().invoke(cli.app, ["sync"])
    assert ran == []


def test_the_schedule_is_a_daily_job_that_alerts_on_failure(tmp_path):
    import plistlib

    from x_bookmarks_rag import cli

    job = plistlib.loads(cli.launchd_plist("/bin/xbm", tmp_path / "sync log", 3, "/opt/homebrew/bin:/usr/bin"))

    assert job["StartCalendarInterval"] == {"Hour": 3, "Minute": 0}
    command = job["ProgramArguments"][2]
    assert command.startswith("/bin/xbm sync >> ")
    assert "|| osascript" in command
    assert job["EnvironmentVariables"]["PATH"] == "/opt/homebrew/bin:/usr/bin"


def test_sync_records_how_the_run_ended(stages, monkeypatch):
    def boom():
        raise RuntimeError("no GPU")

    monkeypatch.setattr(cli, "_transcribe", boom)
    CliRunner().invoke(cli.app, ["sync"])
    conn = db.connect()
    assert sync_mod.outcome(conn, sync_mod.running()) == "failed"
    assert db.get_state(conn, "sync_failed") == "transcribe"
    assert db.get_state(conn, "sync_stage") == ""


def test_a_run_that_dies_reads_as_interrupted(data_dir):
    sync_mod.record(sync_started_at="2026-11-20T10:00:00+00:00", sync_stage="extract")
    assert sync_mod.outcome(db.connect(), is_running=False) == "interrupted"


def test_only_one_sync_runs_at_a_time(stages):
    with sync_mod.lock():
        assert sync_mod.running()
        assert sync_mod.start() is False
        result = CliRunner().invoke(cli.app, ["sync"])
    assert result.exit_code == 1
    assert "already running" in result.output
    assert stages == []
    assert not sync_mod.running()


def test_sync_walks_everything_a_week_after_the_last_full_walk(stages, monkeypatch):
    walks = []
    monkeypatch.setattr(cli, "_capture", lambda full, max_pages, headed: walks.append(full))
    conn = db.connect()

    CliRunner().invoke(cli.app, ["sync"])  # never walked in full
    db.set_state(conn, "last_full_at", db.now_iso())
    conn.commit()
    CliRunner().invoke(cli.app, ["sync"])
    db.set_state(conn, "last_full_at", "2026-01-01T00:00:00+00:00")
    conn.commit()
    CliRunner().invoke(cli.app, ["sync"])
    assert walks == [True, False, True]


@pytest.mark.parametrize(("stop", "marked"), [("end_of_list", 1), ("max_pages", 0), ("unknown", 0)])
def test_only_a_finished_full_walk_marks_removals(data_dir, monkeypatch, tmp_path, stop, marked):
    from x_bookmarks_rag import capture as capture_mod, normalize as normalize_mod, session

    calls = []
    monkeypatch.setattr(session, "session_exists", lambda: True)
    monkeypatch.setattr(
        capture_mod, "capture",
        lambda **kw: capture_mod.CaptureResult("r", tmp_path, pages=1, max_sort_index=9, stop_reason=stop),
    )
    monkeypatch.setattr(normalize_mod, "normalize", lambda paths: normalize_mod.NormalizeResult(seen_ids={"1"}))
    monkeypatch.setattr(db, "mark_removed", lambda conn, seen: calls.append(seen) or 0)

    cli._capture(full=True, max_pages=0, headed=False)
    assert len(calls) == marked
    assert (db.get_state(db.connect(), "last_full_at") is not None) == bool(marked)
