"""The sync pipeline and its settings. Every stage is stubbed."""

from __future__ import annotations

from pathlib import Path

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
        "DATA_DIR": data, "RAW_DIR": data / "raw",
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

    for name in ("replies", "extract", "caption", "transcribe", "translate", "index"):
        monkeypatch.setattr(cli, f"_{name}", stub(name))

    def capture(full, max_pages, headed):
        """A capture that works: a full walk reaches the end."""
        calls.append(("capture", {}))
        return full

    monkeypatch.setattr(cli, "_capture", capture)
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
        "capture", "replies", "extract", "caption", "transcribe", "translate", "index"
    ]


def test_config_and_flags_both_exclude(stages, settings_file):
    settings_file.write_text('exclude = ["video"]\n')
    result = CliRunner().invoke(cli.app, ["sync", "--no-images", "--no-replies", "--no-translate"])
    assert result.exit_code == 0, result.output
    assert [name for name, _ in stages] == ["capture", "extract", "index"]
    assert stages[-1][1] == {"exclude": frozenset({"video", "image", "reply_to"}), "translated": False}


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


def test_a_failed_stage_still_backs_up(stages, monkeypatch):
    ran = []

    def boom():
        raise RuntimeError("no GPU")

    monkeypatch.setattr(cli, "_caption", boom)
    monkeypatch.setattr(cli, "_backup", lambda: ran.append(True))
    result = CliRunner().invoke(cli.app, ["sync"])
    assert result.exit_code == 1
    assert ran == [True]


REAL_CAPTURE = cli._capture
RETRYING = ("replies", "extract", "caption", "transcribe")


def test_the_weekly_full_walk_retries_every_stage(stages):
    # A fresh data folder has never walked in full, so the walk is due.
    result = CliRunner().invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert {name: kwargs.get("retry") for name, kwargs in stages if name in RETRYING} == dict.fromkeys(RETRYING, True)


def test_an_ordinary_sync_leaves_failures_alone(stages):
    conn = db.connect()
    db.set_state(conn, "last_full_at", db.now_iso())
    conn.close()
    result = CliRunner().invoke(cli.app, ["sync"])
    assert result.exit_code == 0, result.output
    assert {name: kwargs.get("retry") for name, kwargs in stages if name in RETRYING} == dict.fromkeys(RETRYING, False)


@pytest.mark.parametrize("ending", ["expired", "no_pages", "max_pages", "stalled", "unknown", "too_many_removals"])
def test_a_full_walk_that_does_not_finish_retries_nothing(stages, monkeypatch, tmp_path, ending):
    """An unfinished walk is due again on the next sync, so retrying after it
    would refetch every failed item daily instead of weekly."""
    from x_bookmarks_rag import capture as capture_mod, normalize as normalize_mod, session

    def walk(**kwargs):
        if ending == "expired":
            raise session.SessionExpired("log in again")
        stop = "end_of_list" if ending == "too_many_removals" else ending
        return capture_mod.CaptureResult("r", tmp_path, pages=ending != "no_pages", stop_reason=stop)

    monkeypatch.setattr(cli, "_capture", REAL_CAPTURE)
    monkeypatch.setattr(session, "session_exists", lambda: True)
    monkeypatch.setattr(capture_mod, "capture", walk)
    monkeypatch.setattr(normalize_mod, "normalize", lambda paths: normalize_mod.NormalizeResult(seen_ids={"1"}))
    monkeypatch.setattr(db, "missing_from", lambda conn, seen: ["2"] * 60)
    monkeypatch.setattr(db, "live_count", lambda conn: 1000)

    for _ in range(2):
        stages.clear()
        CliRunner().invoke(cli.app, ["sync"])
        assert {name: kwargs.get("retry") for name, kwargs in stages if name in RETRYING} == dict.fromkeys(RETRYING, False)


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
    monkeypatch.setattr(cli, "_capture", lambda full, max_pages, headed: walks.append(full) or full)
    conn = db.connect()

    CliRunner().invoke(cli.app, ["sync"])  # never walked in full
    db.set_state(conn, "last_full_at", db.now_iso())
    conn.commit()
    CliRunner().invoke(cli.app, ["sync"])
    db.set_state(conn, "last_full_at", "2026-01-01T00:00:00+00:00")
    conn.commit()
    CliRunner().invoke(cli.app, ["sync"])
    assert walks == [True, False, True]


@pytest.mark.parametrize(
    ("stop", "marked"), [("end_of_list", 1), ("max_pages", 0), ("stalled", 0), ("unknown", 0)]
)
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

    assert cli._capture(full=True, max_pages=0, headed=False) == bool(marked)
    assert len(calls) == marked
    assert (db.get_state(db.connect(), "last_full_at") is not None) == bool(marked)


@pytest.mark.parametrize(("missing", "accept", "marked"), [(3, False, 1), (60, False, 0), (60, True, 1)])
def test_a_walk_that_would_remove_too_many_marks_nothing(data_dir, monkeypatch, tmp_path, missing, accept, marked):
    from x_bookmarks_rag import capture as capture_mod, normalize as normalize_mod, session

    calls = []
    monkeypatch.setattr(session, "session_exists", lambda: True)
    monkeypatch.setattr(
        capture_mod, "capture",
        lambda **kw: capture_mod.CaptureResult("r", tmp_path, pages=1, max_sort_index=9, stop_reason="end_of_list"),
    )
    monkeypatch.setattr(normalize_mod, "normalize", lambda paths: normalize_mod.NormalizeResult(seen_ids={"1"}))
    monkeypatch.setattr(db, "missing_from", lambda conn, seen: [str(i) for i in range(missing)])
    monkeypatch.setattr(db, "live_count", lambda conn: 1000)
    monkeypatch.setattr(db, "mark_removed", lambda conn, seen: calls.append(seen) or 0)

    if marked:
        cli._capture(full=True, max_pages=0, headed=False, accept_removals=accept)
    else:
        with pytest.raises(RuntimeError, match="--accept-removals"):
            cli._capture(full=True, max_pages=0, headed=False, accept_removals=accept)
    assert len(calls) == marked


def test_settings_read_the_backup_command(settings_file):
    settings_file.write_text('backup = ["~/bin/backup", "backup", "--tag", "x"]\n')
    assert config.settings().backup == (str(Path.home() / "bin/backup"), "backup", "--tag", "x")


def test_settings_reject_a_backup_command_given_as_one_string(settings_file):
    settings_file.write_text('backup = "restic backup"\n')
    with pytest.raises(ValueError, match="list of strings"):
        config.settings()


@pytest.fixture
def backup_env(data_dir, tmp_path, monkeypatch):
    from x_bookmarks_rag import backup

    conn = db.connect()
    db.set_state(conn, "watermark", "42")
    conn.commit()
    conn.close()
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(backup, "STAGE", tmp_path / "stage" / "bookmarks.db")
    return backup


def test_a_backup_saves_a_copy_of_the_db_and_the_raw_pages(backup_env, data_dir, tmp_path):
    import sqlite3

    args = tmp_path / "args"
    script = tmp_path / "fake-backup"
    script.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {args}\necho "snapshot 1a2b saved"\n')
    script.chmod(0o755)

    assert backup_env.run((str(script), "backup")) == "snapshot 1a2b saved"
    # No eval files exist here, so none are passed.
    assert args.read_text().splitlines() == ["backup", str(backup_env.STAGE), str(data_dir / "raw")]
    copy = sqlite3.connect(backup_env.STAGE)
    assert copy.execute("SELECT value FROM sync_state WHERE key = 'watermark'").fetchone() == ("42",)


def test_a_failing_backup_command_raises_its_last_error_line(backup_env, tmp_path):
    script = tmp_path / "fake-backup"
    script.write_text('#!/bin/sh\necho "connecting" >&2\necho "repository not found" >&2\nexit 1\n')
    script.chmod(0o755)
    with pytest.raises(RuntimeError, match="repository not found"):
        backup_env.run((str(script),))


def test_status_shows_a_backup_that_failed_last_time(backup_env, settings_file, monkeypatch):

    settings_file.write_text('backup = ["false"]\n')
    assert sync_mod._backup() == "ready"
    with pytest.raises(RuntimeError):
        cli._backup()
    assert sync_mod._backup().startswith("failed last time")


def test_backup_is_off_until_configured(settings_file, data_dir):

    assert sync_mod._backup().startswith("off")
    result = CliRunner().invoke(cli.app, ["backup"])
    assert result.exit_code == 1
    assert "No backup command is set" in result.output


@pytest.fixture(params=["Users/me/.local/share/x-bookmarks", "Users/me/x-bookmarks-rag/data"])
def restored(tmp_path, request):
    """A folder laid out the way `restic restore --target` leaves it: absolute
    paths inside, from today's data folder or the old one beside the code."""
    import sqlite3

    root = tmp_path / "restore"
    db_file = root / "Users/me/.cache/x-bookmarks/bookmarks.db"
    raw = root / request.param / "raw/20260825T194517Z"
    db_file.parent.mkdir(parents=True)
    raw.mkdir(parents=True)
    (raw / "page-0001.json").write_text("{}")
    (raw.parent.parent / "eval.tsv").write_text("query\t1\tpost\n")
    (raw.parent.parent / "judgments.jsonl").write_text("{}\n")
    (raw.parent.parent / "agent_eval" / "after").mkdir(parents=True)
    (raw.parent.parent / "agent_eval" / "after" / "summary.json").write_text("{}")
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE marker (value TEXT)")
    conn.execute("INSERT INTO marker VALUES ('restored')")
    conn.commit()
    conn.close()
    return root


def _marker(path):
    import sqlite3

    return sqlite3.connect(path).execute("SELECT value FROM marker").fetchone()[0]


def test_restore_installs_a_backup_into_an_empty_data_dir(restored, data_dir):
    result = CliRunner().invoke(cli.app, ["restore", str(restored)])
    assert result.exit_code == 0, result.output
    assert _marker(config.DB_PATH) == "restored"
    assert (config.RAW_DIR / "20260825T194517Z" / "page-0001.json").exists()
    assert (data_dir / "eval.tsv").read_text() == "query\t1\tpost\n"
    assert (data_dir / "judgments.jsonl").exists()
    assert (data_dir / "agent_eval" / "after" / "summary.json").exists()


def test_restore_never_overwrites_todays_data_without_replace(restored, data_dir):
    db.connect().close()
    result = CliRunner().invoke(cli.app, ["restore", str(restored)])
    assert result.exit_code == 1
    assert "--replace" in result.output
    assert not list(data_dir.glob("replaced-*"))


def test_restore_with_replace_moves_todays_data_aside(restored, data_dir):
    conn = db.connect()
    db.set_state(conn, "watermark", "today")
    conn.commit()
    conn.close()
    (config.RAW_DIR / "today").mkdir(parents=True)

    result = CliRunner().invoke(cli.app, ["restore", str(restored), "--replace"])
    assert result.exit_code == 0, result.output
    assert _marker(config.DB_PATH) == "restored"
    [aside] = data_dir.glob("replaced-*")
    assert (aside / "raw" / "today").is_dir()
    import sqlite3

    old = sqlite3.connect(aside / "bookmarks.db")
    assert old.execute("SELECT value FROM sync_state WHERE key = 'watermark'").fetchone() == ("today",)


def test_restore_refuses_a_folder_without_a_backup(tmp_path, data_dir):
    result = CliRunner().invoke(cli.app, ["restore", str(tmp_path)])
    assert result.exit_code == 1
    assert "expected one bookmarks.db" in result.output
