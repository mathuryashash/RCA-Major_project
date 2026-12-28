"""Linux and macOS: the parts that differ from Windows.

What can be checked anywhere is. The real service, a real crash and the
packaged build are tried on GitHub's machines by packaging/smoke_posix.py.
"""

import json
import os
import plistlib
import shlex
import stat
import sys
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import psutil
import pytest

from telemetry import analysis, collector, config, oslog, sampler, schedule_posix, store
from telemetry.eventlog import watermark_key

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="Linux and macOS only")
LINUX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")


@pytest.fixture
def conn(tmp_path):
    connection = store.connect(tmp_path / "t.db")
    store.init_schema(connection)
    yield connection
    connection.close()


@pytest.fixture
def system(monkeypatch):
    def pretend(name):
        for each in ("WINDOWS", "MACOS", "LINUX"):
            monkeypatch.setattr(config, each, each == name)
    return pretend


# --- the journal ---------------------------------------------------------------------------------

def _kernel(message, at=1.0):
    return {"_TRANSPORT": "kernel", "MESSAGE": message, "__REALTIME_TIMESTAMP": str(int(at * 1e6))}


@pytest.mark.parametrize("message, fault", [
    ("app[4242]: segfault at 0 ip 00007f sp 00007f error 4 in libfoo.so[7f+1000]", "Program crash"),
    ("traps: app[4242] trap invalid opcode ip:55 sp:7f error:0 in app[55+1000]", "Program crash"),
    ("traps: app[4242] general protection fault ip:55 sp:7f error:0", "Program crash"),
    ("Out of memory: Killed process 991 (chrome) total-vm:9kB, anon-rss:8kB", "Out of memory"),
    ("Memory cgroup out of memory: Killed process 991 (job) total-vm:9kB", None),
    ("I/O error, dev sda, sector 2048 op 0x0:(READ) flags 0x0", "Disk error"),
    ("EXT4-fs error (device nvme0n1p2): ext4_find_entry:1455: inode #2", "Disk error"),
    ("EXT4-fs (nvme0n1p2): mounted filesystem with ordered data mode", None),
    ("nvme nvme0: I/O 12 QID 3 timeout, aborting", "Disk error"),
    ("mce: [Hardware Error]: Machine check events logged", "Hardware error"),
    ("usb 1-1: new high-speed USB device number 5", None),
    ([80, 81], None),
])
def test_kernel_messages_that_mean_a_fault(message, fault):
    assert oslog.journal_fault(_kernel(message)) == fault


def test_a_program_cannot_fake_a_kernel_fault():
    entry = {**_kernel("Out of memory: Killed process 1 (x)"), "_TRANSPORT": "stdout"}
    assert oslog.journal_fault(entry) is None


def test_the_journal_is_read_once_and_repeats_are_dropped(conn, monkeypatch):
    now = time.time() - 1000
    entries = [_kernel("I/O error, dev sda, sector 1", now), _kernel("I/O error, dev sda, sector 2", now + 5),
               _kernel("app[1]: segfault at 0 ip 0", now + 6), _kernel("nothing", now + 7),
               _kernel("I/O error, dev sda, sector 3", now + 300)]
    reader, asked = oslog.JournalReader("journal"), []

    def pretend(since):
        asked.append(since)
        yield from entries

    monkeypatch.setattr(reader, "_entries", pretend)
    assert reader.read_new(conn) == 3
    assert reader.read_new(conn) == 0
    assert asked[1] == int((now + 300) * 1e6), "the second look starts where the first ended"
    stored = conn.execute("select provider, message_redacted from events order by ts").fetchall()
    assert stored == [("Disk error", None), ("Program crash", None), ("Disk error", None)]


def test_a_journal_that_cannot_be_read_keeps_its_place(conn, monkeypatch):
    reader = oslog.JournalReader("journal")

    def broken(_):
        yield _kernel("app[1]: segfault at 0 ip 0", time.time() - 50)
        raise ValueError("cut off mid-line")

    monkeypatch.setattr(reader, "_entries", broken)
    assert reader.read_new(conn) == 0
    assert store.get_meta(conn, watermark_key("journal"), "0") == "0"


@LINUX
def test_the_real_journal_answers(conn):
    reader = oslog.JournalReader("journal")
    reader.read_new(conn)
    assert int(store.get_meta(conn, watermark_key("journal"), "0")) > 0
    for entry in reader._entries(int((time.time() - 3600) * 1e6)):
        assert {"MESSAGE", "__REALTIME_TIMESTAMP"} <= set(entry)
        break


# --- crash reports ----------------------------------------------------------------------------------

def _report(folder, name, bug_type, when="2026-12-28 21:04:05.00 +0530"):
    path = folder / f"{name}.ips"
    path.write_text(json.dumps({"app_name": name, "timestamp": when, "bug_type": bug_type}) + "\n{}\n")
    return path


def test_crash_reports_are_told_apart_and_read_once(conn, tmp_path):
    for name, kind in (("Safari", "309"), ("JetsamEvent", "298"), ("panic", "210"), ("spin", "288")):
        _report(tmp_path, name, kind)
    (tmp_path / "half.ips").write_text("not a report")
    reader = oslog.CrashReportReader("crash reports")
    reader.folders = (tmp_path, tmp_path / "missing")
    assert reader.read_new(conn, capture_messages=True) == 3
    assert reader.read_new(conn) == 0
    stored = dict(conn.execute("select provider, ts from events").fetchall())
    happened = int(datetime(2026, 12, 28, 15, 34, 5, tzinfo=timezone.utc).timestamp())
    assert stored == {"Program crash": happened, "Out of memory": happened, "Kernel panic": happened}


def test_native_faults_become_incidents_without_a_number(conn, tmp_path):
    conn.execute("insert into events (ts, channel, record_id, provider, event_id, level) "
                 "values (1000000, 'journal', 1, 'Program crash', 1, 'Error')")
    conn.commit()
    incidents = analysis.event_incidents(analysis.load_events(path=tmp_path / "t.db"))
    assert [incident.label for incident in incidents] == ["Program crash"]


# --- starting at login --------------------------------------------------------------------------------

ODD = '/home/o"brien/100% $HOME/a b\\c/RCA-Collector'


def test_the_service_starts_exactly_the_program_it_was_given(system, monkeypatch):
    system("LINUX")
    monkeypatch.setenv("LOCALAPPDATA", "/data/of $me")
    text = schedule_posix._contents([ODD, "run"]).decode()
    line = next(line for line in text.splitlines() if line.startswith("ExecStart="))
    words = [w.replace("%%", "%").replace("$$", "$") for w in shlex.split(line.removeprefix("ExecStart="))]
    assert words == [ODD, "run"]
    assert 'Environment="LOCALAPPDATA=/data/of $me"' in text
    assert "Restart=on-failure" in text, "a pause ends with code 0 and must stay a pause"


def test_the_launch_agent_restarts_crashes_only(system):
    system("MACOS")
    agent = plistlib.loads(schedule_posix._contents([ODD, "run"]))
    assert agent["ProgramArguments"] == [ODD, "run"]
    assert agent["KeepAlive"] == {"SuccessfulExit": False} and agent["RunAtLoad"]


@pytest.mark.parametrize("name", ["LINUX", "MACOS"])
def test_a_refused_entry_is_not_reported_as_working(system, monkeypatch, tmp_path, name):
    system(name)
    monkeypatch.setattr(schedule_posix, "startup_dir", lambda: tmp_path)
    monkeypatch.setattr(schedule_posix, "_run", lambda *argv: False)
    monkeypatch.setattr(schedule_posix, "_target", lambda: "gui/1/x")
    monkeypatch.setattr(schedule_posix.os, "getuid", lambda: 1, raising=False)
    monkeypatch.setattr(schedule_posix.time, "sleep", lambda _: None)
    assert not schedule_posix.register()
    assert not schedule_posix.is_registered()


def test_a_moved_app_is_repointed_and_another_copy_is_not(system, monkeypatch, tmp_path):
    from telemetry import schedule

    system("LINUX")
    monkeypatch.setattr(schedule_posix, "startup_dir", lambda: tmp_path)
    monkeypatch.setattr(schedule_posix, "_run", lambda *argv: True)
    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    other = tmp_path / "other" / "RCA-Collector"
    other.parent.mkdir()
    other.write_text("")
    monkeypatch.setattr(schedule, "default_argv", lambda: [str(other), "run"])
    assert schedule_posix.register()

    monkeypatch.setattr(schedule, "default_argv", lambda: ["/new/RCA-Collector", "run"])
    schedule_posix.ensure_supervised()
    assert schedule_posix._pinned() == str(other), "that copy still exists"
    other.unlink()
    schedule_posix.ensure_supervised()
    assert schedule_posix._pinned() == "/new/RCA-Collector"


def test_an_app_run_from_the_download_is_not_registered(system, monkeypatch, tmp_path):
    from telemetry import schedule

    system("MACOS")
    monkeypatch.setattr(schedule_posix, "startup_dir", lambda: tmp_path)
    monkeypatch.setattr(schedule, "default_argv", lambda: [
        "/private/var/folders/x/AppTranslocation/1-2/d/LocalRCA.app/Contents/Resources/RCA-Collector/RCA-Collector"])
    assert schedule_posix.run_from_a_disk_image() and not schedule_posix.register()


# --- readings ------------------------------------------------------------------------------------------

def test_a_battery_held_below_full_counts_as_plugged_in():
    assert sampler._plugged_in(SimpleNamespace(power_plugged=None))
    assert not sampler._plugged_in(SimpleNamespace(power_plugged=False))


def test_programs_are_recorded_without_per_program_disk_use(monkeypatch):
    """psutil has none on a Mac, and naming it there fails for every program."""
    monkeypatch.setattr(sampler, "HAS_PROCESS_IO", False)
    programs = sampler.ProcessSampler()
    programs.sample(5, None)
    rows = programs.sample(5, 1.0)
    assert rows and all(row["io_read_delta"] == 0 for row in rows)


@POSIX
def test_every_channel_the_model_needs_is_there_twice_in_a_row(conn):
    recorder = collector.Collector(conn)
    recorder.tick_system(time.time() - 30, 100.0)
    row = recorder.tick_system(time.time(), 130.0)
    for column in ("cpu_pct", "mem_pct", "disk_busy_pct", "disk_write_bps", "disk_free_pct",
                   "net_recv_bps", "battery_drain_rate"):
        assert row[column] is not None, column
    assert 0 < row["disk_free_pct"] < 100


@LINUX
def test_only_real_disks_are_counted():
    assert all(os.path.exists(f"/sys/block/{name}/device") for name in sampler.disk_counters())


# --- privacy and the lock ----------------------------------------------------------------------------------

@POSIX
def test_the_data_is_closed_to_other_accounts(tmp_path, monkeypatch):
    from telemetry import secure_storage

    monkeypatch.setattr(config, "app_dir", lambda: tmp_path / "RCA")
    folder = config.make_app_dir()
    secure_storage.save_encrypted(tmp_path / "model.pt", b"weights")
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "model.pt").stat().st_mode) == 0o600
    assert secure_storage.load_encrypted(tmp_path / "model.pt") == b"weights"


@POSIX
def test_a_second_recorder_steps_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(collector, "_MUTEX_HANDLE", None)
    assert collector.acquire_singleton()
    assert not collector.acquire_singleton()
    collector._MUTEX_HANDLE.close()
    assert collector.acquire_singleton(), "the lock went with its holder"


def test_our_own_libraries_are_not_handed_to_system_programs(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/LocalRCA/_internal")
    monkeypatch.delenv("LD_LIBRARY_PATH_ORIG", raising=False)
    assert "LD_LIBRARY_PATH" not in config.system_env()
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/lib")
    assert config.system_env()["LD_LIBRARY_PATH"] == "/usr/local/lib"


# --- fixing problems --------------------------------------------------------------------------------------------

@POSIX
def test_what_the_desktop_needs_is_off_limits(monkeypatch):
    from remedy import programs

    me = psutil.Process().username()
    monkeypatch.setattr(programs, "_me", lambda: (1, frozenset(), me.lower()))
    nobody = {99_999_999}
    if config.LINUX:
        for name in ("gnome-shell", "Xorg", "systemd", "pipewire-pulse", "kwin_wayland"):
            assert programs.protection(name, f"/usr/bin/{name}", me, nobody), name
        assert not programs.protection("firefox", "/usr/lib/firefox/firefox", me, nobody)
    else:
        finder = "/System/Library/CoreServices/Finder.app/Contents/MacOS/Finder"
        assert programs.protection("Finder", finder, me, nobody)
        assert not programs.protection(
            "Slack", "/Applications/Slack.app/Contents/MacOS/Slack", me, nobody)
    assert programs.protection("cupsd", "/usr/sbin/cupsd", "somebody-else", nobody)
    monkeypatch.setattr(programs, "_me", lambda: (1, frozenset(), "root"))
    assert programs.protection("firefox", "/opt/firefox", "root", nobody)


@POSIX
def test_slowing_down_is_neither_offered_nor_done(qtbot, tmp_path, monkeypatch):
    from desktop.state import AppState
    from desktop.views.fix_view import FixView
    from PySide6.QtWidgets import QPushButton
    from remedy import actions
    from remedy.programs import Program

    monkeypatch.setattr(config, "db_path", lambda: tmp_path / "t.db")
    view = FixView(AppState(), None)
    qtbot.addWidget(view)
    view._resource = "cpu"
    program = Program(("x",), "hog", "hog", "/opt/hog", processes=[psutil.Process()])
    offered = [button.text() for button in view._buttons(program, False, False).findChildren(QPushButton)]
    assert offered == ["End"]
    assert not view.automatic.isVisibleTo(view) and not view._wants_automatic()
    with pytest.raises(actions.Refused):
        actions.slow_down(program)


@POSIX
def test_a_live_reading_is_plausible():
    from remedy import watch

    meter = watch.Meter()
    time.sleep(1.2)
    reading = meter.read()
    assert 0 <= reading.cpu_pct <= 100 and 0 < reading.available < reading.total
    assert reading.disk_busy_pct is None or 0 <= reading.disk_busy_pct <= 100
    assert 0 < reading.free_space < reading.drive_size
