"""Doing something about a problem: what may be touched, and what is claimed after.

Every process acted on here was started by the test itself.
"""

import json
import os
import subprocess
import sys
import time

import psutil
import pytest

from remedy import actions, cause, journal, programs, watch
from remedy.programs import Program
from telemetry import config, store

WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


def _reading(at, **changes):
    values = dict(at=at, cpu_pct=20.0, available=4_000_000_000, total=16_000_000_000, commit_pct=50.0,
                  disk_busy_pct=10.0, free_space=100_000_000_000, drive_size=500_000_000_000)
    return watch.Reading(**{**values, **changes})


@pytest.fixture
def start():
    """Start a small program of our own, and be sure it is gone afterwards."""
    started = []

    # Not the priority of whatever runs the tests: Windows passes a low one on.
    normal = getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0)

    def run(code="import time; time.sleep(120)"):
        process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                                   creationflags=normal)
        started.append(process)
        return psutil.Process(process.pid), process

    yield run
    for process in started:
        for child in psutil.Process(process.pid).children(recursive=True) if process.poll() is None else []:
            child.kill()
        process.kill()
        process.wait(10)


def _program(process, **changes):
    values = dict(key=("x", process.pid), exe="hog.exe", name="Hog", path=process.exe(), processes=[process])
    return Program(**{**values, **changes})


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "telemetry.db"
    monkeypatch.setattr(config, "db_path", lambda: path)
    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    return path


# --- when is it a problem? ---------------------------------------------------------------------

def test_memory_that_is_merely_full_is_not_a_problem():
    seen = watch.Watch()
    for at in range(0, 1200, 10):
        assert not seen.add(_reading(at, available=900_000_000))       # 94% used, as on many PCs
    assert not seen.headline()


@pytest.mark.parametrize("resource, bad", [
    ("cpu", {"cpu_pct": 97.0}), ("memory", {"available": 60_000_000}),
    ("memory", {"commit_pct": 98.0}), ("disk", {"disk_busy_pct": 99.0}),
])
def test_a_shortage_counts_once_it_has_lasted_and_ends_once_it_has_gone(resource, bad):
    seen, began = watch.Watch(), None
    for at in range(0, 400, 10):
        if resource in seen.add(_reading(at, **bad)):
            assert began is None, "announced twice"
            began = at
    assert began == watch.HOLD_S[resource]
    assert seen.headline()
    seen.add(_reading(400))
    assert resource in seen.active, "one good reading does not end it"
    for at in range(410, 480, 10):
        seen.add(_reading(at))
    assert resource not in seen.active and not seen.headline()


def test_time_asleep_does_not_count_as_a_problem_lasting():
    seen = watch.Watch()
    seen.add(_reading(0, cpu_pct=99.0))
    assert not seen.add(_reading(9000, cpu_pct=99.0))


@pytest.mark.parametrize("resource, before, after, was, still, said", [
    ("memory", 100e6, 2e9, True, False, "fixed"),
    ("memory", 100e6, 2e9, False, False, "helped"),
    ("memory", 4e9, 4.05e9, True, False, "no change"),      # cleared, but not by this
    ("cpu", 98.0, 40.0, True, False, "fixed"),
    ("cpu", 98.0, 88.0, True, True, "no change"),
    ("space", 90e9, 93e9, False, False, "helped"),
    ("cpu", None, 40.0, True, False, ""),
])
def test_a_fix_is_credited_only_with_what_the_readings_show(resource, before, after, was, still, said):
    assert watch.judge(resource, before, after, was, still) == said


@WINDOWS
def test_a_live_reading_is_plausible():
    from concurrent.futures import ThreadPoolExecutor

    meter = watch.Meter()
    until = time.monotonic() + 1.5
    while time.monotonic() < until:                         # be sure there is something to measure
        pass
    with ThreadPoolExecutor() as another_thread:            # as the app does it
        reading = another_thread.submit(meter.read).result()
    assert reading.cpu_pct > 0.5
    assert 0 <= reading.cpu_pct <= 100 and 0 < reading.available < reading.total
    assert reading.disk_busy_pct is None or 0 <= reading.disk_busy_pct <= 100
    assert 0 < reading.commit_pct < 100 and 0 < reading.free_space < reading.drive_size


# --- what may be touched? ------------------------------------------------------------------------

@WINDOWS
def test_windows_other_accounts_and_localrca_are_off_limits():
    me, system = psutil.Process().username(), os.environ["SystemRoot"]
    mine = r"C:\Program Files\App\app.exe"
    assert programs.protection("app.exe", mine, me, {999999}) == ""
    assert programs.protection("app.exe", mine, "NT AUTHORITY\\SYSTEM", {999999})
    assert programs.protection("app.exe", mine, None, {999999})
    assert programs.protection("app.exe", "", me, {999999})
    assert programs.protection("explorer.exe", system + r"\explorer.exe", me, {999999})
    assert programs.protection("notes.exe", system.upper() + r"\System32\notes.exe", me, {999999})
    assert programs.protection("RCA-Collector.exe", mine, me, {999999})
    assert programs.protection("python.exe", mine, me, {os.getpid()})
    assert programs.protection("cmd.exe", mine, me, {psutil.Process().ppid()})
    # A folder that only starts like the Windows one is not the Windows one.
    assert programs.protection("app.exe", system + r"Apps\app.exe", me, {999999}) == ""


class _Fake:
    def __init__(self, pid, made):
        self.pid, self._made = pid, made

    def create_time(self):
        return self._made


def test_programs_are_grouped_by_family_not_by_name(monkeypatch):
    """Two scripts are both python.exe; a browser is forty processes and one program."""
    made = {10: 1.0, 11: 2.0, 12: 3.0, 20: 1.0, 21: 1.5}
    names = {10: "chrome.exe", 11: "chrome.exe", 12: "chrome.exe", 20: "python.exe", 21: "python.exe"}
    census = programs.Census()

    def measure():
        census._before = {(pid, at): (0.0, 0) for pid, at in made.items()}
        census._before_at = time.monotonic()
        return {pid: (_Fake(pid, at), names[pid], 100, 0.0, 0) for pid, at in made.items()}

    monkeypatch.setattr(census, "_measure", measure)
    monkeypatch.setattr(census, "_identify", lambda process, key: ("", None))
    monkeypatch.setattr(psutil, "_ppid_map", lambda: {10: 1, 11: 10, 12: 11, 20: 1, 21: 1})
    found = census.take(settle_s=0)
    assert sorted(sorted(p.pid for p in f.processes) for f in found) == [[10, 11, 12], [20], [21]]
    assert all(f.processes[0].pid in (10, 20, 21) for f in found), "the root comes first"


def test_the_program_in_use_is_never_picked_automatically():
    heavy = Program(("a",), "game.exe", "Game", "", cpu_pct=70.0, in_use=True)
    light = Program(("b",), "sync.exe", "Sync", "", cpu_pct=30.0)
    system = Program(("c",), "svchost.exe", "Host", "", cpu_pct=60.0, protected="part of Windows")
    assert programs.to_slow_down([heavy, light, system], "cpu") is light
    assert programs.to_slow_down([heavy, system], "cpu") is None


# --- the actions -----------------------------------------------------------------------------------

@WINDOWS
def test_slowing_down_can_be_undone_exactly(start):
    process, _ = start()
    before = process.nice(), process.ionice()
    done = actions.slow_down(_program(process))
    assert process.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
    assert process.ionice() == psutil.IOPRIO_LOW
    with pytest.raises(actions.Refused):
        actions.slow_down(_program(process))                # already does; must not overwrite the undo
    actions.undo(done.undo)
    assert (process.nice(), process.ionice()) == before


@WINDOWS
def test_what_a_slowed_program_starts_meanwhile_is_restored_too(start):
    process, handle = start(
        "import subprocess, sys, time\n"
        "time.sleep(2)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)")
    family = [process, *process.children(recursive=True)]   # a venv's python.exe starts another
    done = actions.slow_down(_program(process, processes=family))
    child = psutil.Process(int(handle.stdout.readline()))
    assert child.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS, "Windows hands it down"
    actions.undo(done.undo)
    assert child.nice() == psutil.NORMAL_PRIORITY_CLASS


@WINDOWS
def test_undo_leaves_a_reused_process_number_alone(start):
    process, _ = start()
    record = {"kind": "slow", "at": 0, "was": [{"pid": process.pid, "made": process.create_time() - 50,
                                       "nice": int(psutil.IDLE_PRIORITY_CLASS), "io": 0}]}
    before = process.nice()
    actions.undo(json.dumps(record))
    assert process.nice() == before


def test_ending_stops_the_program_and_only_that(start):
    process, handle = start()
    bystander, _ = start()
    done = actions.end(_program(process))
    assert done.finished and handle.wait(10) is not None
    assert bystander.is_running() and bystander.status() != psutil.STATUS_ZOMBIE
    with pytest.raises(actions.Refused, match="no longer running"):
        actions.end(_program(bystander, processes=[process]))


@WINDOWS
@pytest.mark.parametrize("action", [actions.slow_down, actions.close, actions.end])
def test_protection_is_checked_again_at_the_last_moment(start, monkeypatch, action):
    process, _ = start()
    program = _program(process)                             # looked fine when it was listed
    monkeypatch.setattr(actions, "protection", lambda *_: "part of Windows")
    with pytest.raises(actions.Refused, match="left alone"):
        action(program)
    assert process.is_running() and process.nice() == psutil.NORMAL_PRIORITY_CLASS


_WINDOW = """
import win32api, win32con, win32gui
def on_close(handle, *_):
    {closing}
def on_destroy(*_):
    win32gui.PostQuitMessage(0)
kind = win32gui.WNDCLASS()
kind.lpszClassName = "LocalRcaTest"
kind.lpfnWndProc = {{win32con.WM_CLOSE: on_close, win32con.WM_DESTROY: on_destroy}}
win32gui.RegisterClass(kind)
handle = win32gui.CreateWindowEx(win32con.WS_EX_TOOLWINDOW | 0x08000000, "LocalRcaTest", "test",
                                 win32con.WS_POPUP, -4000, -4000, 50, 50, 0, 0, 0, None)
win32gui.ShowWindow(handle, win32con.SW_SHOWNOACTIVATE)
print("ready", flush=True)
win32gui.PumpMessages()
{after}
"""


@WINDOWS
@pytest.mark.parametrize("closing, after, finished, said", [
    ("win32gui.DestroyWindow(handle)", "", True, "was closed"),
    ("pass", "", False, "still open"),                                          # "save changes?"
    ("win32gui.DestroyWindow(handle)", "import time; time.sleep(60)", False, "in the background"),
])
def test_closing_asks_and_reports_what_really_happened(start, closing, after, finished, said):
    _, handle = start(_WINDOW.format(closing=closing, after=after))
    assert handle.stdout.readline().strip() == "ready"
    root = psutil.Process(handle.pid)
    family = [root, *root.children(recursive=True)]         # a venv's python.exe starts another
    done = actions.close(_program(root, processes=family), wait_s=3.0)
    assert done.finished is finished and said in done.message


@WINDOWS
def test_a_program_without_a_window_cannot_be_closed_politely(start):
    process, _ = start()
    with pytest.raises(actions.Refused, match="no window"):
        actions.close(_program(process))
    assert process.is_running()


@pytest.mark.parametrize("command, starts", [
    (r'"C:\Apps\Chat\chat.exe" --quiet', True),
    (r"C:\Apps\Chat\chat.exe --quiet", True),
    (r'"C:\Apps\Chat\Update.exe" --processStart chat.exe', True),
    (r'"C:\Apps\Other\Update.exe" --processStart chat.exe', False),
    (r'"C:\Apps\Chat\other.exe"', False),
    ("", False),
])
@WINDOWS
def test_startup_commands_are_matched_to_the_program_they_start(command, starts):
    path = r"C:\Apps\Chat\app-1.2\chat.exe" if "Update" in command else r"c:\apps\chat\CHAT.exe"
    assert actions._starts(command, path) is starts


def test_the_startup_switch_is_undone_to_what_it_was(monkeypatch):
    switches = {"Chat": bytes([2]) + bytes(11)}
    monkeypatch.setattr(actions, "_values", lambda path: dict(switches) if path == actions._SWITCH
                        else {"Chat": '"C:/chat.exe"', "Off": '"C:/off.exe"'})
    monkeypatch.setattr(actions, "_starts", lambda command, path: path in command)
    monkeypatch.setattr(actions, "_set_switch", lambda name, value: switches.__setitem__(name, value)
                        if value else switches.pop(name, None))
    chat = Program(("c",), "chat.exe", "Chat", "C:/chat.exe")
    assert actions.startup_entry(chat) == "Chat"
    done = actions.stop_starting(chat)
    assert switches["Chat"][0] == 3 and actions.startup_entry(chat) is None
    actions.undo(done.undo)
    assert switches == {"Chat": bytes([2]) + bytes(11)}


# --- temporary files -----------------------------------------------------------------------------------

def _in_a_month():
    return time.time() + 30 * 86400


def test_only_whole_items_nothing_has_touched_are_cleared(tmp_path):
    folder, keep = tmp_path / "Temp", tmp_path / "precious"
    (folder / "old").mkdir(parents=True)
    (folder / "old" / "a.tmp").write_bytes(b"x" * 1000)
    (folder / "mixed").mkdir()
    (folder / "mixed" / "old.dll").write_bytes(b"x")
    recent = folder / "mixed" / "recent.dat"
    recent.write_bytes(b"x")
    os.utime(recent, (_in_a_month(), _in_a_month()))
    keep.mkdir()
    (keep / "thesis.docx").write_bytes(b"x")
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(keep), str(folder / "link"))

    found = actions.old_temp_files(folder, _in_a_month())
    assert [path.name for path, _ in found] == ["old"] and found[0][1] == 1000
    actions.clear_temp_files(folder, _in_a_month())
    assert not (folder / "old").exists()
    assert (folder / "mixed" / "old.dll").exists(), "half of a folder in use must not be deleted"
    assert (keep / "thesis.docx").exists(), "a link inside the folder must not be followed"


@WINDOWS
def test_an_open_file_keeps_its_folder(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "lock").write_bytes(b"x")
    with open(tmp_path / "app" / "lock"), pytest.raises(actions.Refused):
        actions.clear_temp_files(tmp_path, _in_a_month())
    assert (tmp_path / "app" / "lock").exists()


def test_the_temporary_folder_is_not_taken_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setenv("TMP", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert actions.temp_folder() is None
    (tmp_path / "Local" / "Temp").mkdir(parents=True)
    assert actions.temp_folder() == tmp_path / "Local" / "Temp"


# --- the record -------------------------------------------------------------------------------------------

def test_the_record_keeps_score_and_expires(database):
    for result in ("fixed", "no change", "helped", ""):
        row = journal.record("memory", "chat.exe", "close", before=1.0, result="checking")
        journal.finish(row, 2.0, result)
    assert journal.track_record() == {("chat.exe", "memory"): (2, 3)}
    assert [r["result"] for r in journal.recent()] == ["", "helped", "no change", "fixed"]
    connection = store.connect(database)
    assert store.purge_fixes(connection, int(time.time()) + 10) == 4
    connection.close()


# --- the cause -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("support, resource", [
    ("supported", "disk"), ("no supported causal chain", ""), ("only one metric was unusual", ""),
])
def test_fixes_follow_a_cause_only_when_it_is_supported(monkeypatch, support, resource):
    monkeypatch.setattr(cause.engine, "model_status", lambda _: type("S", (), {"exists": True}))
    monkeypatch.setattr(cause, "latest_sample_ts", lambda _: int(time.time()))
    monkeypatch.setattr(cause.engine, "run_real_rca", lambda *a, start, end, **k: {
        "root_causes": [{"metric": "disk_write_bps", "confidence": "Moderate link"}],
        "evidence": {"causal_support": support}})
    found = cause.likely_cause("db", "model")
    assert found.resource == resource and "Disk writes" in found.text


def test_a_cause_is_not_looked_for_in_stale_readings(monkeypatch):
    monkeypatch.setattr(cause.engine, "model_status", lambda _: type("S", (), {"exists": True}))
    monkeypatch.setattr(cause, "latest_sample_ts", lambda _: int(time.time()) - 3600)
    monkeypatch.setattr(cause.engine, "run_real_rca", lambda *a, **k: pytest.fail("analysed old data"))
    assert "Recording is off" in cause.likely_cause("db", "model").text


# --- the tab ----------------------------------------------------------------------------------------------------

class _Settings(dict):
    def value(self, key, default, type=None):
        return self.get(key, default)

    def setValue(self, key, value):
        self[key] = value


@pytest.fixture
def view(qtbot, database):
    from desktop.state import AppState
    from desktop.views.fix_view import FixView

    made = FixView(AppState(), _Settings())
    qtbot.addWidget(made)
    made._refresh_programs = lambda: None                   # no real programs on the list
    return made


def _idle(qtbot, view):
    qtbot.waitUntil(lambda: not view._busy, timeout=10_000)


def test_nothing_happens_unless_the_question_is_answered_yes(qtbot, view, start, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    process, _ = start()
    asked = []

    def leave_it():
        dialog = QApplication.activeModalWidget()
        asked.append((dialog.text(), dialog.defaultButton().text()))
        dialog.defaultButton().click()                      # what pressing Enter does

    QTimer.singleShot(200, leave_it)
    view.act("end", _program(process))
    assert asked == [("End Hog?", "Leave it")]
    assert process.is_running() and not view._busy and not journal.recent()


def test_a_fix_is_checked_against_later_readings(qtbot, view, start, monkeypatch):
    from desktop.views import fix_view

    process, _ = start()
    now = time.monotonic()
    for ago in range(400, 0, -10):
        view._watch.add(_reading(now - ago, available=50_000_000))
    assert "memory" in view._watch.active
    monkeypatch.setattr(view, "_confirm", lambda *_: True)
    view.act("end", _program(process))
    _idle(qtbot, view)
    assert journal.recent()[0]["result"] == "checking"

    for after in range(10, fix_view.CHECK_AFTER_S + 90, 10):
        view._on_reading(_reading(time.monotonic() + after, available=3_000_000_000))
    _idle(qtbot, view)
    row = journal.recent()[0]
    assert (row["result"], row["value_before"], row["value_after"]) == ("fixed", 50e6, 3e9)
    qtbot.waitUntil(lambda: view.history.item(0, 3).text() == "Back to normal", timeout=5000)


def _flat_out(view):
    now = time.monotonic()
    for ago in range(200, 0, -10):
        view._watch.add(_reading(now - ago, cpu_pct=99.0))
    assert "cpu" in view._watch.active


@WINDOWS
def test_slowing_down_by_itself_is_opt_in_and_temporary(qtbot, view, start):
    from desktop.views import fix_view

    process, _ = start()
    view._programs = [_program(process, cpu_pct=60.0)]
    _flat_out(view)
    view._maybe_slow_down()
    assert not view._busy and process.nice() == psutil.NORMAL_PRIORITY_CLASS, "off by default"

    view.automatic.setChecked(True)
    view._maybe_slow_down()
    _idle(qtbot, view)
    assert process.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
    assert journal.automatic_not_undone()

    for after in range(10, watch.CLEAR_S + fix_view.CALM_S + 40, 10):
        view._on_reading(_reading(time.monotonic() + after))
    assert process.nice() == psutil.NORMAL_PRIORITY_CLASS
    assert not journal.automatic_not_undone()


@WINDOWS
@pytest.mark.parametrize("ending", ["closed", "switched off", "crashed"])
def test_nothing_stays_slowed_down_behind_the_users_back(qtbot, view, start, ending):
    process, _ = start()
    view._programs = [_program(process, cpu_pct=60.0)]
    view.automatic.setChecked(True)
    _flat_out(view)
    view._maybe_slow_down()
    _idle(qtbot, view)
    assert process.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
    if ending == "closed":
        view.shut_down()
    elif ending == "switched off":
        view.automatic.setChecked(False)
    else:
        view._put_back_leftovers()                          # what the next start does first
    assert process.nice() == psutil.NORMAL_PRIORITY_CLASS


def test_an_answer_that_outlives_its_thread_still_arrives(qtbot, view, monkeypatch):
    """A slow start: the work is done, and its thread gone, before the window looks."""
    import gc

    from desktop import workers

    monkeypatch.setattr(view, "_read", lambda: _reading(time.monotonic()))
    view.start()
    deadline = time.monotonic() + 10
    while workers.still_running() and time.monotonic() < deadline:
        time.sleep(0.05)                                    # no events are handled meanwhile
    workers.launch(workers.BackgroundCall(lambda: None))    # drops the finished ones
    gc.collect()
    qtbot.waitUntil(lambda: "first look" not in view.headline.text(), timeout=5000)
    _idle(qtbot, view)


def test_a_failed_job_is_said_or_logged_and_can_be_tried_again(qtbot, view, caplog):
    def broken():
        raise RuntimeError("no such luck")

    view._background("act", broken, None)
    _idle(qtbot, view)
    assert "no such luck" in view.message.text() and "no such luck" in caplog.text
    assert view._background("act", lambda: 1, lambda _: None)
    _idle(qtbot, view)


def test_the_history_catches_up_when_asked_twice(qtbot, view, monkeypatch):
    import threading

    gate, real = threading.Event(), journal.recent
    journal.record("memory", "first.exe", "close")

    def slow(*args):
        rows = real(*args)                                  # reads, and only then is overtaken
        gate.wait(10)
        return rows

    monkeypatch.setattr(journal, "recent", slow)
    view._load_history()
    qtbot.wait(300)
    journal.record("memory", "second.exe", "close")
    view._load_history()
    gate.set()
    qtbot.waitUntil(lambda: view.history.rowCount() == 2, timeout=5000)


def _list_one_each(view):
    view._shown = {r: [(Program((r,), f"{r}.exe", f"{r} hog", ""), False, False)]
                   for r in ("cpu", "memory", "disk")}


def test_the_list_follows_the_picker_however_it_is_picked(view):
    """A screen reader toggles a checkable button, which Qt does not call a click."""
    _list_one_each(view)
    for resource in ("cpu", "disk", "memory"):
        view.resource_buttons[resource].toggle()
        assert view._resource == resource
        assert view.table.item(0, 0).text() == f"{resource} hog"


def test_a_new_shortage_moves_the_picker_along_with_the_list(view, monkeypatch):
    monkeypatch.setattr(view, "find_cause", lambda: None)
    _list_one_each(view)
    now = time.monotonic()
    for ago in range(200, -1, -10):
        view._on_reading(_reading(now - ago, cpu_pct=99.0))
    assert view.resource_buttons["cpu"].isChecked()
    assert view.table.item(0, 0).text() == "cpu hog"


def test_two_scripts_do_not_share_a_track_record(qtbot, view, start, monkeypatch):
    monkeypatch.setattr(view, "_confirm", lambda *_: True)
    process, _ = start()
    view.act("end", _program(process, exe="python.exe", name="Python: backup.py"))
    _idle(qtbot, view)
    row = journal.recent()[0]
    journal.finish(row["id"], 1.0, "fixed")
    assert row["program"] == "Python: backup.py"

    view._track = journal.track_record()
    listed = [(Program((n,), "python.exe", n, ""), False, False)
              for n in ("Python: backup.py", "Python: server.py")]
    view._shown = dict.fromkeys(("cpu", "memory", "disk"), listed)
    view._show_programs()
    assert "helped 1 of 1" in view.table.item(0, 0).text()
    assert view.table.item(1, 0).text() == "Python: server.py"


def test_a_redrawn_list_leaves_no_working_button_for_the_old_one(qtbot, view):
    from PySide6.QtWidgets import QPushButton

    def draw(*names):
        listed = [(Program((n,), n, n, ""), False, False) for n in names]
        view._shown = {"cpu": listed, "memory": listed, "disk": listed}
        view.show_resource("cpu")

    view.show()
    draw("alpha.exe", "beta.exe", "gamma.exe")
    draw("delta.exe")                                       # before Qt has deleted anything
    usable = {b.accessibleName() for b in view.table.findChildren(QPushButton)
              if b.isVisibleTo(view.table) and b.isEnabled()}
    slow = {"Slow down: delta.exe"} if actions.CAN_SLOW_DOWN else set()
    assert usable == slow | {"End: delta.exe"}


def test_protected_programs_get_a_reason_and_no_buttons(view):
    from PySide6.QtWidgets import QLabel, QPushButton

    cell = view._buttons(Program(("w",), "dwm.exe", "Desktop", "", protected="part of Windows"), True, True)
    assert not cell.findChildren(QPushButton)
    assert "part of Windows" in cell.findChild(QLabel).text()
