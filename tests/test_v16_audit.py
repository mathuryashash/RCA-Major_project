"""One test per fault found in the December 2026 audit, each on the behaviour."""

import logging
import sqlite3
import sys
import threading
import time
import types

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causal_inference.causal_engine import GrangerAnalyzer, RootCauseRanker
from pipeline import engine
from telemetry import analysis, collector, config, sampler, schedule, store

T0 = 1_800_000_000


def _raw(battery, plugged):
    return {"gauges": {
        "cpu_pct": 1.0, "cpu_pct_max_core": 1.0, "cpu_freq_mhz": 1000.0, "cpu_freq_ratio": 0.5,
        "mem_pct": 40.0, "mem_available_mb": 100.0, "mem_used_bytes": 10, "swap_pct": 0.0,
        "swap_used_bytes": 0, "disk_free_pct": 50.0, "process_count": 2, "battery_pct": battery,
        "power_plugged": plugged, "on_battery": None if plugged is None else not plugged,
        "user_idle_sec": None, "foreground_app": None,
    }, "counters": {"cpu_busy_s": 1.0, "disk_read_bytes": 1.0, "disk_write_bytes": 1.0,
                    "disk_busy_ms": 1.0, "net_sent_bytes": 1.0, "net_recv_bytes": 1.0,
                    "swap_used_bytes": 0.0, "battery_pct_counter": battery or 0.0}}


def _collect(tmp_path, monkeypatch, readings):
    """Run the real collector over (battery %, plugged in) readings, 30 s apart."""
    conn = store.connect(tmp_path / "telemetry.db")
    store.init_schema(conn)
    collector.grant_consent(conn)
    instance = collector.Collector(conn)
    monkeypatch.setattr(sampler, "sample_gpu", lambda: dict(sampler._NO_GPU))
    for index, reading in enumerate(readings):
        monkeypatch.setattr(collector.sampler, "sample_system_raw", lambda r=reading: _raw(*r))
        instance.tick_system(T0 + 30 * index, 30.0 * index)
    return conn


def _drain(conn):
    return [row[0] for row in conn.execute("SELECT battery_drain_rate FROM samples ORDER BY ts")]


# --- laptops could never train ------------------------------------------------------------

@pytest.mark.parametrize("readings", [
    [(80.0, 1)] * 30,                                                  # always on mains
    [(80.0 - 0.1 * i, 0) for i in range(30)],                          # always on battery
    [(80.0 - 0.1 * i, 0) for i in range(15)] + [(79.0, 1)] * 15,       # plugged in half way
    [(None, None)] * 30,                                               # no battery at all
])
def test_every_kind_of_pc_keeps_its_baseline(tmp_path, monkeypatch, readings):
    conn = _collect(tmp_path, monkeypatch, readings)
    conn.close()
    path = tmp_path / "telemetry.db"
    clean = analysis.clean_baseline(analysis.load_samples(path), analysis.load_events(path))
    # Only the very first reading, which has nothing to be compared with, may go.
    assert len(clean) == len(readings) - 1


def test_falling_charge_is_recorded_as_drain(tmp_path, monkeypatch):
    conn = _collect(tmp_path, monkeypatch, [(80.0, 0), (79.5, 0), (79.5, 1)])
    assert _drain(conn) == [None, pytest.approx(60.0), 0.0]            # 0.5% in 30 s is 60%/h


def test_readings_recorded_by_the_old_version_are_repaired_once(tmp_path, monkeypatch):
    conn = _collect(tmp_path, monkeypatch, [(80.0, 1), (80.0, 1), (79.5, 0), (79.0, 0)])
    conn.execute("UPDATE samples SET battery_drain_rate = NULL")
    conn.execute("CREATE TRIGGER fix_battery_drain_rate AFTER INSERT ON samples BEGIN SELECT 1; END")

    assert store.repair_battery_rows(conn) == 3
    assert _drain(conn) == [None, 0.0, pytest.approx(60.0), pytest.approx(60.0)]
    assert not conn.execute("SELECT 1 FROM sqlite_master WHERE type='trigger'").fetchall()

    conn.execute("UPDATE samples SET battery_drain_rate = NULL")
    assert store.repair_battery_rows(conn) == 0, "must not rescan the history at every start"


def test_a_pc_without_a_battery_is_left_alone_by_the_repair(tmp_path, monkeypatch):
    conn = _collect(tmp_path, monkeypatch, [(None, None)] * 3)
    before = _drain(conn)
    assert store.repair_battery_rows(conn) == 0
    assert _drain(conn) == before


# --- collection ------------------------------------------------------------------------------

def test_a_clock_set_back_is_waited_out_but_not_forever(tmp_path, monkeypatch):
    conn = _collect(tmp_path, monkeypatch, [(None, None)] * 3)
    instance = collector.Collector(conn)
    behind = T0 - 5 * 86400
    assert instance.clock_is_behind(behind, 0.0)
    assert instance.clock_is_behind(behind + 60, 60.0)
    assert not instance.clock_is_behind(T0 + 90, 90.0), "corrected: collect again"
    assert instance.clock_is_behind(behind, 100.0)
    assert not instance.clock_is_behind(behind, 100.0 + config.CLOCK_GRACE_S)


class _Winreg(types.ModuleType):
    HKEY_CURRENT_USER, KEY_SET_VALUE = 0, 2

    def __init__(self, value):
        super().__init__("winreg")
        self.value = value

    def OpenKey(self, *_):
        from contextlib import nullcontext
        return nullcontext(self)

    def QueryValueEx(self, _key, _name):
        if self.value is None:
            raise FileNotFoundError
        return self.value, 3

    def DeleteValue(self, _key, _name):
        self.value = None


@pytest.mark.skipif(sys.platform != "win32", reason="the registry and supervisor script")
@pytest.mark.parametrize("value, off", [
    (bytes([2]) + bytes(11), False), (bytes([3]) + bytes(11), True), (None, False), (b"", False),
])
def test_startup_switched_off_in_task_manager_is_noticed(monkeypatch, value, off):
    monkeypatch.setitem(sys.modules, "winreg", _Winreg(value))
    monkeypatch.setattr(schedule, "is_registered", lambda: True)
    assert schedule.startup_switched_off() is off
    assert schedule.switch_startup_on()
    assert not schedule.startup_switched_off()


@pytest.mark.skipif(sys.platform != "win32", reason="the registry and supervisor script")
def test_opening_a_moved_copy_repoints_the_supervisor(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "app_dir", lambda: tmp_path / "RCA")
    (tmp_path / "RCA").mkdir()
    old, new = tmp_path / "old" / "RCA-Collector.exe", tmp_path / "new" / "RCA-Collector.exe"
    for exe in (old, new):
        exe.parent.mkdir()
        exe.write_bytes(b"")
    monkeypatch.setattr(schedule, "collector_executable", lambda: new)
    for name in ("register_uninstall_entry", "create_start_menu_shortcut", "_launch_supervisor"):
        monkeypatch.setattr(schedule, name, lambda: True)

    schedule._write_supervisor(old)
    schedule.ensure_supervised()
    assert schedule._supervised_collector() == old, "another working copy owns it"

    old.unlink()
    schedule.ensure_supervised()
    assert schedule._supervised_collector() == new


def test_importing_the_shared_modules_opens_no_log_file(tmp_path):
    import os
    import subprocess
    from pathlib import Path

    env = dict(os.environ, LOCALAPPDATA=str(tmp_path),
               PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    subprocess.run([sys.executable, "-c", "import telemetry.collector, telemetry.sampler"],
                   env=env, check=True, timeout=120)
    assert not list(tmp_path.rglob("*.log"))


# --- reading the store -------------------------------------------------------------------------

def test_excluding_faults_matches_the_plain_definition():
    rng = np.random.default_rng(3)
    stamps = pd.to_datetime(T0 + 30 * np.arange(3000), unit="s", utc=True)
    samples = pd.DataFrame({"timestamp": stamps, "elapsed_ms": 30000.0, "cpu_pct": 1.0})
    events = pd.DataFrame({
        "timestamp": pd.to_datetime(T0 + np.sort(rng.integers(0, 90_000, 6)), unit="s", utc=True),
        "event_id": 41, "provider": "Microsoft-Windows-Kernel-Power", "level": "Critical"})
    keep = [not any(-pd.Timedelta(minutes=60) <= row - fault <= pd.Timedelta(minutes=15)
                    for fault in events["timestamp"]) for row in stamps]
    clean = analysis.clean_baseline(samples, events)
    assert 0 < sum(keep) < len(keep)
    assert list(clean["timestamp"]) == list(stamps[keep])


def test_running_totals_match_a_full_recount(tmp_path, monkeypatch):
    conn = _collect(tmp_path, monkeypatch, [(None, None)] * 20)
    path = tmp_path / "telemetry.db"

    def counted():
        carried = analysis.store_summary(path)
        analysis._HISTORY.clear()
        fresh = analysis.store_summary(path)
        keys = ("samples", "sampling_gaps", "gap_hours", "coverage_pct", "first_ts", "last_ts")
        assert {k: carried[k] for k in keys} == {k: fresh[k] for k in keys}
        return fresh

    assert counted()["samples"] == 20
    conn.execute("INSERT INTO samples (ts, cpu_pct) VALUES (?, 1.0)", (T0 + 7200,))    # a gap
    assert counted()["sampling_gaps"] == 1
    conn.execute("DELETE FROM samples WHERE ts < ?", (T0 + 300,))                       # a purge
    assert counted()["samples"] == 11
    conn.execute("DELETE FROM samples WHERE ts > ?", (T0 + 3600,))                      # last one gone
    assert counted()["sampling_gaps"] == 0


# --- the model ------------------------------------------------------------------------------------

def test_windows_and_batched_scores_are_unchanged(monkeypatch):
    from models import lstm_autoencoder as lstm

    detector = lstm.AnomalyDetector(n_features=3, window_size=12)
    values = np.random.default_rng(0).random((60, 3))
    windows = detector.create_windows(values, stride=2)
    expected = np.array([values[i:i + 12] for i in range(0, 49, 2)], dtype=np.float32)
    assert np.array_equal(windows.numpy(), expected)
    assert detector.create_windows(values[:5]).shape == (0, 12, 3)

    whole = detector._score(windows)
    monkeypatch.setattr(lstm, "SCORE_BATCH", 4)
    assert np.allclose(detector._score(windows), whole, atol=1e-6)


def test_a_channel_that_never_moved_is_neither_learned_nor_reported(tmp_path):
    from sklearn.preprocessing import MinMaxScaler

    from models.lstm_autoencoder import AnomalyDetector

    frame = pd.DataFrame({"cpu_pct": [1.0, 2.0, 3.0], "battery_drain_rate": 0.0})
    assert analysis.varying_features(frame) == ["cpu_pct"]

    # ...and an older model that did learn it is muted rather than trusted.
    detector = AnomalyDetector(n_features=2, window_size=12)
    detector.threshold_per_metric = np.array([0.1, 1e-9])
    names = ["cpu_pct", "battery_drain_rate"]
    engine.save_model_artifact(detector, MinMaxScaler().fit(frame[names].to_numpy()), names,
                               tmp_path / "m.pt")
    loaded, _, _ = engine.load_model_artifact(tmp_path / "m.pt")
    assert loaded.threshold_per_metric[0] == pytest.approx(0.1)
    assert np.isinf(loaded.threshold_per_metric[1])


# --- incidents ---------------------------------------------------------------------------------------

def _frame(count, start=T0):
    return pd.DataFrame({
        "timestamp": pd.to_datetime(start + 30 * np.arange(count), unit="s", utc=True),
        "elapsed_ms": 30000.0})


def _incident(samples, first, last, **extra):
    return analysis.Incident(start=samples["timestamp"].iloc[first], end=samples["timestamp"].iloc[last],
                             trigger="detector", label="x", **extra)


def test_a_short_incident_is_analysed_with_the_readings_before_it():
    samples = _frame(200)
    wide = analysis.with_lead_up(_incident(samples, 100, 105), samples)
    inside = samples["timestamp"].between(wide.start, wide.end).sum()
    assert inside == analysis.ANALYSIS_SAMPLES >= engine.samples_for_causality(5)
    assert wide.end == samples["timestamp"].iloc[105], "the added readings come before it"
    assert wide.duration_minutes == pytest.approx(2.5), "still described as what it was"


def test_the_lead_up_never_crosses_a_break_in_recording():
    samples = pd.concat([_frame(100), _frame(100, T0 + 86400)], ignore_index=True)
    wide = analysis.with_lead_up(_incident(samples, 103, 108), samples)
    assert wide.start == samples["timestamp"].iloc[100]
    assert wide.end > samples["timestamp"].iloc[108], "so it grows forwards instead"
    assert wide.duration_minutes == pytest.approx(2.5), "without looking longer than it was"


def test_brief_mild_incidents_are_not_notable():
    samples = _frame(200)
    assert not _incident(samples, 10, 15, peak=1.2).notable
    assert _incident(samples, 10, 15, peak=8.0).notable
    assert _incident(samples, 10, 60, peak=1.2).notable


class _TwoMetrics:
    """cpu crosses once by chance early on; disk stays over its limit later."""

    def detect(self, frame, columns):
        cpu, disk = np.full(40, 0.2), np.full(40, 0.2)
        cpu[3], disk[20:30] = 9.0, 2.0
        return pd.DataFrame({"cpu_pct_score": cpu, "cpu_pct_is_anomaly": cpu > 1,
                             "disk_write_bps_score": disk, "disk_write_bps_is_anomaly": disk > 1})


def test_one_stray_reading_does_not_make_a_metric_a_suspect():
    frame = _frame(40)
    scores, times, active = engine.detect_anomalies(_TwoMetrics(), frame, ["cpu_pct", "disk_write_bps"])
    assert active == ["disk_write_bps"] and scores == {"disk_write_bps": 2.0}
    assert times["disk_write_bps"] == frame["timestamp"].iloc[20]


# --- causality and ranking ------------------------------------------------------------------------------

def _ar(noise):
    out = np.zeros_like(noise)
    for i in range(1, len(noise)):
        out[i] = 0.6 * out[i - 1] + noise[i]
    return out


def test_unrelated_metrics_are_rarely_linked():
    rng, names = np.random.default_rng(1), list("abcde")
    linked = sum(bool(GrangerAnalyzer(max_lag=5).run(
        pd.DataFrame(_ar(rng.normal(size=(40, 5))), columns=names), names)) for _ in range(40))
    assert linked <= 5, f"{linked} of 40 windows of pure noise produced a cause"


def test_a_real_cause_is_still_found():
    rng, names, found = np.random.default_rng(2), list("abc"), 0
    for _ in range(20):
        series = _ar(rng.normal(size=(60, 3)))
        series[2:, 1] += 0.9 * series[:-2, 0]
        found += ("a", "b") in GrangerAnalyzer(max_lag=5).run(pd.DataFrame(series, columns=names), names)
    assert found >= 17


def test_a_flat_metric_is_skipped_quietly(caplog):
    frame = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 2)), columns=["a", "b"])
    frame["flat"] = 3.0
    analyzer = GrangerAnalyzer(max_lag=2)
    with caplog.at_level(logging.WARNING):
        analyzer.run(frame, ["a", "b", "flat"])
    assert analyzer.pairs_compared == 2 and not caplog.records


def test_one_extreme_metric_does_not_pin_the_score_or_the_wording():
    graph = nx.DiGraph()
    graph.add_edge("a", "b", strength=0.12, lag=1, p_value=0.01)
    now = pd.Timestamp("2026-01-01", tz="UTC")
    ranked = RootCauseRanker().rank(graph, {"a": 1.2, "b": 60.0},
                                    {"a": now, "b": now + pd.Timedelta(minutes=1)})
    assert all(0 <= row["composite_score"] <= 1 for row in ranked)
    assert ranked[0]["metric"] == "a" and ranked[0]["confidence"] == "Weak link"
    by_name = {row["metric"]: row for row in ranked}
    assert by_name["b"]["confidence"] == "No outgoing link"
    assert by_name["b"]["times_over_limit"] == 60.0


# --- what the user is told --------------------------------------------------------------------------------

def test_the_report_never_says_caused_and_uses_this_pcs_time():
    from reporting.report_generator import ReportGenerator

    graph = nx.DiGraph()
    graph.add_edge("disk_write_bps", "cpu_pct", strength=0.4, lag=2)
    when = pd.Timestamp("2026-01-01 12:00", tz="UTC")
    detail = {"confidence": "Moderate link", "components": {}, "times_over_limit": 3.2}
    text = ReportGenerator().generate_report(
        "X", [("disk_write_bps", 0.8, detail), ("cpu_pct", 0.795, detail)], graph,
        {"disk_write_bps": when})
    assert "caused" not in text.lower()
    assert "Disk writes (disk_write_bps) changed first" in text and "1 minute later" in text
    assert analysis.local_time(when) in text
    assert "Too close to call" in text and "not a probability" in text


def test_programs_are_described_by_what_they_stand_out_for():
    text = engine.describe_programs([
        {"name": "game.exe", "avg_cpu_pct": 70.0, "max_rss_bytes": 1e9, "io_bytes": 0},
        {"name": "chrome.exe", "avg_cpu_pct": 5.0, "max_rss_bytes": 6e9, "io_bytes": 1e8},
        {"name": "backup.exe", "avg_cpu_pct": 1.0, "max_rss_bytes": 1e8, "io_bytes": 9e9}])
    assert text == ("game.exe (70% CPU), chrome.exe (6.0 GB memory), "
                    "backup.exe (9.0 GB read and written)")


# --- the window stays responsive ----------------------------------------------------------------------------

def test_a_slow_refresh_does_not_block_the_window(qtbot, monkeypatch):
    from desktop.state import AppState
    from desktop.views.stage1_view import Stage1View

    release, ran_on = threading.Event(), []

    def slow(path, window_size=12):
        ran_on.append(threading.current_thread())
        release.wait(10)
        raise RuntimeError("nothing there")

    monkeypatch.setattr(engine, "baseline_readiness", slow)
    started = time.monotonic()
    view = Stage1View(AppState())
    qtbot.addWidget(view)
    view.request_refresh()
    assert time.monotonic() - started < 5, "the window waited for the read"
    release.set()
    qtbot.waitUntil(lambda: view._refreshing is None, timeout=5000)
    assert ran_on and all(thread is not threading.main_thread() for thread in ran_on)


def test_a_slow_recount_does_not_make_a_live_collector_look_stopped(qtbot, tmp_path, monkeypatch):
    from desktop.views import data_view

    path = tmp_path / "telemetry.db"
    conn = store.connect(path)
    store.init_schema(conn)
    now = int(time.time())
    conn.executemany("INSERT INTO samples (ts) VALUES (?)", [(now - 600,), (now - 570,)])
    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "db_path", lambda: path)
    view = data_view.DataView()
    qtbot.addWidget(view)
    qtbot.waitUntil(lambda: view._refreshing is None, timeout=5000)
    assert "stopped" in view.collection_state.text()

    conn.execute("INSERT INTO samples (ts) VALUES (?)", (now,))
    conn.close()
    view._next_refresh = time.monotonic() + 3600          # the full recount is not due
    view._on_timer()
    assert "Collecting every" in view.collection_state.text()


def test_the_report_is_shown_formatted_and_tabs_have_shortcuts(qtbot):
    from PySide6.QtCore import Qt

    from desktop.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    with qtbot.waitActive(window, timeout=5000):        # shortcuts need the active window
        window.activateWindow()
    window.stage2.report_text.setMarkdown("- **Began:** now")
    assert "**" not in window.stage2.report_text.toPlainText()
    qtbot.keyClick(window, Qt.Key_3, Qt.ControlModifier)
    qtbot.waitUntil(lambda: window.tabs.currentIndex() == 2, timeout=2000)


def test_closing_the_window_asks_running_work_to_stop(qtbot, monkeypatch):
    from desktop import workers
    from desktop.main_window import MainWindow

    stopped = threading.Event()

    class _Long(workers.QThread):
        def run(self):
            while not self.isInterruptionRequested():
                self.msleep(5)
            stopped.set()

    window = MainWindow()
    qtbot.addWidget(window)
    worker = workers.launch(_Long())
    qtbot.waitUntil(worker.isRunning)
    del worker                                            # the only other reference
    window.close()
    assert stopped.wait(5)


def test_sqlite_is_only_ever_used_from_the_thread_that_opened_it(tmp_path, monkeypatch):
    """Views read in the background, so no connection may be shared with them."""
    _collect(tmp_path, monkeypatch, [(None, None)] * 5).close()
    errors = []

    def read():
        try:
            analysis.store_summary(tmp_path / "telemetry.db")
        except sqlite3.Error as exc:
            errors.append(exc)

    threads = [threading.Thread(target=read) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors
