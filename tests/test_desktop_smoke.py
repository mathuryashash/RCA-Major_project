import os
import sys
import pathlib

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from PySide6.QtCore import Qt

from desktop.main_window import MainWindow


def test_main_window_boots(qtbot, monkeypatch):
    # Pin the model state: whether one exists on the developer's machine must
    # not decide whether this test passes.
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=False, reason="No model has been trained yet."))

    window = MainWindow()
    qtbot.addWidget(window)
    # The version rides in the title so a bug report identifies its build.
    from version import __version__

    assert window.windowTitle().startswith("AI-Powered Root Cause Analysis")
    assert __version__ in window.windowTitle()
    assert window.tabs.count() == 4          # Captured Data, Stage 1, Stage 2, Fix Problems
    assert window.tabs.tabText(0) == "Captured Data"
    assert window.state.model_trained is False


def test_stage2_stays_locked_without_a_model(qtbot, monkeypatch):
    """Enabling the stage is not enough: RCA needs a usable model artifact."""
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=False, reason="No model has been trained yet."))

    window = MainWindow()
    qtbot.addWidget(window)
    assert window.stage2.run_button.isEnabled() is False

    window.state.model_trained = True
    window.stage2.set_enabled(True)
    assert window.stage2.run_button.isEnabled() is False
    # isVisible() would be False purely because the window was never shown.
    assert window.stage2.model_warning.isVisibleTo(window.stage2) is True
    assert "Train a model in Stage 1" in window.stage2.model_warning.text()


def test_stage2_unlocks_once_a_model_exists(qtbot, monkeypatch):
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    window = MainWindow()
    qtbot.addWidget(window)
    window.stage2.set_enabled(True)
    assert window.stage2.run_button.isEnabled() is True


def test_stage1_train_button_gated_on_uninterrupted_baseline(qtbot, monkeypatch):
    from pipeline import engine
    from telemetry.analysis import BaselineStatus

    monkeypatch.setattr(engine, "baseline_readiness", lambda path, window_size=12: BaselineStatus(
        clean_samples=100, clean_days=1.0,
        uninterrupted_samples=100, current_run_samples=100, required_samples=2512,
        ready=False, days_remaining=2.0))

    window = MainWindow()
    qtbot.addWidget(window)
    window.stage1.refresh_status()
    assert window.stage1.train_button.isEnabled() is False
    # The countdown now leads with how far along collection is, because a day
    # of "wait" that never visibly moves reads as a stalled application.
    shown = window.stage1.remaining_label.text()
    assert "2.0 days to go" in shown, shown
    assert "% collected" in shown, shown


def test_stage1_train_button_triggers_worker_once_ready(qtbot, monkeypatch):
    import desktop.workers as workers_module
    from pipeline import engine
    from telemetry.analysis import BaselineStatus

    monkeypatch.setattr(engine, "baseline_readiness", lambda path, window_size=12: BaselineStatus(
        clean_samples=8640, clean_days=3.0,
        uninterrupted_samples=8640, current_run_samples=8640, required_samples=2512,
        ready=True, days_remaining=0.0))
    monkeypatch.setattr(workers_module.TrainWorker, "start", lambda self: None)

    window = MainWindow()
    qtbot.addWidget(window)
    window.stage1.refresh_status()
    assert window.stage1.train_button.isEnabled() is True

    qtbot.mouseClick(window.stage1.train_button, Qt.LeftButton)
    assert window.stage1.worker is not None


def test_stage2_unlocks_from_a_model_trained_in_an_earlier_session(qtbot, monkeypatch):
    """Reopening the app must not discard a model that already exists.

    Stage 2 used to unlock only via the model_trained signal, so a model
    trained yesterday left the tab locked until the user retrained today.
    """
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=0.5))

    window = MainWindow()
    qtbot.addWidget(window)

    assert window.state.model_trained is True
    assert window.stage2.run_button.isEnabled() is True


def test_windowed_launch_without_std_handles_gets_valid_ones(tmp_path):
    """A console=False frozen build starts with fds 1 and 2 invalid.

    The packaged app died with 0xC0000409 in Qt6Core about forty seconds in,
    silently, and runs with this in place. Redirecting its output also made
    the crash disappear, so it never reproduced from source or in a console
    build. The mechanism is not established -- it is not a slot exception
    reaching qFatal, since PySide6 measurably survives those.
    """
    import subprocess

    src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    result_path = tmp_path / "result.txt"
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {src!r})\n"
        "for fd in (1, 2):\n"
        "    os.close(fd)\n"
        "sys.stdout = None\n"
        "sys.stderr = None\n"
        "import desktop.main\n"                 # runs _ensure_std_handles on import
        "ok = True\n"
        "for fd in (1, 2):\n"
        "    try:\n"
        "        os.fstat(fd)\n"
        "    except OSError:\n"
        "        ok = False\n"
        "ok = ok and sys.stdout is not None and sys.stderr is not None\n"
        "print('written to a real handle')\n"   # would raise before the fix
        f"open({str(result_path)!r}, 'w').write('ok' if ok else 'bad')\n",
        encoding="utf-8",
    )

    subprocess.run([sys.executable, str(probe)], timeout=300, check=True)
    assert result_path.read_text() == "ok"


def test_unhandled_exceptions_reach_the_collector_log(tmp_path, monkeypatch):
    """A failure in a timer must land on disk, not in the void.

    PySide6 keeps running after an exception in a slot; it prints a traceback
    and carries on. A windowed build has nowhere to print, so a view that
    fails every thirty seconds does so invisibly and merely looks frozen.
    """
    import logging

    from desktop import main as desktop_main

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    handler = _Capture()
    logging.getLogger("desktop").addHandler(handler)
    original = sys.excepthook
    try:
        # The hook chains to whatever it replaced. Pin that to a no-op first:
        # pytest-qt installs a hook that fails the test on any exception it
        # sees, which would flag the one deliberately raised here.
        sys.excepthook = lambda *args: None
        desktop_main._install_crash_logging()
        try:
            raise RuntimeError("timer blew up")
        except RuntimeError:
            sys.excepthook(*sys.exc_info())
    finally:
        sys.excepthook = original
        logging.getLogger("desktop").removeHandler(handler)

    assert any("timer blew up" in text for text in records), records


def test_crash_log_is_not_the_collectors_log_file():
    """Two processes cannot share one RotatingFileHandler on Windows.

    Rollover renames the file, which fails while the collector holds it open,
    and logging swallows that error -- measured, six records written and three
    survive, losing lines from both writers.
    """
    from telemetry import config

    assert config.desktop_log_path() != config.log_path()


def test_workers_do_not_shadow_qthread_start():
    """Assigning to self.start replaces the method that launches the thread.

    InferenceWorker stored the window start as self.start, so worker.start()
    called a Timestamp instead of QThread.start. The click handler raised
    TypeError, no worker ever ran, and Stage 2 sat at 0% looking like a hung
    analysis. Training was unaffected only because its worker takes no such
    argument -- which is exactly how the outage stayed hidden.
    """
    import pandas as pd

    from desktop.workers import DetectIncidentsWorker, InferenceWorker, TrainWorker

    workers = [
        InferenceWorker(24, 5,
                        start=pd.Timestamp("2026-08-01", tz="UTC"),
                        end=pd.Timestamp("2026-08-02", tz="UTC")),
        TrainWorker(5, 12),
        DetectIncidentsWorker(),
    ]
    for worker in workers:
        assert callable(worker.start), f"{type(worker).__name__}.start is not callable"
        assert callable(worker.quit), f"{type(worker).__name__}.quit is not callable"


def test_figures_can_be_opened_full_screen_with_a_legend(qtbot, monkeypatch):
    """Both figures are unreadable in a short tab and need explaining.

    The graph and timeline each carry a caption saying what is drawn, and a
    button that opens the same figure on its own with a close control.
    """
    from matplotlib.figure import Figure
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    window = MainWindow()
    qtbot.addWidget(window)

    from desktop.views import graph_panel

    opened = []
    # exec() would block the test on a modal dialog.
    monkeypatch.setattr(graph_panel._FullScreenFigure, "exec",
                        lambda self: opened.append(self))

    for panel in (window.stage2.graph_view, window.stage2.timeline_view):
        assert panel._legend, "every figure needs a legend explaining it"
        assert panel.expand_button.isEnabled()

        # Nothing plotted yet: expanding must be a no-op, not a crash.
        before = len(opened)
        panel.open_full_screen()
        assert len(opened) == before, "expanding an empty panel must do nothing"

        panel.show_figure(Figure())
        panel.open_full_screen()
        assert len(opened) == before + 1

    assert len(opened) == 2, "both figures must be openable full screen"
    for dialog in opened:
        assert dialog.windowTitle()                      # names what is shown
        assert dialog.isFullScreen()
        buttons = [b.text() for b in dialog.findChildren(type(window.stage2.run_button))]
        assert any("Close" in text for text in buttons), buttons
        # Close here rather than handing these to qtbot: it holds weak
        # references and closes at teardown, by which point Python has already
        # dropped the last reference and the C++ object is gone.
        dialog.close()


def test_root_cause_table_columns_fill_the_panel(qtbot, monkeypatch):
    """The columns huddled at the left, leaving the panel mostly empty."""
    from PySide6.QtWidgets import QHeaderView
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    window = MainWindow()
    qtbot.addWidget(window)
    header = window.stage2.root_cause_table.horizontalHeader()
    assert header.sectionResizeMode(0) == QHeaderView.Stretch


def test_consent_is_asked_in_the_interface_and_gates_collection(qtbot, tmp_path, monkeypatch):
    """Consent could only be given on a command line.

    Someone who opened the desktop app and never read the README was never
    asked, so nothing was ever collected. Declining must also be honoured.
    """
    from PySide6.QtWidgets import QDialog

    from desktop import consent as consent_module
    from telemetry import collector, config, store

    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "db_path", lambda: tmp_path / "telemetry.db")

    monkeypatch.setattr(consent_module.QDialog, "exec", lambda self: QDialog.Rejected)
    assert consent_module.ensure_consent() is False, "declining must not start collection"

    connection = store.connect(tmp_path / "telemetry.db")
    try:
        assert collector.consent_granted(connection) is False
    finally:
        connection.close()

    monkeypatch.setattr(consent_module.QDialog, "exec", lambda self: QDialog.Accepted)
    assert consent_module.ensure_consent() is True

    connection = store.connect(tmp_path / "telemetry.db")
    try:
        assert collector.consent_granted(connection) is True
    finally:
        connection.close()

    # Already granted: no dialog, and still true.
    monkeypatch.setattr(consent_module.QDialog, "exec",
                        lambda self: pytest.fail("must not ask twice"))
    assert consent_module.ensure_consent() is True


def test_disclosure_names_what_is_collected():
    """A consent screen that does not say what it collects is not consent."""
    from desktop.consent import DISCLOSURE

    lowered = DISCLOSURE.lower()
    faults = {"win32": "event log", "darwin": "kernel panic"}.get(sys.platform, "journal")
    for expected in (faults, "process", "network", "30 days", "never recorded"):
        assert expected in lowered, expected


def test_window_carries_the_application_icon(qtbot, monkeypatch):
    """A missing icon is cosmetic and must never stop the app opening."""
    from desktop.branding import app_icon, icon_path
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    assert icon_path().exists(), f"icon missing at {icon_path()}"
    assert not app_icon().isNull()

    window = MainWindow()
    qtbot.addWidget(window)
    assert not window.windowIcon().isNull()


def test_drift_warns_but_does_not_lock_the_stage(qtbot, monkeypatch):
    """One look at an old incident used to disable analysis entirely.

    Drift is measured against whichever window was analysed, so examining any
    older incident reports the model stale -- a property of that window, not
    of the model. Latching the run button off left no way to try a different
    range or lag without retraining first.
    """
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    window = MainWindow()
    qtbot.addWidget(window)
    window.stage2.set_enabled(True)
    assert window.stage2.run_button.isEnabled() is True

    window.stage2._model_stale = True
    window.stage2._apply_model_gate(True)

    assert window.stage2.run_button.isEnabled() is True, "a second run must stay possible"
    assert window.stage2.model_warning.isVisibleTo(window.stage2) is True
    assert "drift" in window.stage2.model_warning.text().lower()


def test_figure_panels_are_not_blank_before_a_run(qtbot, monkeypatch):
    """An untouched web view paints white, which reads as a broken chart."""
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    window = MainWindow()
    qtbot.addWidget(window)
    for panel in (window.stage2.graph_view, window.stage2.timeline_view):
        assert panel._figure is None            # nothing plotted yet
        assert hasattr(panel, "show_placeholder")


def test_full_screen_leaves_the_tab_figure_usable(qtbot, monkeypatch):
    """A matplotlib Figure belongs to exactly one canvas at a time.

    Handing the figure to a full-screen dialog therefore detaches it from the
    canvas in the tab, and without re-attaching afterwards the tab is left
    showing a dead widget. The Plotly version could not have this bug -- it
    wrote a second HTML file -- so the test that covered it had nothing to say
    about the replacement.
    """
    from matplotlib.figure import Figure

    from desktop.views import graph_panel
    from pipeline import engine

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    opened = []
    monkeypatch.setattr(graph_panel._FullScreenFigure, "exec",
                        lambda self: opened.append(self))

    window = MainWindow()
    qtbot.addWidget(window)
    panel = window.stage2.timeline_view

    figure = Figure()
    figure.add_subplot(111).plot([1, 2, 3], [1, 2, 3])
    panel.show_figure(figure)
    first_canvas = panel.canvas
    assert first_canvas is not None

    panel.open_full_screen()
    assert len(opened) == 1

    # Back in the tab: a live canvas, still showing the same figure.
    assert panel.canvas is not None
    assert panel.canvas is not first_canvas, "the tab must get a fresh canvas"
    assert panel.canvas.figure is figure
    for dialog in opened:
        dialog.close()


def test_agreeing_completes_the_install_without_a_command_line(qtbot, tmp_path, monkeypatch):
    """Consent used to leave the user with a PowerShell step to discover.

    Agreeing to continuous collection is agreeing to the thing that makes it
    continuous, so the dialog now finishes the setup -- and says so.
    """
    from desktop import main as desktop_main
    from telemetry import config, schedule

    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "db_path", lambda: tmp_path / "telemetry.db")

    done = []
    monkeypatch.setattr(desktop_main, "ensure_consent", lambda: True, raising=False)
    monkeypatch.setattr(schedule, "start_now", lambda: done.append("start") or True)
    monkeypatch.setattr(schedule, "is_registered", lambda: False)
    monkeypatch.setattr(schedule, "register", lambda: done.append("logon") or True)
    monkeypatch.setattr(schedule, "register_uninstall_entry", lambda: done.append("arp") or True)
    monkeypatch.setattr(schedule, "create_start_menu_shortcut", lambda: done.append("menu") or True)
    monkeypatch.setattr("desktop.consent.ensure_consent", lambda parent=None: True)

    desktop_main._ensure_collector_running()

    # Registered first: a recorder started before that would have nothing to
    # bring it back after a crash until the next logon.
    assert done == ["logon", "arp", "menu", "start"], done


def test_collector_setup_failure_is_logged_not_swallowed(tmp_path, monkeypatch, caplog):
    """A broken consent/schedule wiring must leave a trace in desktop.log.

    Previously this path was a bare ``except Exception: pass`` -- the GUI
    still opened (correct), but a failure to register autostart was
    completely invisible, indistinguishable from the user declining consent.
    """
    import logging

    from desktop import main as desktop_main

    monkeypatch.setattr(
        "desktop.consent.ensure_consent",
        lambda parent=None: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    # The "desktop" logger sets propagate=False (so it never lands in the
    # collector's log file), which also means caplog's root-logger handler
    # never sees it -- attach directly to the logger under test instead.
    logger = logging.getLogger("desktop")
    logger.addHandler(caplog.handler)
    logger.setLevel(logging.ERROR)
    try:
        desktop_main._ensure_collector_running()  # must not raise
    finally:
        logger.removeHandler(caplog.handler)

    assert any("boom" in record.getMessage() or record.exc_info for record in caplog.records), (
        "the exception must be logged, not silently swallowed"
    )


def test_declining_registers_nothing(qtbot, tmp_path, monkeypatch):
    """Declining must leave the machine exactly as it was found."""
    from desktop import main as desktop_main
    from telemetry import config, schedule

    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "db_path", lambda: tmp_path / "telemetry.db")

    touched = []
    for name in ("start_now", "register", "register_uninstall_entry", "create_start_menu_shortcut"):
        monkeypatch.setattr(schedule, name, lambda *a, n=name: touched.append(n) or True)
    monkeypatch.setattr("desktop.consent.ensure_consent", lambda parent=None: False)

    desktop_main._ensure_collector_running()

    assert touched == [], touched


def test_disclosure_states_what_agreeing_registers():
    """Doing more than the dialog says would undermine the consent."""
    from desktop.consent import DISCLOSURE

    lowered = DISCLOSURE.lower()
    setup = {"win32": ("logon", "start menu", "remove"), "darwin": ("login", "launch agent"),
             }.get(sys.platform, ("login", "systemd", "applications menu"))
    for expected in (*setup, "uninstall", "administrator"):
        assert expected in lowered, expected


def test_a_missing_start_menu_shortcut_is_restored_on_launch(qtbot, tmp_path, monkeypatch):
    """Windows deletes shortcuts whose target has gone.

    Replacing the executable -- a rebuild, or extracting a new release over an
    old one -- removes the target long enough to qualify, and the entry
    disappears. An installed application that cannot be found by name is the
    same as an uninstalled one.
    """
    from desktop import main as desktop_main
    from telemetry import config, schedule

    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "db_path", lambda: tmp_path / "telemetry.db")
    monkeypatch.setattr("desktop.consent.ensure_consent", lambda parent=None: True)
    monkeypatch.setattr(schedule, "start_now", lambda: True)

    remade = []
    # Already installed: the logon entry survived, only the shortcut is gone.
    monkeypatch.setattr(schedule, "is_registered", lambda: True)
    monkeypatch.setattr(schedule, "start_menu_shortcut_exists", lambda: False)
    monkeypatch.setattr(schedule, "create_start_menu_shortcut", lambda: remade.append(1) or True)
    monkeypatch.setattr(schedule, "register", lambda: pytest.fail("must not re-register autostart"))

    desktop_main._ensure_collector_running()
    assert remade == [1], "the shortcut should have been put back"

    # Present already: leave it alone.
    remade.clear()
    monkeypatch.setattr(schedule, "start_menu_shortcut_exists", lambda: True)
    desktop_main._ensure_collector_running()
    assert remade == []


def test_window_fits_the_screen_it_opens_on(qtbot, monkeypatch):
    """A fixed 1400x900 does not fit a 1366x768 laptop panel.

    The window opened with its lower edge -- the export buttons and the status
    line -- below the bottom of the screen, unreachable.
    """
    from PySide6.QtCore import QRect
    from pipeline import engine

    from desktop import main_window as mw

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    class _Screen:
        def __init__(self, w, h):
            self._geometry = QRect(0, 0, w, h)

        def availableGeometry(self):
            return self._geometry

    # A common small laptop panel.
    monkeypatch.setattr(mw.QApplication, "primaryScreen", staticmethod(lambda: _Screen(1366, 768)))
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.width() <= 1366 and window.height() <= 768, window.size()

    # A large desktop display: comfortable, not the entire desktop.
    monkeypatch.setattr(mw.QApplication, "primaryScreen", staticmethod(lambda: _Screen(3840, 2160)))
    wide = MainWindow()
    qtbot.addWidget(wide)
    assert wide.width() <= mw.PREFERRED_SIZE[0]
    assert wide.height() <= mw.PREFERRED_SIZE[1]


def test_window_opens_as_a_normal_window_on_a_scaled_laptop(qtbot, monkeypatch):
    """A 1366x768 panel at 125% scaling leaves ~1093x590 usable.

    That is below MINIMUM_SIZE, and the old code maximised there, so on a
    teammate's laptop the app filled the whole screen. It must open as a
    movable window that fits, with content scrolling inside.
    """
    from PySide6.QtCore import QRect
    from pipeline import engine

    from desktop import main_window as mw

    monkeypatch.setattr(engine, "model_status", lambda path: engine.ModelStatus(
        exists=True, age_days=1.0))

    class _Screen:
        def availableGeometry(self):
            return QRect(0, 0, 1093, 590)

    monkeypatch.setattr(mw.QApplication, "primaryScreen", staticmethod(lambda: _Screen()))
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    assert not window.isMaximized() and not window.isFullScreen()
    assert window.width() < 1093 and window.height() < 590, window.size()
    assert window.minimumWidth() <= window.width()
    assert window.minimumHeight() <= window.height()


def test_verdict_banner_states_the_finding_for_every_evidence_case(qtbot):
    """The honesty of this project lived four tabs deep in raw markdown.

    The report refuses to say "root cause" without a surviving edge, but that
    text rendered in a QPlainTextEdit on the fourth tab in the smallest,
    lowest-contrast style in the stylesheet, while the tab that opens by
    default showed four-decimal scores. This asserts the verdict is stated
    where it is read, and that it never claims a cause the evidence lacks.
    """
    from desktop.state import AppState
    from desktop.views.stage2_view import Stage2View

    view = Stage2View(AppState())
    qtbot.addWidget(view)
    leader = [{"metric": "cpu_pct", "rank": 1, "composite_score": 1.0,
               "confidence": "Critical"}]

    view._set_verdict({"causal_support": "supported",
                       "surviving_causal_edges": 6}, leader)
    # isVisibleTo() does not require a shown ancestor, so this fails if
    # setVisible(True) is ever dropped. The previous form was
    # `assert x or True`, which passed whether or not the feature existed.
    assert view.verdict.isVisibleTo(view)
    assert "cpu_pct" in view.verdict.text()
    assert view.verdict.objectName() == "verdictSupported"

    # Every non-supported case must refuse the causal claim in words.
    for support, marker in (
        ("no supported causal chain", "Correlation only"),
        ("pruned by topology", "No causal claim"),
        ("not tested - window too short", "not tested"),
    ):
        view._set_verdict(
            {"causal_support": support, "samples_analysed": 14,
             "samples_needed_for_causality": 17}, leader,
        )
        text = view.verdict.text()
        assert marker.lower() in text.lower(), f"{support}: {text}"
        assert "root cause" not in text.lower(), (
            f"{support} must not claim a root cause: {text}"
        )
        assert view.verdict.objectName() != "verdictSupported"

    # Nothing anomalous is a result, not a blank screen.
    view._set_verdict({"causal_support": None}, [])
    assert "nothing to explain" in view.verdict.text().lower()


def test_no_anomalies_is_reported_as_a_result_not_a_failure(qtbot):
    """A quiet window is success, not an error -- must never say "Failed:".

    InferenceWorker used to route "no anomalies detected" through its
    ``failed`` signal, so the UI displayed "Failed: No anomalies were
    detected in this observed window." A correct, honest null result must
    not be worded or styled like a crash -- that directly contradicts the
    project's own "it says so rather than guessing" claim.
    """
    from desktop.state import AppState
    from desktop.views.stage2_view import Stage2View

    view = Stage2View(AppState())
    qtbot.addWidget(view)

    view._on_empty("No anomalies were detected in this observed window.")

    assert "failed" not in view.status_label.text().lower()
    assert "no anomalies" in view.status_label.text().lower()
    assert "nothing to explain" in view.verdict.text().lower()
    assert view.verdict.objectName() == "verdictUntested"


def test_inference_worker_emits_empty_not_failed_when_quiet(qtbot):
    """The signal contract itself: no anomalies must not use `failed`."""
    from desktop.workers import InferenceWorker

    assert hasattr(InferenceWorker, "empty"), (
        "InferenceWorker needs a dedicated signal for a successful null "
        "result, distinct from `failed`"
    )


def test_results_table_has_an_empty_state_before_any_run(qtbot):
    """Both figure tabs got a placeholder; the default tab did not."""
    from desktop.state import AppState
    from desktop.views.stage2_view import Stage2View

    view = Stage2View(AppState())
    qtbot.addWidget(view)

    assert view.root_cause_table.rowCount() == 1
    assert "appear here" in view.root_cause_table.item(0, 0).text()


def test_the_empty_causal_graph_is_not_a_white_rectangle():
    """The most important honest state must not read as a broken chart.

    The original defect was inheriting the plotting library's white default,
    so "no causal edge survived" rendered as a bright rectangle in a dark
    application. That trap is identical in matplotlib, which also defaults to
    white, so the assertion follows the figure to its new backend.
    """
    import networkx as nx

    from pipeline.visualizations import SURFACE, draw_causal_graph

    def as_hex(rgba):
        return "#%02x%02x%02x" % tuple(int(channel * 255) for channel in rgba[:3])

    figure = draw_causal_graph(nx.DiGraph(), "")
    axes = figure.axes[0]

    assert as_hex(figure.patch.get_facecolor()) == SURFACE
    assert as_hex(axes.get_facecolor()) == SURFACE
    assert "No causal link" in axes.get_title()
    # ...and it must say *why* it is empty, not just that it is.
    assert any("too short" in text.get_text() for text in axes.texts)


def test_a_failed_run_clears_the_previous_verdict(qtbot):
    """A stale verdict is not merely old here, it is false.

    workers.py routes "no anomalies were detected" through the failure path,
    so the commonest benign outcome left the previous run's "Likely root
    cause: X - supported by 6 causal edges" sitting above a failure line.
    """
    from desktop.state import AppState
    from desktop.views.stage2_view import Stage2View

    view = Stage2View(AppState())
    qtbot.addWidget(view)
    view._set_verdict({"causal_support": "supported", "surviving_causal_edges": 6},
                      [{"metric": "cpu_pct", "rank": 1, "composite_score": 1.0}])
    assert "cpu_pct" in view.verdict.text()

    view._on_failed("No anomalies were detected in this observed window.")

    assert view.verdict.text() == "", "a failed run must not leave a verdict up"
    assert not view.verdict.isVisibleTo(view)


def test_the_verdict_sentence_reaches_a_screen_reader(qtbot):
    """setAccessibleName on a QLabel replaces its text for assistive tools.

    QAccessibleDisplay returns accessibleName() in place of the label's text
    when one is set, so naming this "Analysis verdict" announced two words and
    none of the finding.
    """
    from desktop.state import AppState
    from desktop.views.stage2_view import Stage2View

    view = Stage2View(AppState())
    qtbot.addWidget(view)
    view._set_verdict({"causal_support": "no supported causal chain"},
                      [{"metric": "disk_write_bps", "rank": 1, "composite_score": 1.0}])

    assert not view.verdict.accessibleName(), (
        "an accessible name would replace the sentenceitself"
    )
    assert "disk_write_bps" in view.verdict.text()


def test_every_focusable_control_shows_a_focus_indicator(qtbot):
    """WCAG 2.4.7: keyboard focus must be visible on every control.

    A stylesheet background on a widget stops Qt drawing the native focus
    rectangle, so styling one silently removes its indicator. The button pass
    covered QPushButton and missed QCheckBox and QSlider -- the checkbox being
    the Event Log opt-in, the worst one here to leave unindicated.

    Measured by rendering, because reading the stylesheet cannot tell you
    whether Qt honoured the rule. The window must be *activated*: Qt paints
    the :focus pseudo-state only for the active window, so without
    activateWindow() every control reports zero changed pixels and an absent
    indicator is indistinguishable from a working one.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton, QSlider

    from desktop.theme import apply_theme

    apply_theme(QApplication.instance())

    def changed_pixels(widget):
        widget.resize(260, 34)
        qtbot.addWidget(widget)
        widget.show()
        widget.activateWindow()
        widget.raise_()
        QApplication.processEvents()

        widget.clearFocus()
        QApplication.processEvents()
        before, hint_before = widget.grab().toImage(), widget.sizeHint()

        widget.setFocus(Qt.OtherFocusReason)
        QApplication.processEvents()
        after, hint_after = widget.grab().toImage(), widget.sizeHint()

        assert hint_before == hint_after, "focus must not resize the control"
        return sum(
            1
            for y in range(before.height())
            for x in range(before.width())
            if before.pixel(x, y) != after.pixel(x, y)
        )

    for widget in (QCheckBox("Also store Event Log message text"),
                   QSlider(Qt.Horizontal),
                   QPushButton("Run RCA")):
        name = type(widget).__name__
        assert changed_pixels(widget) > 0, f"{name} draws no focus indicator"


def test_collection_can_be_paused_and_resumed_from_the_interface(qtbot, tmp_path, monkeypatch):
    """A tool that records which applications you use needs an off switch.

    The mechanism already existed -- collector and supervisor both poll a stop
    flag -- but it was only reachable by uninstalling, which is not a
    defensible position for software whose case rests on privacy.
    """
    from telemetry import config, schedule
    from desktop.views.data_view import DataView

    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "db_path", lambda: tmp_path / "telemetry.db")
    resumed = []
    monkeypatch.setattr(schedule, "resume_collection",
                        lambda: (resumed.append(1), config.stop_flag_path().unlink(missing_ok=True))[0])

    view = DataView()
    qtbot.addWidget(view)
    assert not schedule.collection_paused()
    assert view.pause_button.text() == "Pause collection"

    view._toggle_collection()
    assert schedule.collection_paused(), "a stop must actually be requested"
    assert config.stop_flag_path().exists()
    assert view.pause_button.text() == "Resume collection"
    assert "30 seconds" in view.collection_state.text(), (
        "the delay before collection really stops must be stated, not glossed"
    )

    view._toggle_collection()
    assert resumed, "resuming must go through the supervisor-aware path"
    assert not schedule.collection_paused()
    assert view.pause_button.text() == "Pause collection"


@pytest.mark.skipif(sys.platform != "win32", reason="the supervisor script")
def test_resuming_restores_supervision_not_just_the_collector(tmp_path, monkeypatch):
    """Pausing ends the supervisor loop as well as the collector.

    Resuming with start_now() alone would bring collection back unsupervised
    until the next logon -- working, but quietly weaker than before the pause.
    """
    from telemetry import config, schedule

    monkeypatch.setattr(config, "app_dir", lambda: tmp_path)
    script = tmp_path / "supervise.ps1"
    script.write_text("# supervisor")
    config.stop_flag_path().touch()

    launched = {}
    monkeypatch.setattr(schedule.subprocess, "Popen",
                        lambda argv, **kw: launched.setdefault("argv", argv))

    assert schedule.resume_collection() is True
    assert not config.stop_flag_path().exists(), "the flag must be lifted"
    assert "supervise.ps1" in " ".join(launched["argv"]), launched["argv"]


def test_the_window_can_render_at_the_minimum_size_it_declares(qtbot):
    """The app set a 1024x640 minimum it could not actually honour.

    Measured before the fix: Stage 2 wanted 1168px of height and the Captured
    Data table 1752px of width, with no scroll area anywhere, so at the
    declared minimum content was clipped with no way to reach it. A header
    label that did not wrap then held the window's own floor at 1155px wide.
    The same arithmetic bites anyone at 150% scaling, where the usable desktop
    shrinks by a third.
    """
    from desktop.main_window import MINIMUM_SIZE, MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    hint = window.minimumSizeHint()
    assert hint.width() <= MINIMUM_SIZE[0], (
        f"window cannot shrink to its own minimum width: {hint.width()} > {MINIMUM_SIZE[0]}"
    )
    assert hint.height() <= MINIMUM_SIZE[1], (
        f"window cannot shrink to its own minimum height: {hint.height()} > {MINIMUM_SIZE[1]}"
    )

    # Every tab must scroll, or oversized content is simply cut off.
    for index in range(window.tabs.count()):
        page = window.tabs.widget(index)
        assert hasattr(page, "setWidgetResizable"), (
            f"tab {index} ({window.tabs.tabText(index)}) is not scrollable"
        )


def _contrast(colour_a: str, colour_b: str) -> float:
    """WCAG relative-luminance contrast ratio between two hex colours."""
    def channel(value: float) -> float:
        value /= 255
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    def luminance(hex_colour: str) -> float:
        h = hex_colour.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)

    first, second = luminance(colour_a), luminance(colour_b)
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def _composite(foreground: str, alpha: float, background: str) -> str:
    f, b = foreground.lstrip("#"), background.lstrip("#")
    return "#%02x%02x%02x" % tuple(
        round(int(f[i:i + 2], 16) * alpha + int(b[i:i + 2], 16) * (1 - alpha))
        for i in (0, 2, 4)
    )


def test_structural_borders_meet_wcag_non_text_contrast():
    """SC 1.4.11: boundaries of user interface components need 3:1.

    Text contrast was never the problem in this theme — body text sits at
    14.64:1 — but every frame, input outline and table border rendered at
    1.32:1, which is very nearly invisible. A design review scored the
    interface 3/10 for accessibility largely on this.

    Row striping is deliberately excluded: alternating row colours are
    decorative, a table is readable without them, and claiming compliance for
    them would be overreach in the opposite direction.
    """
    import re

    from desktop import theme

    alpha = float(re.search(r"BORDER\s*=\s*\"rgba\([^)]*,\s*([\d.]+)\)", 
                            pathlib.Path(theme.__file__).read_text(encoding="utf-8")).group(1))
    border = _composite("#f0f6fc", alpha, theme.SURFACE)
    ratio = _contrast(border, theme.SURFACE)
    assert ratio >= 3.0, f"BORDER renders at {ratio:.2f}:1 against SURFACE, needs 3.0"

    # And the thing that was always fine must stay fine.
    assert _contrast(theme.TEXT, theme.SURFACE) >= 4.5


@pytest.mark.parametrize("advanced", [False, True])
def test_no_nested_scrollbars_on_a_normal_display(qtbot, monkeypatch, advanced):
    """Two scrollbars in the same corner read as the panel sliding under itself.

    Wrapping each tab in a scroll area fixed clipping at small sizes and
    introduced this: the channels table demanded 430px and the two Plotly
    figures ~700px each, so the page overflowed even on a large display and
    grew a second bar beside the ones the tables and figures already have.

    The rule is not "never scroll" -- it is "do not scroll when there is
    clearly room". Below the layout's natural size scrolling is correct, and
    is what keeps the content reachable at all.

    Asserted on sizeHint rather than on scrollbar visibility: what the content
    *asks for* is computed synchronously, while whether a bar is currently
    painted depends on how far the event loop has got, which made this pass
    alone and fail in the full suite.
    """
    from PySide6.QtWidgets import QApplication

    from desktop.main_window import MainWindow
    from desktop.theme import apply_theme
    from telemetry import schedule

    # The tallest honest case: every panel shown, and the startup warning too.
    monkeypatch.setattr(schedule, "startup_switched_off", lambda: True)
    # With the theme the app really uses: its padding adds a third to the height,
    # and without this the result depended on whether an earlier test loaded it.
    apply_theme(QApplication.instance())
    window = MainWindow()
    qtbot.addWidget(window)
    window.advanced_toggle.setChecked(advanced)
    window.show()

    viewport_height = 1000 - 150          # window minus header, tab bar, margins
    for index in range(window.tabs.count()):
        inner = window.tabs.widget(index).widget()
        wanted = inner.sizeHint().height()
        assert wanted <= viewport_height, (
            f"tab '{window.tabs.tabText(index)}' wants {wanted}px on a 1000px-tall "
            f"window, so the page scrolls and puts a second bar beside its own"
        )

    # ...and the content must still be reachable when the window really is small.
    assert window.minimumSizeHint().height() <= 640


def test_every_module_the_figures_need_is_importable():
    """The packaged build excluded matplotlib, then excluded its dependencies.

    Both failures produced an application that launched, ran, and reported
    itself healthy -- and raised ModuleNotFoundError the moment someone drew a
    figure, which no launch-and-look check reaches. The first version of this
    test named three modules by hand and passed while `cycler`, `contourpy`,
    `fonttools` and `kiwisolver` were all still excluded, so it now asks the
    package what it actually needs instead of trusting a list I wrote.
    """
    import importlib
    import importlib.metadata as metadata
    import pathlib as _pathlib

    for module in ("matplotlib", "matplotlib.figure",
                   "matplotlib.backends.backend_qtagg", "networkx"):
        importlib.import_module(module)

    excludes = _pathlib.Path("packaging/excludes.txt").read_text(encoding="utf-8")
    listed = {
        line.strip().lower() for line in excludes.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    required = {"matplotlib", "networkx"}
    for requirement in metadata.requires("matplotlib") or []:
        # "cycler>=0.10" / "pillow>=8; extra == 'test'" -> "cycler" / "pillow"
        if ";" in requirement:
            continue                      # optional extra, not needed to draw
        name = requirement.split(">")[0].split("<")[0].split("=")[0].split("[")[0]
        required.add(name.strip().replace("-", "_").lower())

    collision = required & listed
    assert not collision, (
        f"the packaged build excludes modules the figures need: {sorted(collision)}"
    )


def test_first_run_does_not_tell_a_packaged_user_to_run_python(qtbot, monkeypatch, tmp_path):
    """The first screen a new user sees used to be two ways of saying "broken".

    With no database yet -- the normal state for the first few minutes after
    installing -- Stage 1 showed `python -m telemetry install`, which somebody
    who downloaded a packaged ZIP has no Python to run, beside a raw sqlite
    error string. The installation was working exactly as intended.
    """
    from desktop.state import AppState
    from desktop.views.stage1_view import Stage1View
    from pipeline import engine

    def no_database(*args, **kwargs):
        raise Exception("unable to open database file")

    monkeypatch.setattr(engine, "baseline_readiness", no_database)
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    view = Stage1View(AppState())
    qtbot.addWidget(view)
    view.refresh_status()

    shown = f"{view.remaining_label.text()} {view.status_label.text()}".lower()
    assert "python -m" not in shown, shown
    assert "unable to open database" not in shown, shown
    assert "check back" in shown or "waiting" in shown, shown
    assert view.train_button.isEnabled() is False


def test_the_wait_for_a_baseline_shows_progress(qtbot, monkeypatch):
    """A day of "wait" that never moves looks identical to a stalled app."""
    from desktop.state import AppState
    from desktop.views.stage1_view import Stage1View
    from pipeline import engine
    from telemetry.analysis import BaselineStatus

    monkeypatch.setattr(engine, "baseline_readiness", lambda path, window_size=12: BaselineStatus(
        clean_samples=628, clean_days=0.2,
        uninterrupted_samples=628, current_run_samples=628, required_samples=2512,
        ready=False, days_remaining=0.65, total_windows=500, required_windows=2000))

    view = Stage1View(AppState())
    qtbot.addWidget(view)
    view.refresh_status()

    # 628 of 2,512 is a quarter of the way there, and must be said so.
    assert "25%" in view.remaining_label.text(), view.remaining_label.text()
    # The training progress bar is dedicated to an in-flight training run
    # (see _on_progress); readiness lives in remaining_label's text instead,
    # so a "quarter of the way collected" state must not paint the training
    # bar as 25% done -- that would misread as a run already underway.
    assert view.progress_bar.isVisible() is False


def test_consent_dialog_fits_a_small_screen_with_buttons_visible(qtbot, monkeypatch):
    """The consent text was one tall label; on a 1366x768 laptop at 125%
    scaling the dialog ran off the bottom and hid "Start collecting"."""
    from PySide6.QtCore import QRect

    from desktop import consent

    class _Screen:
        def availableGeometry(self):
            return QRect(0, 0, 1093, 590)

    monkeypatch.setattr(consent.QApplication, "primaryScreen", staticmethod(lambda: _Screen()))
    dialog = consent.ConsentDialog()
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.height() <= 590 and dialog.width() <= 1093, dialog.size()
    # Text scrolls inside; the buttons are outside the scroll area and on screen.
    assert dialog.scroll.verticalScrollBar().maximum() > 0
    assert dialog.buttons.isVisible()
    assert dialog.buttons.geometry().bottom() <= dialog.height()
