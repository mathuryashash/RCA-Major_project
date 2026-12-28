"""Make the source tree importable, and keep tests off the developer's own app.

The database, model and logs live under %LOCALAPPDATA%, and the Advanced switch
in the registry. Without this, opening the main window in a test read whichever
of those the machine happened to have: a layout test passed or failed depending
on whether the person running it had Advanced turned on.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

os.environ["LOCALAPPDATA"] = tempfile.mkdtemp(prefix="localrca-tests-")

# Qt's offscreen platform finds no fonts by itself and draws every character as
# a wide box, so on CI the layout tests measured a window 1050px wide that is
# 602px with the fonts people actually see.
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ["SystemRoot"]) / "Fonts"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _private_settings(request, tmp_path, monkeypatch):
    """Give windows opened by a test their own empty settings."""
    if "qtbot" not in request.fixturenames:
        return
    from PySide6.QtCore import QSettings

    from desktop import main_window

    path = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings", lambda *_: QSettings(path, QSettings.IniFormat))


@pytest.fixture(autouse=True)
def _no_real_service(tmp_path, monkeypatch):
    """Linux and macOS: never register a service on the machine running the tests."""
    from telemetry import schedule_posix

    monkeypatch.setattr(schedule_posix, "startup_dir", lambda: tmp_path / "login")
    monkeypatch.setattr(schedule_posix, "_menu_entry", lambda: tmp_path / "menu" / "localrca.desktop")
    monkeypatch.setattr(schedule_posix, "_run", lambda *argv: False)


@pytest.fixture(autouse=True)
def _finish_background_work(request):
    """Let a view's background read end before the next test patches things."""
    yield
    if "qtbot" in request.fixturenames:
        from desktop import workers

        for worker in workers.still_running():
            worker.requestInterruption()
            worker.wait(10_000)


@pytest.fixture(autouse=True)
def _restore_loggers():
    """Setting up the app's log file also stops propagation, which hides
    warnings from every later test that looks for them."""
    import logging

    loggers = [logging.getLogger(n) for n in ("desktop", "telemetry", "causal_inference", "pipeline")]
    before = [(logger, logger.propagate, list(logger.handlers), logger.level) for logger in loggers]
    yield
    for logger, propagate, handlers, level in before:
        for handler in set(logger.handlers) - set(handlers):
            logger.removeHandler(handler)
            handler.close()
        logger.propagate = propagate
        logger.setLevel(level)
