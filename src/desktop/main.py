"""Desktop app entry point."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_src = os.path.dirname(_here)
if _src not in sys.path:
    sys.path.insert(0, _src)


def _ensure_std_handles() -> None:
    """Give the process somewhere to write before anything tries to.

    A windowed frozen build (``console=False``) starts with no console, so
    file descriptors 1 and 2 are invalid and sys.stdout/sys.stderr are None.
    Without this the packaged application died about forty seconds in with
    0xC0000409 in Qt6Core and no message anywhere; with it, the same build
    runs. Launching the unfixed executable with its output redirected also
    made the crash disappear, which is why it never reproduced from source or
    in a console build.

    The precise mechanism is not established. It is not an exception inside a
    slot: measured, PySide6 keeps running after one, with or without valid
    descriptors. Setting sys.stdout alone does not fix it either -- the
    failure is at the descriptor level, which is why this uses dup2.

    Must run before PySide6 is imported, and before any library that writes a
    warning at import time.
    """
    try:
        devnull = os.open(os.devnull, os.O_RDWR)
    except OSError:                                  # nothing more we can do
        return
    for fd in (1, 2):
        try:
            os.fstat(fd)                             # valid already: leave it
        except OSError:
            try:
                os.dup2(devnull, fd)
            except OSError:
                pass
    if devnull > 2:
        os.close(devnull)
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")           # noqa: SIM115 - process lifetime
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")           # noqa: SIM115 - process lifetime


def _install_crash_logging() -> None:
    """Send unhandled exceptions to a log file rather than nowhere.

    PySide6 does not abort on an exception raised inside a slot -- measured,
    the loop keeps running -- it prints a traceback and carries on. In a
    windowed build there is nothing to print to, so a timer that fails every
    thirty seconds does so invisibly, and the only symptom is a view that
    quietly stops updating.

    Writes to its own file. Sharing collector.log with the collector process
    looked tidier, but rollover renames the file, Windows refuses while the
    other process holds it open, and logging swallows the error -- measured,
    six records written and three survive, from both writers.

    Installed before the Qt and view imports below, so a mispackaged build
    that fails at import time is recorded too. QThread.run() exceptions
    arrive through sys.excepthook, not threading.excepthook; nothing here
    uses threading.Thread.
    """
    import logging

    from telemetry import config, logsetup

    logger = logging.getLogger("desktop")
    if not logger.handlers:
        # The shared packages too: their warnings ("the test itself broke") are
        # what separates a failed analysis from an honest negative one, and in
        # a windowed build they had nowhere to go.
        if logsetup.log_to(config.desktop_log_path(), "desktop", "telemetry",
                           "causal_inference", "pipeline") is None:
            return                      # unwritable profile must not stop the app

    # Stamp the build into the log: a submitted log that does not say which
    # version produced it costs a round trip to find out.
    from version import __version__
    logger.info("RCA Desktop %s starting", __version__)

    previous = sys.excepthook

    def _excepthook(exc_type, exc, tb):
        logger.error("Unhandled exception", exc_info=(exc_type, exc, tb))
        # Chain, so a console build or a source run still prints to the
        # terminal instead of losing the traceback to the log alone.
        previous(exc_type, exc, tb)

    sys.excepthook = _excepthook


_ensure_std_handles()
_install_crash_logging()

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402 - needs valid handles first

from desktop.theme import apply_theme  # noqa: E402
from desktop.main_window import MainWindow  # noqa: E402


def _ensure_collector_running() -> None:
    """Start the collector if it is not already up.

    The Startup-folder entry only fires at logon, so a collector that dies
    mid-session stays dead for the rest of the day and the baseline silently
    stops growing. Launching here is safe and idempotent: the new process
    takes the singleton mutex, and a duplicate exits immediately.

    Collection still requires consent -- this never starts recording on a
    machine where the user has not agreed to it.
    """
    from telemetry import config, schedule, schedule_posix

    from desktop.consent import ensure_consent

    try:
        if not config.WINDOWS and schedule_posix.run_from_a_disk_image():
            QMessageBox.information(
                None, "LocalRCA",
                "Move LocalRCA to your Applications folder first, then open it from there.\n\n"
                "macOS is running it from a temporary place, so recording could not carry on "
                "after you log out. You can look around, but nothing is recorded yet.")
            return

        # Asked in the interface on first run. Previously consent could only be
        # given by running a command, so anyone who opened the app and never
        # read the README was never asked and never collected anything.
        if not ensure_consent():
            return

        # A fresh registration (first run, or re-installing after an
        # uninstall) is a request to collect, so it lifts a stop flag the
        # uninstall left behind. An existing registration keeps the flag: that
        # is a Pause the user asked for, and opening the app must not undo it.
        fresh_install = not schedule.is_registered()
        if fresh_install:
            config.stop_flag_path().unlink(missing_ok=True)

        # Finish the install from here rather than sending the user to a
        # command line. Agreeing to continuous collection is agreeing to the
        # thing that makes it continuous, and the dialog says so; being
        # findable in the Start menu and removable from Add/Remove Programs is
        # what someone who ran an application expects. All three are idempotent
        # and all three are undone by `uninstall`.
        #
        # Registered before anything is started: a recorder started first would
        # run without whatever brings it back after a crash until the next login.
        if fresh_install:
            schedule.register()
            schedule.register_uninstall_entry()
            schedule.create_start_menu_shortcut()
        else:
            # Windows deletes Start menu shortcuts whose target has gone, as
            # part of its own maintenance. Replacing the executable -- a
            # rebuild, or extracting a new release over an old one -- removes
            # the target for long enough to qualify, and the entry silently
            # disappears. The collector repairs this too, because relying on
            # the GUI alone is circular; doing it here as well means a user
            # who launched the app directly does not wait for the next logon.
            schedule.heal_start_menu_shortcut()

        schedule.start_now()
        schedule.ensure_supervised()
    except Exception:  # noqa: BLE001 - the GUI must open regardless
        # Must not be silent: the whole background-collection value prop
        # depends on this succeeding, and a broken consent/schedule import
        # previously failed with zero trace in desktop.log, indistinguishable
        # from the user simply declining consent.
        import logging
        logging.getLogger("desktop").exception(
            "Failed to ensure the collector is running / registered"
        )


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":
        from desktop import selftest

        sys.exit(selftest.run(sys.argv[2]))

    app = QApplication(sys.argv)
    app.setApplicationName("RCA Desktop")
    apply_theme(app)

    _ensure_collector_running()

    window = MainWindow()
    window.show()
    window.fix_view.start()

    code = app.exec()
    from desktop import workers

    for worker in workers.still_running():
        worker.wait(3000)
    if workers.still_running():
        # Mid-epoch or mid-query, with nothing left to show it to. Leaving the
        # normal way would destroy a live thread, which Windows reports as a
        # crash. Files are written atomically, so stopping here loses nothing.
        os._exit(code)
    sys.exit(code)


if __name__ == "__main__":
    main()
