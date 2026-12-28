"""Background workers for training and RCA from the local telemetry store."""

from PySide6.QtCore import QThread, Signal

from pipeline import engine
from telemetry import config

#: Every thread this app has started and that may still be running. Qt aborts
#: the whole process if a QThread object is destroyed mid-run, which is what
#: dropping the last reference in a "finished" handler, or closing the window
#: during an analysis, used to risk.
_LIVE: set = set()


def launch(worker: QThread) -> QThread:
    """Start a worker and hold it until it has really finished."""
    # Pruned here, on the UI thread, and never from the thread's own signal.
    _LIVE.difference_update([w for w in _LIVE if w.isFinished()])
    _LIVE.add(worker)
    worker.start()
    return worker


def still_running() -> list:
    return [worker for worker in _LIVE if worker.isRunning()]


class Cancelled(Exception):
    """The user closed the window; unwind without reporting an error."""


def _reporter(worker):
    """A progress callback that also notices a request to stop."""
    def report(percent: int, message: str) -> None:
        if worker.isInterruptionRequested():
            raise Cancelled()
        worker.progress.emit(percent, message)
    return report


class BackgroundCall(QThread):
    """Run one function off the UI thread and hand back what it returned."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self._function = function

    def run(self):
        try:
            self.done.emit(self._function())
        except Exception as exc:  # noqa: BLE001 - reported to the view
            self.failed.emit(str(exc) or type(exc).__name__)


def model_path():
    """Single definition of where the trained artifact lives."""
    return config.app_dir() / "telemetry_model.pt"


class TrainWorker(QThread):
    """Train only from clean samples collected on this device."""

    progress = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, epochs: int, window_size: int, parent=None):
        super().__init__(parent)
        self.epochs = epochs
        self.window_size = window_size

    def run(self):
        try:
            import time
            started = time.time()
            baseline, features, detector, scaler = engine.train_from_real_telemetry(
                config.db_path(), model_path(),
                epochs=self.epochs, window_size=self.window_size,
                progress=_reporter(self),
            )
            self.progress.emit(100, "Model trained from collected telemetry")
            self.finished_ok.emit((baseline, features, detector, scaler, time.time() - started))
        except Cancelled:
            pass
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class DetectIncidentsWorker(QThread):
    """Find incidents in collected history.

    Scores the model across up to a week of samples, so it must not run on the
    UI thread.
    """

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, lookback_hours: int = 168, parent=None):
        super().__init__(parent)
        self.lookback_hours = lookback_hours

    def run(self):
        try:
            incidents = engine.detect_incidents(
                config.db_path(), model_path(), lookback_hours=self.lookback_hours,
            )
            self.finished_ok.emit(incidents)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class InferenceWorker(QThread):
    """Run RCA over a chosen observed telemetry window."""

    progress = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)
    # A quiet window is a real, successful result -- not an error. Routing it
    # through `failed` made the UI print "Failed: No anomalies were detected",
    # which contradicts the project's own honesty claim ("it says so rather
    # than guessing"): a correct null result should never read as a failure.
    empty = Signal(str)

    def __init__(self, hours: int, max_granger_lag: int, start=None, end=None,
                 trigger: str = "manual", parent=None):
        super().__init__(parent)
        self.hours = hours
        self.max_granger_lag = max_granger_lag
        # Not self.start/self.end: QThread.start is the method that launches
        # the thread, and assigning a Timestamp over it made worker.start()
        # raise "'Timestamp' object is not callable". The exception surfaced
        # in the click handler, so no worker ever ran and the progress bar sat
        # at 0% indefinitely, with the analysis appearing to hang.
        self.window_start = start
        self.window_end = end
        self.trigger = trigger

    def run(self):
        try:
            payload = engine.run_real_rca(
                config.db_path(), model_path(),
                hours=self.hours, max_lag=self.max_granger_lag,
                start=self.window_start, end=self.window_end, trigger=self.trigger,
                progress=_reporter(self),
            )
            if not payload["active_anomalies"]:
                self.empty.emit("No anomalies were detected in this observed window.")
                return
            self.progress.emit(95, "Generating the report …")
            payload["causal_results"]["process_attribution"] = payload["process_attribution"]
            report = engine.generate_reports(
                payload["causal_results"], payload["root_causes"], payload["anomaly_times"], output_dir=str(config.app_dir() / "reports"),
            )
            payload["report"] = report
            self.progress.emit(100, "RCA complete")
            self.finished_ok.emit(payload)
        except Cancelled:
            pass
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
