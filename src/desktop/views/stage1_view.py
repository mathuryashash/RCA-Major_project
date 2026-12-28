"""Train a baseline model from collected local telemetry."""

import sys
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout, QSlider,
    QSpinBox, QPushButton, QProgressBar, QPlainTextEdit, QLabel,
)

from desktop.workers import BackgroundCall, TrainWorker, launch, model_path
from pipeline import engine
from telemetry import config
from telemetry.analysis import required_samples


def _slider_with_spinbox(minimum, maximum, default, layout, label, tooltip=None):
    row = QHBoxLayout()
    slider = QSlider(Qt.Horizontal)
    slider.setRange(minimum, maximum)
    slider.setValue(default)
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(default)
    # addRow() is given a QLayout, not a widget, so Qt cannot buddy the label
    # to either control -- both are anonymous to a screen reader without this.
    slider.setAccessibleName(label)
    spin.setAccessibleName(label)
    if tooltip:
        slider.setToolTip(tooltip)
        spin.setToolTip(tooltip)
    slider.valueChanged.connect(spin.setValue)
    spin.valueChanged.connect(slider.setValue)
    row.addWidget(slider, stretch=3)
    row.addWidget(spin, stretch=1)
    layout.addRow(label, row)
    return spin


class Stage1View(QWidget):
    model_trained = Signal()

    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.worker = None
        layout = QVBoxLayout(self)

        info = QLabel(
            "Learns what is normal for this PC from its own clean recordings. Time around "
            "a crash, a disk fault or a break in recording is left out. Breaks are fine: "
            "the pieces between them add up."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        status_box = QGroupBox("Collection Status")
        self.status_form = status_form = QFormLayout()
        # Simple mode's whole answer: one readiness sentence, styled by
        # state, replacing four raw counters that all describe the same
        # underlying "do we have enough clean data" question five different
        # ways (see refresh_status -- this label and remaining_label below
        # are driven from the same readiness object so they cannot disagree).
        self.readiness_label = QLabel("—")
        self.readiness_label.setObjectName("readinessNeutral")
        self.readiness_label.setWordWrap(True)
        status_form.addRow(self.readiness_label)
        self.clean_days_label = QLabel("—")
        self.uninterrupted_label = QLabel("—")
        self.current_run_label = QLabel("—")
        self.remaining_label = QLabel("—")
        self.model_label = QLabel("—")
        # QFormLayout.addRow() returns None in PySide6, so rows are tracked
        # by index (assigned in this order) rather than by return value, and
        # hidden later via setRowVisible().
        status_form.addRow("Clean samples collected", self.clean_days_label)
        status_form.addRow("Longest uninterrupted run", self.uninterrupted_label)
        status_form.addRow("Current unbroken run", self.current_run_label)
        status_form.addRow("Remaining until trainable", self.remaining_label)
        self.advanced_status_rows = [1, 2, 3, 4]  # readiness_label occupies row 0
        status_form.addRow("Current model", self.model_label)
        status_box.setLayout(status_form)
        layout.addWidget(status_box)

        self.params = QGroupBox("Training Parameters")
        form = QFormLayout()
        self.epochs_spin = _slider_with_spinbox(
            1, 30, 5, form, "LSTM Training Epochs",
            tooltip="How many full passes the model makes over your collected "
            "telemetry. More epochs fit the data more closely but take longer "
            "and risk memorising noise instead of your machine's normal pattern.",
        )
        self.window_size_spin = _slider_with_spinbox(
            6, 60, 12, form, "LSTM Window Size (samples)",
            tooltip="How many consecutive 30-second samples the model looks at "
            "together when learning what 'normal' looks like. Larger windows "
            "catch slower-building problems but need more uninterrupted history "
            "to train on.",
        )
        # Both settings change how long training takes, so the cost of a choice
        # should be visible before making it rather than discovered afterwards.
        self.estimate_label = QLabel("—")
        form.addRow("Estimated training time", self.estimate_label)
        # Window size changes how many training windows the history yields, so
        # re-evaluate the gate immediately rather than at the next 30s tick.
        self.window_size_spin.valueChanged.connect(self.request_refresh)
        self.epochs_spin.valueChanged.connect(self._refresh_estimate)
        self.params.setLayout(form)
        layout.addWidget(self.params)

        self.train_button = QPushButton("Train from Clean Collected Telemetry")
        self.train_button.setObjectName("primaryAction")
        self.train_button.clicked.connect(self._on_train_clicked)
        layout.addWidget(self.train_button)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        # Dedicated to training only now (readiness % lives in remaining_label
        # as text) -- hidden until a run starts so an idle 0% bar doesn't sit
        # beside "ready to train" implying something is stalled.
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        self.status_label = QLabel("")
        layout.addWidget(self.status_label)
        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        # Hidden until training actually produces output: an empty black box
        # occupying a third of the tab before the button has even been
        # clicked reads as dead space, not as "nothing has happened yet".
        self.log_console.setVisible(False)
        layout.addWidget(self.log_console, stretch=1)

        self._refreshing = None
        self._refresh_again = False
        self._next_refresh = 0.0
        self.set_advanced(bool(state.advanced_mode))
        self.request_refresh()
        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._on_timer)
        self._status_timer.start(30_000)

    def set_advanced(self, enabled: bool):
        """Hide the raw per-sample counters and ML hyperparameters.

        The readiness sentence, model-freshness row, and the train button
        itself stay visible in both modes -- an average user still needs to
        know "can I train" and "did it work", they just don't need four
        overlapping sample counts or a window-size slider to get there.
        """
        for row in self.advanced_status_rows:
            self.status_form.setRowVisible(row, enabled)
        self.params.setVisible(enabled)

    @staticmethod
    def _repolish(widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _refresh_estimate(self):
        """Quote the cost of the current settings.

        Calibrated by the last real run on this machine, so the first quote
        uses built-in constants and later ones use measured ones.
        """
        windows = getattr(self, "_total_windows", 0)
        if not windows:
            self.estimate_label.setText("—")
            return
        seconds = engine.estimate_training_seconds(
            windows, self.window_size_spin.value(), self.epochs_spin.value(),
        )
        self.estimate_label.setText(
            f"{engine.format_duration(seconds)}  ({windows:,} windows × "
            f"{self.epochs_spin.value()} epochs)"
        )

    def _on_timer(self):
        if time.monotonic() >= self._next_refresh:
            self.request_refresh()

    def request_refresh(self, *_):
        """Work out readiness off the UI thread, then show it.

        It reads the whole history. On the UI thread that froze the window for
        longer every week the collector ran, every thirty seconds.
        """
        if self._refreshing is not None:
            self._refresh_again = True      # e.g. the window size moved meanwhile
            return
        window_size = self.window_size_spin.value()
        self._refresh_started = time.monotonic()
        call = BackgroundCall(
            lambda: engine.baseline_readiness(config.db_path(), window_size=window_size))
        # Bound methods, not lambdas: Qt drops these when the view is destroyed
        # and runs them on the view's own thread.
        call.done.connect(self._on_refreshed)
        call.failed.connect(self._on_refresh_failed)
        self._refreshing = launch(call)

    def _on_refreshed(self, readiness):
        self._show_readiness(readiness)
        self._refresh_finished()

    def _on_refresh_failed(self, reason: str):
        self._show_no_data(reason)
        self._refresh_finished()

    def _refresh_finished(self):
        self._refreshing = None
        # Never spend more than about a twentieth of the time refreshing.
        took = time.monotonic() - self._refresh_started
        self._next_refresh = time.monotonic() + 20 * took
        if self._refresh_again:
            self._refresh_again = False
            self.request_refresh()

    def refresh_status(self):
        """The same, waiting for the answer."""
        try:
            # Readiness must be judged at the window size training will use.
            # Evaluating the default while training used the slider let the
            # gate open on a configuration that then failed.
            readiness = engine.baseline_readiness(
                config.db_path(), window_size=self.window_size_spin.value()
            )
        except Exception as exc:  # noqa: BLE001 - no collector yet is a normal state
            self._show_no_data(str(exc))
        else:
            self._show_readiness(readiness)

    def _show_no_data(self, reason: str):
        """Nothing readable yet: the normal state just after installing."""
        # This is the first thing a new user sees, and it used to be the
        # worst: an instruction to run `python -m telemetry install`, which
        # someone who downloaded a packaged ZIP has no Python to run, sat
        # beside a raw sqlite error string. Two ways of saying "broken" to
        # a person whose installation is working exactly as intended.
        self.clean_days_label.setText("nothing collected yet")
        self.uninterrupted_label.setText("—")
        self.current_run_label.setText("—")
        if getattr(sys, "frozen", False):
            self.remaining_label.setText(
                "Collection starts on its own — check back after about half a day of use."
            )
            self.status_label.setText(
                "Waiting for the first samples. The collector runs in the "
                "background and needs about "
                f"{required_samples() * config.SYSTEM_CADENCE_S / 3600:.0f} hours of "
                "ordinary use before there is enough to learn from."
            )
            self.readiness_label.setObjectName("readinessNeutral")
            self.readiness_label.setText(
                "\U0001F7E1 Not ready yet — LocalRCA needs about half a day of "
                "quiet background use before it has enough to learn from."
            )
        else:
            self.remaining_label.setText(
                "start the collector:  python -m telemetry install"
            )
            self.status_label.setText(f"No database yet ({reason})")
            self.readiness_label.setObjectName("readinessNeutral")
            self.readiness_label.setText("Collector not started yet.")
        self._repolish(self.readiness_label)
        self.train_button.setEnabled(False)

    def _show_readiness(self, readiness):
        self.clean_days_label.setText(
            f"{readiness.clean_samples:,} samples ({readiness.clean_days:.2f} days)"
        )
        self.uninterrupted_label.setText(
            f"{readiness.uninterrupted_samples:,} / {readiness.required_samples:,} samples needed"
        )
        # The countdown tracks this run, not the longest: an earlier, longer
        # segment is closed and can never reach the threshold.
        self.current_run_label.setText(
            f"{readiness.current_run_samples:,} / {readiness.required_samples:,} samples"
        )
        # A percentage, not just a countdown. The first day of this application
        # is otherwise a screen that says "wait" and never visibly moves, which
        # is indistinguishable from one that has stopped working.
        #
        # Counted in training windows, which is what opens the gate. It used to
        # track the current unbroken run, so each sleep or restart sent it back
        # to 0% beside a countdown that had not moved.
        share = min(100.0, 100.0 * readiness.total_windows / max(readiness.required_windows, 1))

        if readiness.ready:
            self.remaining_label.setText("ready to train")
            self.readiness_label.setObjectName("readinessGood")
            self.readiness_label.setText(
                "\U0001F7E2 Ready to train — you have enough clean history to "
                "build a baseline."
            )
        elif readiness.hours_remaining < 24:
            self.remaining_label.setText(
                f"{share:.0f}% collected — about {readiness.hours_remaining:.1f} "
                f"hours to go"
            )
            self.readiness_label.setObjectName("readinessNeutral")
            self.readiness_label.setText(
                f"\U0001F7E1 {share:.0f}% of the way there — about "
                f"{readiness.hours_remaining:.1f} hours of normal use left."
            )
        else:
            self.remaining_label.setText(
                f"{share:.0f}% collected — about {readiness.days_remaining:.1f} "
                f"days to go"
            )
            self.readiness_label.setObjectName("readinessNeutral")
            self.readiness_label.setText(
                f"\U0001F7E1 {share:.0f}% of the way there — about "
                f"{readiness.days_remaining:.1f} days of normal use left."
            )
        self._repolish(self.readiness_label)

        self._total_windows = readiness.total_windows
        self._refresh_estimate()

        status = engine.model_status(model_path())
        if not status.exists:
            self.model_label.setText(status.reason or "none")
        elif status.age_days is not None:
            self.model_label.setText(f"trained {status.age_days:.1f} days ago")
        else:
            self.model_label.setText("trained")

        # Training rejects fragmented history, so the button follows the
        # uninterrupted figure rather than the total.
        self.train_button.setEnabled(readiness.ready and self.worker is None)

    def _on_train_clicked(self):
        self.train_button.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.state.training_epochs = self.epochs_spin.value()
        self.state.window_size = self.window_size_spin.value()
        self.worker = TrainWorker(self.state.training_epochs, self.state.window_size)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        launch(self.worker)

    def _on_progress(self, pct, message):
        self.log_console.setVisible(True)
        self.progress_bar.setValue(pct)
        self.status_label.setText(message)
        self.log_console.appendPlainText(f"[{pct:3d}%] {message}")

    def _on_finished(self, payload):
        baseline, features, detector, scaler, elapsed = payload
        self.state.normal_df = baseline
        self.state.feat_cols = features
        self.state.detector = detector
        self.state.scaler = scaler
        self.state.model_trained = True
        self.log_console.appendPlainText(f"Trained in {elapsed:.1f}s from {len(baseline):,} clean samples and {len(features)} features.")
        self.worker = None
        self.request_refresh()
        self.model_trained.emit()

    def _on_failed(self, message):
        self.log_console.setVisible(True)
        self.status_label.setText(f"Failed: {message}")
        self.log_console.appendPlainText(f"ERROR: {message}")
        self.worker = None
        self.request_refresh()
