"""What is slowing the PC down now, and buttons that do something about it."""

import logging
import time
from functools import partial

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from desktop.workers import BackgroundCall, launch, model_path
from remedy import actions, cause, journal
from remedy.programs import Census, biggest, to_slow_down, windows_of
from remedy.watch import CADENCE_S, LABELS, Meter, Watch, amount, is_short, judge
from telemetry import config

_LOGGER = logging.getLogger("desktop")

#: Seconds after an action before judging it: programs take a moment to let go.
SETTLE_S = 20
CHECK_AFTER_S = SETTLE_S + 3 * CADENCE_S
#: Seconds a problem must stay away before background programs get their speed back.
CALM_S = 300
#: How many programs may be slowed down automatically at once.
MAX_AUTOMATIC = 3

_DID = {"slow": "Slowed down", "close": "Closed", "end": "Ended", "wsl": "Shut down",
        "startup": "Stopped starting with Windows:", "temp": "Cleared old temporary files"}
_RESULT = {"fixed": "Back to normal", "helped": "Helped", "no change": "No change",
           "checking": "Checking …", "": "—"}


class FixView(QWidget):
    def __init__(self, state, settings=None):
        super().__init__()
        self.state, self._settings = state, settings
        self._meter, self._census, self._watch = None, Census(), Watch()
        self._programs: list = []
        self._resource = "memory"
        self._cause = cause.Cause("")
        self._busy: set[str] = set()                    # kinds of background work under way
        self._pending: dict[int, dict] = {}             # journal row -> what to compare it with
        self._automatic: dict[int, str] = {}            # journal row -> how to undo it
        self._calm_since: float | None = None
        self._track: dict = {}
        self._temp_bytes: int | None = None
        self._history_stale = False

        layout = QVBoxLayout(self)
        self.headline = QLabel("Taking a first look …")
        self.headline.setObjectName("dataSummaryNeutral")
        self.headline.setWordWrap(True)
        layout.addWidget(self.headline)

        why = QHBoxLayout()
        self.cause_label = QLabel("LocalRCA can also look for what started it.")
        self.cause_label.setWordWrap(True)
        self.cause_button = QPushButton("Find the cause")
        self.cause_button.setToolTip("Look for what led to what in the last 20 minutes of readings.")
        self.cause_button.clicked.connect(self.find_cause)
        why.addWidget(self.cause_label, stretch=1)
        why.addWidget(self.cause_button)
        layout.addLayout(why)

        box = QGroupBox(f"What is using this {'Mac' if config.MACOS else 'PC'}")
        inside = QVBoxLayout(box)
        row = QHBoxLayout()
        self._picker = QButtonGroup(self)
        self.resource_buttons = {}
        for resource, label in LABELS.items():
            button = QPushButton(label)
            button.setCheckable(True)
            button.setObjectName("resourceButton")
            # Not clicked: a screen reader toggles it, which is no click to Qt.
            button.toggled.connect(partial(self._on_picked, resource))
            self._picker.addButton(button)
            self.resource_buttons[resource] = button
            row.addWidget(button)
        # macOS says neither how busy a disk is nor which program is using it.
        self.resource_buttons["disk"].setVisible(not config.MACOS)
        inside.addLayout(row)

        self.table = QTableWidget(0, 3)
        self.table.setAccessibleName("Programs using the most, with what can be done about each")
        self.table.setHorizontalHeaderLabels(["Program", "Using", "What you can do"])
        self._style(self.table, stretch=0, height=238)         # five rows without scrolling
        inside.addWidget(self.table)

        self.space_row = QWidget()
        self.space_row.setObjectName("clear")
        space = QHBoxLayout(self.space_row)
        space.setContentsMargins(0, 0, 0, 0)
        self.space_label = QLabel("")
        self.space_label.setWordWrap(True)
        self.temp_button = QPushButton("Clear old temporary files")
        self.temp_button.clicked.connect(self._clear_temp)
        self.temp_button.setVisible(config.WINDOWS)
        self.storage_button = QPushButton(
            f"Open {config.OS_NAME}{"'" if config.WINDOWS else "'s"} storage settings")
        self.storage_button.setVisible(not config.LINUX)
        self.storage_button.clicked.connect(lambda: actions.open_storage_settings())
        space.addWidget(self.space_label, stretch=1)
        space.addWidget(self.temp_button)
        space.addWidget(self.storage_button)
        inside.addWidget(self.space_row)
        layout.addWidget(box, stretch=1)

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setVisible(False)
        layout.addWidget(self.message)

        self.automatic = QCheckBox(
            "While this app is open, slow down a heavy background program by itself. It never "
            "picks the one you are using, and undoes it when things calm down.")
        self.automatic.setChecked(bool(
            settings is not None and settings.value("automatic_slow_down", False, type=bool)))
        self.automatic.toggled.connect(self._on_automatic_toggled)
        self.automatic.setVisible(actions.CAN_SLOW_DOWN)
        layout.addWidget(self.automatic)

        done = QGroupBox("What was done")
        inside = QVBoxLayout(done)
        self.history = QTableWidget(0, 5)
        self.history.setAccessibleName("Fixes tried so far, and whether each one helped")
        self.history.setHorizontalHeaderLabels(["When", "What", "Before and after", "Result", ""])
        self._style(self.history, stretch=1, height=112)
        inside.addWidget(self.history)
        layout.addWidget(done, stretch=1)

        self.show_resource("memory")
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

    @staticmethod
    def _style(table: QTableWidget, stretch: int, height: int) -> None:
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(stretch, QHeaderView.Stretch)
        header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        table.setMinimumHeight(height)

    @staticmethod
    def _put(table: QTableWidget, row: int, column: int, widget: QWidget | None) -> None:
        """Replace the buttons in a cell, taking the old ones off screen at once.

        Qt only deletes them later. Until then a button for the program that
        was on this row would sit under the pointer, still working.
        """
        old = table.cellWidget(row, column)
        if old is not None:
            old.hide()
            old.setEnabled(False)
        if widget is not None:
            table.setCellWidget(row, column, widget)
        elif old is not None:
            table.removeCellWidget(row, column)

    def _say(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))

    # --- background work ---------------------------------------------------------------------

    def start(self) -> None:
        """Begin watching. Separate from __init__ so opening a window measures nothing."""
        self._background("tidy", self._put_back_leftovers, self._on_tidied)
        self._timer.start(CADENCE_S * 1000)
        self._tick()

    def _background(self, kind: str, function, then) -> bool:
        """Run one thing of each kind at a time, off the UI thread."""
        if kind in self._busy:
            return False
        self._busy.add(kind)

        def work():
            # The answer says which job it belongs to. Asking Qt with sender()
            # gave None whenever the thread was already gone by the time this
            # window got round to its answer, as on a slow start, and that kind
            # of job then counted as busy for good.
            try:
                return kind, then, function(), None
            except Exception as exc:  # noqa: BLE001 - shown or logged by _on_done
                return kind, then, None, exc

        call = BackgroundCall(work)
        call.done.connect(self._on_done)        # a bound method, so it runs on this thread
        launch(call)
        return True

    def _on_done(self, answer) -> None:
        kind, then, result, problem = answer
        self._busy.discard(kind)
        if problem is None:
            then(result)
        else:
            self._on_failed(kind, problem)

    def _on_failed(self, kind: str, problem: Exception) -> None:
        reason = str(problem) or type(problem).__name__
        if not isinstance(problem, actions.Refused):
            _LOGGER.warning("Fix Problems: %s failed: %r", kind, problem)
        if kind in ("act", "cause"):
            self._say(reason)
            self.cause_button.setEnabled(True)
            self._refresh_programs()

    def _tick(self) -> None:
        self._background("read", self._read, self._on_reading)

    def _read(self):
        if self._meter is None:
            self._meter = Meter()
            time.sleep(1.0)                 # CPU and disk are measured between two looks
        self._census.note_foreground()
        return self._meter.read()

    def _on_reading(self, reading) -> None:
        begun = self._watch.add(reading)
        for resource, button in self.resource_buttons.items():
            value = reading.value(resource)
            left = " free" if resource in ("memory", "space") else ""
            button.setText(f"{LABELS[resource]}   {amount(resource, value)}{left}")
        if begun:
            self._suggest(begun[0])
            QApplication.alert(self.window())           # flashes the taskbar, takes no focus
            self.find_cause()
        self._show_headline()
        self._check_pending(reading)
        self._restore_when_calm(reading)
        if self.isVisible() or self._wants_automatic():
            self._refresh_programs()

    def _show_headline(self) -> None:
        trouble = self._watch.headline()
        self.headline.setObjectName("dataSummaryWarn" if trouble else "dataSummaryGood")
        self.headline.setText(
            trouble or "Nothing is running short right now. You can still see what is using the most.")
        self.headline.style().unpolish(self.headline)
        self.headline.style().polish(self.headline)

    def request_refresh(self) -> None:
        self._tick()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._timer.isActive():
            self._refresh_programs()            # not up to ten seconds from now

    # --- the programs ----------------------------------------------------------------------------

    def _on_picked(self, resource: str, on: bool) -> None:
        if on and resource != self._resource:
            self.show_resource(resource)

    def _suggest(self, resource: str) -> None:
        """Switch the list, unless the pointer is on it and about to press something."""
        if not self.table.underMouse() and not (config.MACOS and resource == "disk"):
            self.show_resource(resource)

    def show_resource(self, resource: str, *_) -> None:
        self._resource = resource
        self.resource_buttons[resource].setChecked(True)
        self.table.setVisible(resource != "space")
        self.space_row.setVisible(resource == "space")
        if resource == "space" and not config.WINDOWS:
            self.space_label.setText(
                f"LocalRCA can't free space on {config.OS_NAME}. "
                + ("The storage settings show what is taking it." if config.MACOS
                   else "Your file manager or a disk usage tool shows what is taking it."))
        elif resource == "space":
            self._background("temp", self._measure_temp, self._on_temp_measured)
        self._show_programs()

    def _refresh_programs(self) -> None:
        self._background("programs", self._count_programs, self._on_programs)

    def _count_programs(self):
        """Everything the table needs, worked out here so that drawing it is instant."""
        programs = self._census.take()
        shown = {}
        for resource in ("cpu", "memory", "disk"):
            shown[resource] = []
            for program in self._census.describe(biggest(programs, resource)):
                pids = {process.pid for process in program.processes}
                shown[resource].append((
                    program, bool(windows_of(pids)),
                    not program.protected and actions.startup_entry(program) is not None))
        return programs, shown, journal.track_record()

    def _on_programs(self, found) -> None:
        self._programs, self._shown, self._track = found
        self._show_programs()
        self._maybe_slow_down()

    def _show_programs(self) -> None:
        if self._resource == "space" or not getattr(self, "_shown", None):
            return
        # A redraw replaces the buttons. Doing it under the pointer could turn
        # a click on one program into a click on another.
        if self.table.underMouse() and self.table.rowCount():
            return
        rows = self._shown[self._resource]
        for index in range(len(rows), self.table.rowCount()):
            self._put(self.table, index, 2, None)
        self.table.setRowCount(len(rows))
        for index, (program, has_window, starts) in enumerate(rows):
            name = program.name + ("   (you are using this)" if program.in_use else "")
            helped, checked = self._track.get((program.name, self._resource), (0, 0))
            if checked:
                name += f"\nStopping it helped {helped} of {checked} times"
            self.table.setItem(index, 0, QTableWidgetItem(name))
            using = (f"{program.io_bps / 1e6:.1f} MB/s" if self._resource == "disk"
                     else amount(self._resource, program.uses(self._resource)))
            self.table.setItem(index, 1, QTableWidgetItem(using))
            self._put(self.table, index, 2, self._buttons(program, has_window, starts))
        self.table.resizeRowsToContents()

    def _buttons(self, program, has_window: bool, starts: bool) -> QWidget:
        cell = QWidget()
        cell.setObjectName("clear")
        row = QHBoxLayout(cell)
        row.setContentsMargins(4, 3, 4, 3)
        if program.protected:
            row.addWidget(QLabel(f"Left alone: {program.protected}"))
            row.addStretch(1)
            return cell
        offered = []
        if program.is_wsl:
            offered.append(("Shut down", "wsl"))
        else:
            if self._resource in ("cpu", "disk") and actions.CAN_SLOW_DOWN:
                offered.append(("Slow down", "slow"))
            offered.append(("Close", "close") if has_window else ("End", "end"))
            if starts:
                offered.append(("Don't start with Windows", "startup"))
        for text, action in offered:
            button = QPushButton(text)
            button.setObjectName("rowButton")
            button.setAccessibleName(f"{text}: {program.name}")
            button.clicked.connect(partial(self.act, action, program))
            row.addWidget(button)
        row.addStretch(1)
        return cell

    # --- doing something -----------------------------------------------------------------------------

    _QUESTION = {
        "close": ("Close {name}?", "It is asked to close as if you had clicked its X, so it can "
                                   "offer to save your work."),
        "end": ("End {name}?", "It has no window, so it can't be asked nicely. It stops at once, "
                               "and anything it has not saved is lost." if config.WINDOWS else
                               "It is told to stop, and may not ask first. "
                               "Anything it has not saved can be lost."),
        "wsl": ("Shut down Linux (WSL)?", "Docker and every Linux program stop at once, and "
                                          "anything they have not saved is lost."),
    }

    def _confirm(self, action: str, program) -> bool:
        if action not in self._QUESTION:
            return True                     # slowing down and the startup switch can be undone
        title, detail = self._QUESTION[action]
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Warning)
        dialog.setWindowTitle("LocalRCA")
        dialog.setText(title.format(name=program.name))
        count = len(program.processes)
        dialog.setInformativeText(detail + (f" It has {count} processes." if count > 1 else ""))
        go = dialog.addButton(title.split(" {")[0].split(" Linux")[0], QMessageBox.AcceptRole)
        dialog.setDefaultButton(dialog.addButton("Leave it", QMessageBox.RejectRole))
        dialog.exec()
        return dialog.clickedButton() is go

    def _still_working(self) -> bool:
        if "act" in self._busy:
            self._say("Still busy with the last one. Try again in a moment.")
        return "act" in self._busy

    def act(self, action: str, program, *_) -> None:
        if self._still_working() or not self._confirm(action, program):
            return
        does = {"slow": actions.slow_down, "close": actions.close, "end": actions.end,
                "startup": actions.stop_starting, "wsl": lambda _: actions.shut_down_wsl()}[action]
        self._say(f"Working on {program.name} …")
        # By name: every script is the same python.exe, and they share no record.
        self._perform(action, program.name, partial(does, program))

    def _perform(self, action: str, name: str, function, automatic: bool = False,
                 resource: str = "") -> None:
        resource = resource or self._resource
        before = self._watch.average(resource)
        about = {"resource": resource, "before": before, "was": resource in self._watch.active}
        # Slowing a program down leaves total use as it was, and a startup
        # switch does nothing until the next sign-in: neither has an "after".
        measurable = action in ("close", "end", "wsl", "temp")

        def work():
            done = function()
            row = journal.record(
                resource, name, action, automatic=automatic, cause=self._cause.metric,
                before=before if measurable else None, undo=done.undo,
                result="checking" if measurable and done.finished else "")
            return done, row, about if measurable and done.finished else None

        self._background("act", work, partial(self._on_acted, automatic))

    def _on_acted(self, automatic: bool, outcome) -> None:
        done, row, about = outcome
        self._say(done.message)
        if about is not None:
            about["at"] = time.monotonic()
            self._pending[row] = about
        if automatic and done.undo:
            self._automatic[row] = done.undo
        self._load_history()
        self._refresh_programs()

    def _check_pending(self, reading) -> None:
        """Compare readings from after a fix with those before it, and write that down."""
        for row, about in list(self._pending.items()):
            if reading.at - about["at"] < CHECK_AFTER_S:
                continue
            del self._pending[row]
            resource = about["resource"]
            after = self._watch.average(resource, since=about["at"] + SETTLE_S)
            result = judge(resource, about["before"], after, about["was"], is_short(reading, resource))
            journal.finish(row, after, result)
            self._load_history()

    # --- by itself, only when switched on ---------------------------------------------------------------

    def _wants_automatic(self) -> bool:
        return (actions.CAN_SLOW_DOWN and self.automatic.isChecked() and len(self._automatic) < MAX_AUTOMATIC
                and any(r in self._watch.active for r in ("cpu", "disk")))

    def _maybe_slow_down(self) -> None:
        if not self._wants_automatic() or "act" in self._busy:
            return
        resource = "cpu" if "cpu" in self._watch.active else "disk"
        program = to_slow_down(self._programs, resource)
        if program is None or actions.gives_way(program):
            return
        self._census.describe([program])
        self._perform("slow", program.name, partial(actions.slow_down, program), automatic=True,
                      resource=resource)

    def _restore_when_calm(self, reading) -> None:
        if not self._automatic:
            return
        if any(r in self._watch.active for r in ("cpu", "disk")):
            self._calm_since = None
        elif self._calm_since is None:
            self._calm_since = reading.at
        elif reading.at - self._calm_since >= CALM_S:
            self.restore_automatic()

    def restore_automatic(self) -> None:
        for row, record in list(self._automatic.items()):
            del self._automatic[row]
            actions.undo(record)
            journal.mark_undone(row)
        self._calm_since = None
        self._load_history()

    @staticmethod
    def _put_back_leftovers():
        """Undo what an earlier session slowed down and never got to put back."""
        for row in journal.automatic_not_undone():
            actions.undo(row["undo"])
            journal.mark_undone(row["id"])

    def _on_tidied(self, _) -> None:
        self._load_history()

    def _on_automatic_toggled(self, on: bool) -> None:
        if self._settings is not None:
            self._settings.setValue("automatic_slow_down", on)
        if not on:
            self.restore_automatic()

    def shut_down(self) -> None:
        self._timer.stop()
        if self._automatic:
            self.restore_automatic()

    # --- the cause ------------------------------------------------------------------------------------------

    def find_cause(self, *_) -> None:
        if self._background("cause", lambda: cause.likely_cause(config.db_path(), model_path()),
                            self._on_cause):
            self.cause_button.setEnabled(False)
            self.cause_label.setText("Looking at the last 20 minutes …")

    def _on_cause(self, found) -> None:
        self._cause = found
        self.cause_button.setEnabled(True)
        self.cause_label.setText(found.text)
        # Fix what started it, not what it led to -- but only on evidence.
        if found.resource:
            self._suggest(found.resource)

    # --- the drive -------------------------------------------------------------------------------------------

    @staticmethod
    def _measure_temp() -> int:
        return sum(size for _, size in actions.old_temp_files())

    def _on_temp_measured(self, size: int) -> None:
        self._temp_bytes = size
        self.temp_button.setEnabled(size >= 1e6)
        self.space_label.setText(
            f"Temporary files nothing has touched for {actions.TEMP_AGE_DAYS} days: "
            f"{amount('space', size)}. Windows can also find large files and empty the Recycle Bin.")

    def _clear_temp(self) -> None:
        answer = QMessageBox.question(
            self, "LocalRCA",
            f"Delete {amount('space', self._temp_bytes)} of temporary files that nothing has touched "
            f"for {actions.TEMP_AGE_DAYS} days? This can't be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes and not self._still_working():
            self._perform("temp", "", actions.clear_temp_files)

    # --- the history ----------------------------------------------------------------------------------------

    def _load_history(self) -> None:
        # Asked for again while one is under way, it may already have read the
        # old rows, and "Checking …" would stay on screen for good.
        self._history_stale = not self._background("history", journal.recent, self._show_history)

    def _show_history(self, rows: list[dict]) -> None:
        if self._history_stale:
            self._load_history()
        self.history.setRowCount(len(rows))
        for index, row in enumerate(rows):
            what = f"{_DID.get(row['action'], row['action'])} {row['program'] or ''}".strip()
            if row["automatic"]:
                what += " (by itself)"
            change = "—"
            if row["value_before"] is not None and row["value_after"] is not None:
                free = " free" if row["resource"] in ("memory", "space") else ""
                change = (f"{LABELS[row['resource']]}: {amount(row['resource'], row['value_before'])} → "
                          f"{amount(row['resource'], row['value_after'])}{free}")
            result = "Undone" if row["undone_ts"] else _RESULT.get(row["result"], row["result"])
            if row["result"] == "checking" and row["id"] not in self._pending:
                result = "Not checked"          # the app was closed before it could be
            for column, text in enumerate((
                    time.strftime("%d %b %H:%M", time.localtime(row["ts"])), what, change, result)):
                self.history.setItem(index, column, QTableWidgetItem(text))
            if row["undo"] and not row["undone_ts"]:
                button = QPushButton("Undo")
                button.setObjectName("rowButton")
                button.setAccessibleName(f"Undo: {what}")
                button.clicked.connect(partial(self._undo, row))
                self._put(self.history, index, 4, button)
            else:
                self._put(self.history, index, 4, None)
        self.history.resizeRowsToContents()

    def _undo(self, row: dict, *_) -> None:
        if self._still_working():
            return
        self._automatic.pop(row["id"], None)

        def work():
            message = actions.undo(row["undo"])
            journal.mark_undone(row["id"])
            return message

        self._background("act", work, self._on_undone)

    def _on_undone(self, message: str) -> None:
        self._say(message)
        self._load_history()
        self._refresh_programs()
