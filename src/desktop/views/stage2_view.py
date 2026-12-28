"""Run RCA over a selected window of observed local telemetry."""

import pandas as pd
from PySide6.QtCore import QDateTime, Qt
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QFormLayout, QSpinBox,
    QPushButton, QProgressBar, QLabel, QTableWidget, QTableWidgetItem,
    QTabWidget, QFileDialog, QTextEdit, QComboBox, QDateTimeEdit,
    QCheckBox, QHeaderView, QSizePolicy,
)

from desktop.theme import TEXT_MUTED
from desktop.workers import DetectIncidentsWorker, InferenceWorker, launch, model_path
from desktop.views.graph_panel import FigurePanel
from pipeline import engine
from pipeline.visualizations import build_timeline_figure, draw_causal_graph
from telemetry.analysis import METRIC_NAMES, local_time, metric_name

CUSTOM_RANGE = "Custom range …"


class Stage2View(QWidget):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state = state
        self.worker = None
        self.detect_worker = None
        self._last_payload = None
        self._model_stale = False
        layout = QVBoxLayout(self)
        config = QGroupBox("Observed Incident Window")
        self.config_form = form = QFormLayout()

        incident_row = QHBoxLayout()
        self.incident_combo = QComboBox()
        self.incident_combo.setAccessibleName("Incident to analyse")
        self.incident_combo.addItem(CUSTOM_RANGE, None)
        self.incident_combo.currentIndexChanged.connect(self._on_incident_changed)
        self.refresh_button = QPushButton("Find Incidents")
        self.refresh_button.clicked.connect(self._on_refresh_incidents)
        # Recordings are kept a year; looking back was fixed at one week.
        self.period_combo = QComboBox()
        self.period_combo.setAccessibleName("How far back to look")
        for label, days in (("Last 7 days", 7), ("Last 30 days", 30), ("Last 90 days", 90)):
            self.period_combo.addItem(label, days)
        incident_row.addWidget(self.incident_combo, stretch=3)
        incident_row.addWidget(self.period_combo)
        incident_row.addWidget(self.refresh_button, stretch=1)
        form.addRow("Detected incident", incident_row)

        self._incidents = []
        self.show_all = QCheckBox("Also show brief, mild ones")
        self.show_all.setVisible(False)
        self.show_all.toggled.connect(self._fill_incidents)
        form.addRow("", self.show_all)

        # Simple mode's job here is to point at an incident, not to type
        # timestamps or reason about Granger lag. The picker above stays
        # visible either way; these three rows are advanced-only and are
        # tracked by index the same way Stage1View tracks its status rows,
        # since QFormLayout.addRow() has no return value in PySide6.
        self.start_edit = QDateTimeEdit(QDateTime.currentDateTime().addSecs(-24 * 3600))
        self.start_edit.setAccessibleName("Analysis window start")
        self.end_edit = QDateTimeEdit(QDateTime.currentDateTime())
        self.end_edit.setAccessibleName("Analysis window end")
        for edit in (self.start_edit, self.end_edit):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat("yyyy-MM-dd HH:mm")
        form.addRow("Range start", self.start_edit)
        form.addRow("Range end", self.end_edit)

        self.lag_spin = QSpinBox()
        self.lag_spin.setAccessibleName("Granger maximum lag")
        self.lag_spin.setRange(2, 10)
        self.lag_spin.setValue(5)
        self.lag_spin.setToolTip(
            "How many time-steps back Granger causality tests when asking whether "
            "one metric's change explains another's. Higher values catch slower "
            "cause-and-effect delays but need more data before a candidate can be "
            "tested at all."
        )
        form.addRow("Granger Max Lag", self.lag_spin)
        self.advanced_config_rows = [2, 3, 4]  # after the incident picker's two rows

        self.estimate_label = QLabel("—")
        self.estimate_label.setWordWrap(True)
        form.addRow("Estimated analysis time", self.estimate_label)
        # Every input that changes the cost, or whether causality can be
        # tested at all, re-quotes it.
        self.lag_spin.valueChanged.connect(self._refresh_estimate)
        self.start_edit.dateTimeChanged.connect(self._refresh_estimate)
        self.end_edit.dateTimeChanged.connect(self._refresh_estimate)
        config.setLayout(form)
        layout.addWidget(config)

        self.model_warning = QLabel("")
        self.model_warning.setObjectName("warningBanner")
        self.model_warning.setWordWrap(True)
        self.model_warning.setVisible(False)
        layout.addWidget(self.model_warning)

        self.run_button = QPushButton("Run RCA on Collected Telemetry")
        self.run_button.setObjectName("primaryAction")
        self.run_button.clicked.connect(self._on_run_clicked)
        layout.addWidget(self.run_button)
        self.progress_bar = QProgressBar()
        self.status_label = QLabel("")
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        # The verdict, above the tabs, before any number. The evidence section
        # of the report already decides this; it was simply buried four tabs
        # deep while the default view showed a table of four-decimal scores
        # whose own threshold for a meaningful difference is 0.01.
        self.verdict = QLabel("")
        # Named from the start: Qt works out a label's padding when it is first
        # styled, so naming it later coloured the box and lost the padding.
        self.verdict.setObjectName("verdictUntested")
        self.verdict.setWordWrap(True)
        self.verdict.setVisible(False)
        self.verdict.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.verdict)

        self.results_tabs = QTabWidget()
        self.root_cause_table = QTableWidget()
        self.root_cause_table.setColumnCount(6)
        self.root_cause_table.setHorizontalHeaderLabels(["Rank", "Metric", "Score", "Evidence", "Outflow", "Led to"])
        # Fill the panel rather than leaving the columns huddled on the left,
        # and let the last column take the slack.
        header = self.root_cause_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setStretchLastSection(True)
        self.root_cause_table.verticalHeader().setVisible(False)
        self.root_cause_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.root_cause_table.setAccessibleName("Ranked root cause candidates")
        # Both figure tabs got an empty state; the tab that opens by default
        # did not, so before the first run this panel was simply blank.
        self.root_cause_table.setRowCount(1)
        self.root_cause_table.setSpan(0, 0, 1, 6)
        placeholder_item = QTableWidgetItem(
            "Ranked candidates appear here after an analysis."
        )
        # Styled to match the muted, italic empty state used by the other two
        # result tabs (FigurePanel.show_placeholder) -- otherwise this row
        # renders identically to a real result and reads as one.
        placeholder_font = QFont()
        placeholder_font.setItalic(True)
        placeholder_item.setFont(placeholder_font)
        placeholder_item.setForeground(QColor(TEXT_MUTED))
        self.root_cause_table.setItem(0, 0, placeholder_item)
        self.results_tabs.addTab(self.root_cause_table, "Root Causes")

        self.graph_view = FigurePanel(
            title="Causal Graph",
            legend=(
                "Each circle is an anomalous metric; colour runs from red for the "
                "highest-ranked candidate through orange for the rest. An arrow means "
                "Granger causality survived FDR correction and the effect-size floor, "
                "and is labelled with the lag at which it was strongest. "
                "<b>No arrows means no causal link was established</b> — which can be "
                "because none exists, or because the window was too short to test one."
            ),
        )
        self.results_tabs.addTab(self.graph_view, "Causal Graph")
        self.timeline_view = FigurePanel(
            title="Anomaly Timeline",
            legend=(
                "One line per metric, scaled 0–1 so unrelated units can share an axis, "
                "for the five most anomalous metrics. Each red dashed vertical line "
                "marks when that metric first crossed its anomaly threshold; their "
                "left-to-right order is the ordering the root-cause ranking treats as "
                "temporal priority."
            ),
        )
        self.results_tabs.addTab(self.timeline_view, "Anomaly Timeline")
        self.graph_view.show_placeholder(
            "The causal graph appears here after an analysis."
        )
        self.timeline_view.show_placeholder(
            "The anomaly timeline appears here after an analysis."
        )
        self.report_text = QTextEdit()
        self.report_text.setAccessibleName("Incident report")
        self.report_text.setReadOnly(True)
        self.results_tabs.addTab(self.report_text, "Report")
        layout.addWidget(self.results_tabs, stretch=1)
        exports = QHBoxLayout()
        self.export_md_button = QPushButton("Export Markdown Report")
        self.export_json_button = QPushButton("Export JSON Report")
        self.export_md_button.clicked.connect(self._export_md)
        self.export_json_button.clicked.connect(self._export_json)
        exports.addWidget(self.export_md_button)
        exports.addWidget(self.export_json_button)
        layout.addLayout(exports)
        self.set_enabled(False)

    def set_advanced(self, enabled: bool):
        """Hide the raw range/lag inputs and the Score/Outflow columns.

        The incident picker, verdict sentence and Run button stay visible in
        both modes -- picking "what happened" and reading "what's likely
        wrong" is the whole simple-mode task. Score and Outflow are unitless
        internal ranking numbers with no stated scale; Evidence is already in
        plain words, so it alone carries the ranking story in simple mode. The default landing tab also follows the mode:
        a technical reviewer wants the table first, everyone else wants the
        plain-language Report.
        """
        for row in self.advanced_config_rows:
            self.config_form.setRowVisible(row, enabled)
        # Rank=0, Metric=1, Score=2, Evidence=3, Outflow=4, Led to=5.
        self.root_cause_table.setColumnHidden(2, not enabled)
        self.root_cause_table.setColumnHidden(4, not enabled)
        self.results_tabs.setCurrentIndex(3 if not enabled else 0)

    def set_enabled(self, enabled):
        # Only ever called with True after Stage 1 finishes training, so a
        # freshly trained model clears any latched staleness.
        if enabled:
            self._model_stale = False
        self.refresh_button.setEnabled(enabled)
        self._apply_model_gate(enabled)

    def _apply_model_gate(self, stage_enabled: bool):
        """Refuse to run RCA without a usable model.

        A missing model is known cheaply. Drift is only known after a run, so a
        run that reports staleness latches the gate closed until retraining.
        """
        status = engine.model_status(model_path())
        if not status.exists:
            self.model_warning.setText(
                f"RCA unavailable — {status.reason} Train a model in Stage 1 first."
            )
            self.model_warning.setVisible(True)
            self.run_button.setEnabled(False)
            return
        # Warn about drift; do not lock the stage over it. Drift is measured
        # against whichever window was analysed, so examining any older
        # incident reports the model stale -- a property of that window, not
        # of the model. Latching the button off meant one look at last week
        # disabled analysis entirely until a retrain, with no way to try a
        # different range or lag. The report states the caveat on every run.
        if self._model_stale:
            self.model_warning.setText(
                "Model drift detected — reconstruction error on the last window "
                f"passed {engine.STALENESS_RATIO}x its training-time reference. "
                "Results stay usable, but retrain in Stage 1 if the window was "
                "recent. Analysing an older incident often reports this."
            )
            self.model_warning.setVisible(True)
        else:
            self.model_warning.setVisible(False)
        self.run_button.setEnabled(stage_enabled)

    def _on_incident_changed(self):
        """Custom range fields only apply when no detected incident is chosen."""
        incident = self.incident_combo.currentData()
        is_custom = incident is None
        self.start_edit.setEnabled(is_custom)
        self.end_edit.setEnabled(is_custom)
        if incident is not None:
            self.start_edit.setDateTime(QDateTime.fromSecsSinceEpoch(int(incident.start.timestamp())))
            self.end_edit.setDateTime(QDateTime.fromSecsSinceEpoch(int(incident.end.timestamp())))
        self._refresh_estimate()

    def _refresh_estimate(self):
        """Quote the cost of the selected range, and warn when it is too short.

        A window below the Granger floor produces an empty graph for lack of
        data rather than lack of a relationship, which is worth knowing before
        running rather than after reading the report.
        """
        start = pd.Timestamp(self.start_edit.dateTime().toSecsSinceEpoch(), unit="s", tz="UTC")
        end = pd.Timestamp(self.end_edit.dateTime().toSecsSinceEpoch(), unit="s", tz="UTC")
        samples = max(int((end - start).total_seconds() // 30), 0)
        if samples <= 0:
            self.estimate_label.setText("Pick an incident or a range above to see a time estimate.")
            return

        needed = engine.samples_for_causality(self.lag_spin.value())
        text = (
            f"{engine.format_duration(engine.estimate_rca_seconds(samples))} "
            f"(~{samples:,} samples)"
        )
        if samples < needed:
            text += (
                f" — too short to test causality: needs {needed} samples at lag "
                f"{self.lag_spin.value()}, so the graph will be empty"
            )
        self.estimate_label.setText(text)

    def _on_refresh_incidents(self):
        self.refresh_button.setEnabled(False)
        self.status_label.setText("Scanning collected history for incidents …")
        self.detect_worker = DetectIncidentsWorker(self.period_combo.currentData() * 24)
        self.detect_worker.finished_ok.connect(self._on_incidents_found)
        self.detect_worker.failed.connect(self._on_incidents_failed)
        launch(self.detect_worker)

    @staticmethod
    def _describe(incident) -> str:
        """One line that says when, how long, and what stood out."""
        what = incident.label if incident.trigger == "event" else "Unusual activity"
        if incident.peak_metric and incident.peak > 1:
            name = METRIC_NAMES.get(incident.peak_metric, incident.peak_metric)
            what += f": {name.lower() if incident.trigger != 'event' else name} " \
                    f"{incident.peak:.1f}x its limit"
        return f"{local_time(incident.onset, '%d %b %H:%M')}  ·  {incident.duration_minutes:.0f} min  ·  {what}"

    def _on_incidents_found(self, incidents):
        self._incidents = list(incidents)
        minor = sum(not incident.notable for incident in self._incidents)
        self.show_all.setVisible(bool(minor))
        self.show_all.setText(f"Also show {minor} brief, mild one{'s' if minor != 1 else ''}")
        self._fill_incidents()
        self.refresh_button.setEnabled(True)

    def _fill_incidents(self, *_):
        shown = [i for i in self._incidents if self.show_all.isChecked() or i.notable] \
            or self._incidents
        self.incident_combo.blockSignals(True)
        self.incident_combo.clear()
        for incident in shown:
            self.incident_combo.addItem(self._describe(incident), incident)
        self.incident_combo.addItem(CUSTOM_RANGE, None)
        self.incident_combo.blockSignals(False)
        self.incident_combo.setCurrentIndex(0)
        self._on_incident_changed()
        hidden = len(self._incidents) - len(shown)
        self.status_label.setText(
            f"{len(self._incidents)} incident(s) found."
            + (f" Showing the {len(shown)} that lasted or were large." if hidden else "")
            if self._incidents else "No incidents found in this period."
        )

    def _on_incidents_failed(self, message):
        self.status_label.setText(f"Incident scan failed: {message}")
        self.refresh_button.setEnabled(True)

    def _on_run_clicked(self):
        self.run_button.setEnabled(False)
        self.progress_bar.setValue(0)
        incident = self.incident_combo.currentData()
        if incident is not None:
            start, end, trigger = incident.start, incident.end, incident.trigger
        else:
            start = pd.Timestamp(self.start_edit.dateTime().toSecsSinceEpoch(), unit="s", tz="UTC")
            end = pd.Timestamp(self.end_edit.dateTime().toSecsSinceEpoch(), unit="s", tz="UTC")
            trigger = "custom range"
        self.worker = InferenceWorker(24, self.lag_spin.value(), start=start, end=end, trigger=trigger)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.empty.connect(self._on_empty)
        launch(self.worker)

    def _on_progress(self, pct, message):
        self.progress_bar.setValue(pct)
        self.status_label.setText(message)

    def _set_verdict(self, evidence, root_causes, programs: str = ""):
        """State the finding once, in words, before any number is shown.

        Reads the same `causal_support` the report's evidence section uses, so
        the banner and the report cannot disagree -- recomputing the judgement
        here is how they would drift apart.
        """
        support = evidence.get("causal_support")
        leader = metric_name(root_causes[0]["metric"]) if root_causes else None

        if not root_causes:
            style, text = "verdictUntested", (
                "No metric exceeded its anomaly threshold in this window. "
                "There is nothing to explain, which is a result, not a failure."
            )
        elif support == "supported":
            edges = evidence.get("surviving_causal_edges", 0)
            style, text = "verdictSupported", (
                f"Likely root cause: {leader}. {edges} link{'s' if edges != 1 else ''} between "
                f"metrics passed testing: it changed first and helped predict what followed. "
                f"That is evidence, not proof."
            )
        elif support == "only one metric was unusual":
            style, text = "verdictCorrelation", (
                f"Only {leader} was unusual, so there was no second metric to link it to. "
                f"The programs below are the best lead."
            )
        elif support == "not tested - window too short":
            needed = evidence.get("samples_needed_for_causality", 0)
            got = evidence.get("samples_analysed", 0)
            style, text = "verdictUntested", (
                f"Causality was not tested. This window holds {got} samples and "
                f"Granger needs {needed} at this lag, so no pair was compared. "
                f"{leader} deviated first and hardest, but nothing here is "
                f"evidence of cause. Widen the range or lower the max lag."
            )
        elif support == "pruned by topology":
            style, text = "verdictCorrelation", (
                f"No causal claim. Statistically significant links were found and "
                f"then rejected because the subsystem map allows no path in that "
                f"direction — so either they were spurious or the map is "
                f"incomplete. {leader} is the metric that deviated earliest and "
                f"hardest, not a demonstrated cause."
            )
        else:
            style, text = "verdictCorrelation", (
                f"Correlation only. No causal edge survived, so {leader} is the "
                f"metric that deviated earliest and hardest — not a demonstrated "
                f"cause. The scores below rank severity and timing, nothing more."
            )

        if root_causes and programs:
            text += f"\nBusiest programs at the time: {programs}."

        self.verdict.setObjectName(style)
        self.verdict.setText(text)
        # Description, not name. QAccessibleDisplay returns accessibleName() in
        # place of a label's text when one is set, so naming this "Analysis
        # verdict" replaced the entire sentence with a category word -- a
        # screen reader announced two words and none of the finding. The
        # accessibility fix had made the headline feature less accessible.
        self.verdict.setAccessibleDescription("Analysis verdict")
        # Qt does not restyle on an objectName change without this.
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)
        self.verdict.setVisible(True)

    def _on_finished(self, payload):
        self._last_payload = payload
        self.state.last_causal_results = payload["causal_results"]
        self.state.last_root_causes = payload["root_causes"]
        self.state.last_incident_scaled = payload["incident_scaled"]
        self.state.last_anomaly_scores = payload["anomaly_scores"]
        self.state.last_anomaly_times = payload["anomaly_times"]
        self.state.last_report = payload["report"]
        root_causes = payload["root_causes"]
        # Most incidents have no causal chain to show. The programs running at
        # the time are recorded for every one, and used to be four tabs away.
        self._set_verdict(payload.get("evidence", {}), root_causes,
                          engine.describe_programs(payload.get("process_attribution") or []))
        # Clear the placeholder's merged cell before rewriting the table, or
        # the first row keeps spanning all six columns.
        self.root_cause_table.clearSpans()
        self.root_cause_table.setRowCount(len(root_causes))
        for row, rc in enumerate(root_causes):
            values = [str(rc["rank"]), metric_name(rc["metric"]), f"{rc['composite_score']:.2f}", rc["confidence"],
                      f"{rc.get('scores_breakdown', {}).get('causal_outflow', 0):.3f}",
                      ", ".join(rc.get("downstream_effects", [])) or "—"]
            for col, value in enumerate(values):
                self.root_cause_table.setItem(row, col, QTableWidgetItem(value))
        # No resizeColumnsToContents(): the header is in Stretch mode so the
        # columns fill the panel instead of huddling at the left edge.
        graph = payload["causal_results"]["causal_graph"]
        self.graph_view.show_figure(draw_causal_graph(graph, root_causes[0]["metric"] if root_causes else ""))
        self.timeline_view.show_figure(build_timeline_figure(payload["incident_scaled"], payload["anomaly_scores"], payload["anomaly_times"]))
        self.report_text.setMarkdown(payload["report"]["md_report"])
        evidence = payload.get("evidence", {})
        self.status_label.setText(
            f"RCA complete — {evidence.get('surviving_causal_edges', 0)} causal edge(s) "
            f"survived correction, {evidence.get('attributed_processes', 0)} process(es) attributed."
        )
        # Latch the gate closed if this run showed the model has drifted.
        self._model_stale = bool(payload.get("model_stale"))
        self._apply_model_gate(True)

    def _on_failed(self, message):
        # RCA reports progress per stage, so a failure mid-analysis left the
        # bar parked at 40% or 55% -- reading as "still working" beside the
        # failure text.
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Failed: {message}")
        # A verdict from an earlier run is not merely stale here, it is wrong:
        # a genuine failure means this run produced nothing, so the previous
        # run's "Likely root cause: X -- supported by 6 causal edges" must not
        # sit above a failure line. Nothing is a safer thing to say than
        # something untrue.
        self.verdict.setVisible(False)
        self.verdict.clear()
        self._apply_model_gate(True)

    def _on_empty(self, message):
        # No anomaly in the window is a real, honest result, not an error --
        # it must never be styled or worded like one. Previously this path
        # was routed through `failed`, which printed "Failed: No anomalies
        # were detected", directly contradicting the project's own stance
        # that a quiet result is a result, not a failure.
        self.progress_bar.setValue(0)
        self.status_label.setText(message)
        self._set_verdict({"causal_support": None}, [])
        self._apply_model_gate(True)

    def _export_md(self):
        if not self._last_payload:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Markdown Report", "report.md", "Markdown (*.md)")
        if path:
            with open(path, "w", encoding="utf-8") as report:
                report.write(self._last_payload["report"]["md_report"])

    def _export_json(self):
        if not self._last_payload:
            return
        import json
        path, _ = QFileDialog.getSaveFileName(self, "Export JSON Report", "report.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as report:
                json.dump(self._last_payload["report"]["json_report"], report, indent=2, default=str)
