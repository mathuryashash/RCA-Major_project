"""Write an RCA result as a Markdown report a non-specialist can read."""

from datetime import datetime
from typing import Dict, List, Tuple

import networkx as nx

from telemetry import config
from telemetry.analysis import local_time, metric_name


def _delay(lag) -> str:
    """A lag in samples as the time it stands for."""
    if not lag:
        return "shortly"
    seconds = int(lag) * config.SYSTEM_CADENCE_S
    return f"{seconds} seconds" if seconds < 60 else f"{seconds / 60:g} minute{'s' if seconds != 60 else ''}"


class ReportGenerator:
    def generate_report(self,
                        incident_id: str,
                        ranked_candidates: List[Tuple[str, float, Dict]],
                        causal_graph: nx.DiGraph,
                        anomaly_times: Dict[str, datetime]) -> str:
        """The report for one incident. Every claim is worded to its evidence.

        Granger causality shows that one series changed first and helped
        predict another. That is worth reporting and is not proof, so nothing
        here says that one metric "caused" another.
        """
        if not ranked_candidates:
            return "No anomalies detected or no causal relationships found."

        top, score, detail = ranked_candidates[0]
        edges = sorted(causal_graph.edges(data=True), key=lambda e: -(e[2].get("strength") or 0)) \
            if causal_graph is not None else []
        began = local_time(anomaly_times[top]) if anomaly_times.get(top) is not None else "unknown"

        report = [
            f"# Incident {incident_id}",
            f"**Report made:** {datetime.now():%Y-%m-%d %H:%M} (this PC's time)",
            "",
            "## Summary",
        ]
        if edges:
            report += [
                f"- **Most likely starting point:** {metric_name(top)}",
                f"- **Evidence:** {(detail.get('confidence') or 'causal link').lower()}",
            ]
        else:
            report += [
                f"- **Most unusual metric:** {metric_name(top)}",
                "- **No causal evidence.** No link between metrics survived testing, so this is "
                "what deviated earliest and hardest, not a cause.",
            ]
        report += [
            f"- **Began:** {began}",
            f"- **Ranking score:** {score:.2f} out of 1. It orders the candidates in this one "
            "incident. It is not a probability of being right.",
        ]
        if len(ranked_candidates) > 1 and abs(score - ranked_candidates[1][1]) < 0.01:
            report.append(
                f"- **Too close to call:** {metric_name(ranked_candidates[1][0])} scores "
                f"{ranked_candidates[1][1]:.2f}, so the order of these two is arbitrary."
            )

        report += ["", "## What led to what"]
        if edges:
            report += [
                f"- {metric_name(cause)} changed first, and {metric_name(effect)} followed about "
                f"{_delay(data.get('lag'))} later (effect size {data.get('strength') or 0:.2f})"
                for cause, effect, data in edges
            ]
            report += ["", "The first metric's past helped predict the second. That is evidence of "
                           "influence, but something not measured here could have driven both."]
        else:
            report.append("- No order between the metrics could be established.")

        parts = detail.get("components", {})
        over = detail.get("times_over_limit")
        report += [
            "",
            f"## Why {metric_name(top)} ranks first",
            "Each is from 0 to 1, relative to the other metrics in this incident.",
            "",
            f"- **Early:** {parts.get('temporal_priority', 0.0):.2f}",
            f"- **Leads to others:** {parts.get('causal_outflow', 0.0):.2f}",
            f"- **Not led by others:** {parts.get('causal_inflow', 0.0):.2f}",
            f"- **Severity:** {parts.get('anomaly_severity', 0.0):.2f}"
            + (f" ({over:.1f} times its normal limit)" if over else ""),
        ]
        if len(ranked_candidates) > 1:
            report += ["", "## Other candidates"]
            report += [f"{place}. {metric_name(name)}, score {other:.2f}"
                       for place, (name, other, _) in enumerate(ranked_candidates[1:4], start=2)]
        return "\n".join(report)
