"""Ask the causal engine about the last twenty minutes, to aim the fixes."""

import time
from dataclasses import dataclass

import pandas as pd

from pipeline import engine
from telemetry.analysis import ANALYSIS_SAMPLES, latest_sample_ts, metric_name
from telemetry import config

from .watch import RESOURCE_OF


@dataclass(frozen=True)
class Cause:
    text: str
    metric: str = ""
    resource: str = ""                  # only when the evidence supports it


def likely_cause(db_path, model_path) -> Cause:
    if not engine.model_status(model_path).exists:
        return Cause("Train a model first (tab 1) and LocalRCA can also look for the cause.")
    latest = latest_sample_ts(db_path)
    if latest is None or time.time() - latest > 5 * config.SYSTEM_CADENCE_S:
        return Cause("Recording is off, so there are no fresh readings to find a cause in.")
    end = pd.Timestamp(latest, unit="s", tz="UTC")
    start = end - pd.Timedelta(seconds=ANALYSIS_SAMPLES * config.SYSTEM_CADENCE_S)
    try:
        found = engine.run_real_rca(db_path, model_path, start=start, end=end, trigger="live")
    except ValueError:
        return Cause("Recording has only just restarted. Give it a few minutes, then try again.")
    ranked = found["root_causes"]
    if not ranked:
        return Cause("Nothing in the last 20 minutes was unusual for this PC.")
    top = ranked[0]
    name = metric_name(top["metric"])
    if found["evidence"].get("causal_support") == "supported":
        return Cause(f"Likely starting point: {name} ({top['confidence'].lower()}). "
                     "It changed first and helped predict the rest.",
                     top["metric"], RESOURCE_OF.get(top["metric"], ""))
    return Cause(f"{name} was the most unusual reading in the last 20 minutes, but nothing "
                 "shows what led to what.", top["metric"])
