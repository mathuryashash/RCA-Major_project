"""Prove that a packaged build can learn and explain.

    RCA-Desktop --self-test <folder>

A build can open its window and still lack a module that training loads halfway
through. This trains on the store in the given folder and explains the worst
incident in it. packaging/try_build.py makes that store and checks the answer;
no readings are made up in here.
"""

import json
import logging
import os
from pathlib import Path

_LOGGER = logging.getLogger("desktop")


def run(folder: str) -> int:
    os.environ["LOCALAPPDATA"] = folder             # every path in the app follows it
    from pipeline import engine
    from telemetry import config

    try:
        model = config.app_dir() / "telemetry_model.pt"
        engine.train_from_real_telemetry(config.db_path(), model, epochs=2)
        found = engine.detect_incidents(config.db_path(), model)
        worst = max(found, key=lambda incident: incident.severity)
        results = engine.run_real_rca(config.db_path(), model, start=worst.start, end=worst.end)
        answer = {"incidents": len(found), "cause": results["root_causes"][0]["metric"]}
    except Exception as exc:  # noqa: BLE001 - any failure at all is the result
        _LOGGER.exception("Self-test failed")
        answer = {"error": repr(exc)}
    # A file, because a windowed build on Windows has nowhere to print to.
    (Path(folder) / "selftest.json").write_text(json.dumps(answer), encoding="utf-8")
    return 1 if "error" in answer else 0
