"""Regression tests for two review findings.

1. anomaly_detection/ held a divergent copy of AnomalyDetector and an
   "ensemble" that nothing called. The package is gone; there is one detector.

2. GrangerAnalyzer.run() used to swallow every per-pair exception with a
   bare `except Exception: continue` and no logging, making a systemic
   failure (e.g. a statsmodels break) indistinguishable in the UI/report
   from "genuinely no relationship" -- undermining the project's own
   honesty claim that it distinguishes "not tested" from "nothing found".
"""

import logging
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_there_is_exactly_one_detector_implementation():
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "src"
    defined = [path.name for path in source.rglob("*.py")
               if "class AnomalyDetector" in path.read_text(encoding="utf-8")]
    assert defined == ["lstm_autoencoder.py"]


def test_granger_analyzer_logs_pair_failures_instead_of_silently_dropping(caplog, monkeypatch):
    from causal_inference import causal_engine
    from causal_inference.causal_engine import GrangerAnalyzer

    def broken(*args, **kwargs):
        raise RuntimeError("statsmodels changed")

    monkeypatch.setattr(causal_engine, "grangercausalitytests", broken)
    noise = np.random.default_rng(0).normal(size=(30, 2))
    df = pd.DataFrame(noise, columns=["cpu_pct", "mem_pct"])
    analyzer = GrangerAnalyzer(max_lag=2, significance_level=0.05)

    with caplog.at_level(logging.WARNING, logger="causal_inference.causal_engine"):
        result = analyzer.run(df, ["cpu_pct", "mem_pct"])

    assert result == {}
    assert any("Granger test failed" in r.getMessage() for r in caplog.records), (
        "a failed pair-test must leave a trace, or it reads identically to "
        "'this pair truly has no relationship' in the final report"
    )
