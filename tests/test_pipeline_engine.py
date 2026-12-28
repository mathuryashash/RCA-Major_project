import os
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from causal_inference.dynamic_graph import DynamicGraphGenerator
from models.lstm_autoencoder import AnomalyDetector
from pipeline import engine


def _telemetry_frame(rows=80):
    timestamps = pd.date_range("2026-07-01", periods=rows, freq="30s", tz="UTC")
    return pd.DataFrame({
        "timestamp": timestamps,
        "cpu_pct": np.linspace(10, 30, rows),
        "mem_pct": np.linspace(40, 50, rows),
        "disk_busy_pct": np.linspace(1, 5, rows),
    })


def test_preprocess_scales_observed_values_to_unit_range():
    baseline = _telemetry_frame()
    incident = _telemetry_frame()
    features = ["cpu_pct", "mem_pct", "disk_busy_pct"]
    normal_scaled, incident_scaled, _scaler = engine.preprocess(baseline, incident, features)
    assert normal_scaled.min() >= 0.0
    assert normal_scaled.max() <= 1.0
    assert list(incident_scaled.columns)[0] == "timestamp"


def test_model_artifact_preserves_feature_order_and_thresholds(tmp_path):
    features = ["cpu_pct", "mem_pct", "disk_busy_pct"]
    scaler = MinMaxScaler().fit(_telemetry_frame()[features])
    detector = AnomalyDetector(n_features=len(features), window_size=6)
    detector.threshold_per_metric = np.array([0.1, 0.2, 0.3])
    path = tmp_path / "telemetry_model.pt"
    engine.save_model_artifact(detector, scaler, features, path)
    loaded, loaded_scaler, loaded_features = engine.load_model_artifact(path)
    assert loaded_features == features
    assert loaded.window_size == 6
    assert np.allclose(loaded.threshold_per_metric, detector.threshold_per_metric)
    assert loaded_scaler.n_features_in_ == len(features)


def test_static_topology_prunes_impossible_edges():
    graph = DynamicGraphGenerator()
    assert graph.is_path_possible("cpu_pct", "disk_busy_pct")
    assert not graph.is_path_possible("disk_busy_pct", "cpu_pct")


def test_training_reports_every_epoch(tmp_path):
    """Training is the longest thing the app does and every epoch looks alike.

    Without a per-epoch callback the progress bar sat at one value for the
    whole fit, which reads as a hang rather than as work.
    """
    import numpy as np

    from models.lstm_autoencoder import AnomalyDetector

    detector = AnomalyDetector(n_features=2, window_size=5)
    seen = []
    detector.train(
        np.random.rand(200, 2).astype(np.float32),
        epochs=3,
        checkpoint_path=tmp_path / "model.pt",
        on_epoch=lambda done, total, train_loss, val_loss: seen.append((done, total)),
    )

    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_training_estimate_scales_with_the_settings_that_drive_it():
    """The quote must move when the inputs that cost time move."""
    from pipeline import engine

    base = engine.estimate_training_seconds(1700, 12, 5, cold_start=False)
    assert engine.estimate_training_seconds(1700, 12, 20, cold_start=False) > base
    assert engine.estimate_training_seconds(1700, 60, 5, cold_start=False) > base
    assert engine.estimate_training_seconds(5000, 12, 5, cold_start=False) > base
    # Torch pulls in Dynamo on first use, which is not free.
    assert engine.estimate_training_seconds(1700, 12, 5, cold_start=True) > base


def test_rca_estimate_grows_faster_than_the_window():
    """Granger tests every pair, and the pair count grows with the window."""
    from pipeline import engine

    small = engine.estimate_rca_seconds(100) - engine.estimate_rca_seconds(0)
    large = engine.estimate_rca_seconds(2000) - engine.estimate_rca_seconds(1900)
    assert large > small * 5


def test_durations_read_naturally():
    from pipeline import engine

    assert engine.format_duration(1) == "~1 second"
    assert engine.format_duration(45) == "~45 seconds"
    assert "minute" in engine.format_duration(600)
    assert "hour" in engine.format_duration(9000)


def test_ranking_without_a_surviving_edge_is_not_labelled_critical():
    """A severity ranking must not wear a band that reads as causal certainty.

    Measured on an injected disk fault: one pair passed FDR and the effect
    floor, the subsystem map pruned it, the graph emptied -- and the top
    metric was still presented as "Critical" at 1.000. With no edges, outflow
    is 0 and inflow is 1 for every node, so 60% of the weight is constant and
    the score is severity and timing wearing a causal label.
    """
    import networkx as nx
    import pandas as pd

    from causal_inference.causal_engine import RootCauseRanker

    graph = nx.DiGraph()
    graph.add_node("disk_write_bps", anomaly_score=1.0)
    graph.add_node("net_sent_bps", anomaly_score=0.4)
    first_seen = {
        "disk_write_bps": pd.Timestamp("2026-08-12 09:41", tz="UTC"),
        "net_sent_bps": pd.Timestamp("2026-08-12 09:55", tz="UTC"),
    }

    ranked = RootCauseRanker().rank(
        graph, {"disk_write_bps": 1.0, "net_sent_bps": 0.4}, first_seen,
    )

    assert ranked[0]["metric"] == "disk_write_bps"      # severity order stands
    assert all(rc["confidence"] == "Correlation only" for rc in ranked)

    # One edge is enough to earn a real band back.
    graph.add_edge("disk_write_bps", "net_sent_bps", strength=0.5, p_value=0.01, lag=1)
    with_edge = RootCauseRanker().rank(
        graph, {"disk_write_bps": 1.0, "net_sent_bps": 0.4}, first_seen,
    )
    assert with_edge[0]["confidence"] != "Correlation only"


def test_root_causes_are_ranked_on_the_topology_refined_graph(monkeypatch):
    """Regression: run_causal_inference ranked candidates on the raw Granger
    graph and only afterwards swapped in the topology-refined one. An edge the
    subsystem map forbids was therefore still counted in causal outflow,
    inflow and PageRank, listed as a downstream effect, and earned a causal
    confidence band -- while the report, built from the refined graph, said no
    causal chain survived. Ranking must see the graph the report shows.
    """
    from causal_inference.causal_engine import GrangerAnalyzer

    # network -> cpu is not a path in the subsystem map, so this pair must be
    # pruned. Stubbing the statistics keeps the test exact and fast.
    accepted = {("net_sent_bps", "cpu_pct"): {
        "p_value": 0.001, "optimal_lag": 1, "effect_size": 0.6, "strength": 0.6,
    }}
    monkeypatch.setattr(GrangerAnalyzer, "run", lambda self, df, metrics: dict(accepted))

    rows = 40
    timestamps = pd.date_range("2026-08-12 09:00", periods=rows, freq="30s", tz="UTC")
    scaled = pd.DataFrame({
        "timestamp": timestamps,
        "net_sent_bps": np.linspace(0.1, 0.9, rows),
        "cpu_pct": np.linspace(0.2, 0.8, rows),
    })
    scores = {"net_sent_bps": 1.4, "cpu_pct": 1.2}
    times = {"net_sent_bps": timestamps[5], "cpu_pct": timestamps[8]}

    results = engine.run_causal_inference(
        scaled, scores, times, ["net_sent_bps", "cpu_pct"], max_lag=1,
    )

    assert results["causal_graph"].number_of_edges() == 0
    assert len(results["granger_results"]) == 1       # statistics still reported
    ranked = results["root_causes"]
    assert {rc["metric"] for rc in ranked} == {"net_sent_bps", "cpu_pct"}
    for rc in ranked:
        assert rc["confidence"] == "Correlation only", rc
        assert rc["downstream_effects"] == [], rc
        assert rc["causal_chain"] == [rc["metric"]], rc
        assert rc["scores_breakdown"]["causal_outflow"] == 0.0


def test_a_forbidden_link_cannot_cost_a_permitted_one_its_place(monkeypatch):
    """Regression: the evidence counted every accepted pair missing from the
    final graph as pruned by the subsystem map (tested - edges), so an edge
    dropped by cycle-breaking was reported as a topology decision. Here
    disk -> memory and memory -> disk form a cycle, and only the second is a
    declared path. Breaking the cycle first dropped memory -> disk (it appeared
    later), the map then dropped disk -> memory, and nothing was reported
    although a permitted link had passed every test. The map goes first now.
    """
    from causal_inference.causal_engine import GrangerAnalyzer

    def info(strength):
        return {"p_value": 0.001, "optimal_lag": 1, "effect_size": strength, "strength": strength}

    accepted = {
        ("disk_write_bps", "mem_pct"): info(0.6),
        ("mem_pct", "disk_write_bps"): info(0.5),
    }
    monkeypatch.setattr(GrangerAnalyzer, "run", lambda self, df, metrics: dict(accepted))

    rows = 40
    timestamps = pd.date_range("2026-08-12 09:00", periods=rows, freq="30s", tz="UTC")
    scaled = pd.DataFrame({
        "timestamp": timestamps,
        "disk_write_bps": np.linspace(0.1, 0.9, rows),
        "mem_pct": np.linspace(0.2, 0.8, rows),
    })
    results = engine.run_causal_inference(
        scaled,
        {"disk_write_bps": 1.4, "mem_pct": 1.2},
        {"disk_write_bps": timestamps[5], "mem_pct": timestamps[8]},
        ["disk_write_bps", "mem_pct"],
        max_lag=1,
    )

    assert list(results["causal_graph"].edges) == [("mem_pct", "disk_write_bps")]
    assert results["pairs_pruned_by_topology"] == 1


def test_negative_result_reports_how_many_pairs_were_actually_compared():
    """Regression: the "no supported causal chain" report printed
    causal_pairs_tested, which holds the *accepted* pairs -- always 0 on that
    path -- so every negative result claimed "0 metric pair(s) were tested"
    even after dozens of Granger comparisons. The number of pairs compared
    must be carried separately and used there.
    """
    from causal_inference.causal_engine import CausalInferencePipeline

    rng = np.random.default_rng(7)
    rows = 60
    timestamps = pd.date_range("2026-08-12 09:00", periods=rows, freq="30s", tz="UTC")
    frame = pd.DataFrame(
        {"cpu_pct": rng.normal(size=rows), "mem_pct": rng.normal(size=rows),
         "disk_busy_pct": rng.normal(size=rows)},
        index=timestamps,
    )
    metrics = list(frame.columns)
    results = CausalInferencePipeline(max_lag=2).run(
        frame, metrics, {m: 1.2 for m in metrics}, {m: timestamps[0] for m in metrics},
    )
    assert results["granger_pairs_compared"] == 6          # every ordered pair
    assert len(results["granger_results"]) <= results["granger_pairs_compared"]

    markdown = engine._evidence_markdown({
        "evidence": {
            "window_start": "a", "window_end": "b", "samples_analysed": rows,
            "causal_pairs_tested": 0, "granger_pairs_compared": 6,
            "causal_support": "no supported causal chain",
        },
        "process_attribution": [],
    })
    assert "6 metric pair(s) were tested" in markdown
