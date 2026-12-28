"""
Causal Inference Engine for the RCA System.

Implements:
  1. Granger Causality Analysis  - determines which anomalous metrics statistically
                                    cause changes in other metrics.
  2. Causal Graph Construction   - builds a directed graph from Granger results,
                                    oriented by temporal precedence and cycle-pruning.
  3. Event Correlation           - correlates metric anomalies with deployment/config events.
  4. Root Cause Ranker           - composite scoring (causal outflow, temporal priority,
                                    anomaly severity, event correlation + PageRank).

Architecture: docs/ARCHITECTURE.md; rationale: docs/MODEL_RATIONALE.md.
"""

import logging
import pandas as pd
import networkx as nx
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.tsa.stattools import adfuller
from typing import Callable, Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings("ignore")  # suppress statsmodels verbose output

_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1.  Granger Causality Analysis
# ---------------------------------------------------------------------------

class GrangerAnalyzer:
    """
    Performs pairwise Granger causality tests on anomalous metric time-series.

    PRD Reference: §1.1.3  - Granger Causality Test (p-value < significance_level
                              means X Granger-causes Y).

    Usage:
        analyzer = GrangerAnalyzer(max_lag=10, significance_level=0.05)
        results  = analyzer.run(anomaly_df, anomalous_metrics)
    """

    def __init__(
        self,
        max_lag: int = 10,
        significance_level: float = 0.05,
        min_effect: float = 0.10,
    ):
        self.max_lag = max_lag
        self.significance_level = significance_level
        self.min_effect = min_effect

    def _make_stationary(self, series: pd.Series) -> pd.Series:
        """
        Difference until the ADF test rejects a unit root, at most twice.

        A series that does not vary (or stops varying once differenced) comes
        back empty: it can neither predict nor be predicted, which is a finding
        about the data and not a failure of the test.
        """
        result = series.dropna()
        for _ in range(2):
            if result.nunique() <= 1:
                return result.iloc[:0]
            if adfuller(result)[1] < 0.05:
                break
            result = result.diff().dropna()
        return result if result.nunique() > 1 else result.iloc[:0]

    def run(
        self,
        df: pd.DataFrame,
        anomalous_metrics: List[str],
    ) -> Dict[Tuple[str, str], Dict]:
        """
        Test every ordered pair (cause, effect) for Granger causality.

        Parameters
        ----------
        df : pd.DataFrame
            Full time-series data (columns are metric names).
        anomalous_metrics : list[str]
            Subset of columns that were flagged as anomalous —
            limits combinatorial explosion.

        Returns
        -------
        dict  {(cause, effect): {'p_value': float, 'optimal_lag': int,
                                  'strength': float}}
            Only pairs where p_value < significance_level are included.
        """
        candidates: Dict[Tuple[str, str], Dict] = {}
        metrics = [m for m in anomalous_metrics if m in df.columns]
        # Pairs that actually reached the F-test -- distinct from the pairs
        # accepted below, so a negative result can say how much was tried.
        self.pairs_compared = 0
        # Once per metric, not once per pair: the ADF test is most of the cost
        # and its answer does not depend on what the series is paired with.
        stationary: Dict[str, pd.Series] = {}
        for metric in metrics:
            try:
                stationary[metric] = self._make_stationary(df[metric])
            except Exception as exc:  # noqa: BLE001 - e.g. too short for ADF; test the others
                _LOGGER.warning("Could not prepare %s for causality testing: %s", metric, exc)
        metrics = [m for m in metrics if len(stationary.get(m, ()))]

        for cause in metrics:
            for effect in metrics:
                if cause == effect:
                    continue

                try:
                    # Granger test requires: column-0 = effect, column-1 = cause
                    cause_series, effect_series = stationary[cause], stationary[effect]

                    # Align after differencing may shift indices
                    aligned = pd.concat(
                        [effect_series, cause_series], axis=1, join="inner"
                    ).dropna()

                    # statsmodels' own floor: anything shorter raises.
                    if len(aligned) < self.max_lag * 3 + 2:
                        continue  # Not enough data for this lag depth

                    gc = grangercausalitytests(
                        aligned.values, maxlag=self.max_lag, verbose=False
                    )

                    # Pick the lag with the smallest p-value (F-test)
                    best_lag, best_p = min(
                        ((lag, float(test[0]["ssr_ftest"][1])) for lag, test in gc.items()),
                        key=lambda item: item[1] if item[1] == item[1] else 1.0,    # NaN last
                    )
                    # Taking the best of `max_lag` tries is itself multiple
                    # testing, and the FDR step below only corrects across
                    # pairs. Bonferroni over the lags pays for the choice.
                    best_p = min(1.0, best_p * len(gc))

                    # A p-value alone is not enough: negligible improvements
                    # become "significant" with long local histories.  Use the
                    # F-test statistic as a bounded, transparent effect proxy.
                    f_stat = float(gc[best_lag][0]["ssr_ftest"][0])
                    effect_size = f_stat / (f_stat + len(aligned))
                    self.pairs_compared += 1
                    candidates[(cause, effect)] = {
                        "p_value":     best_p,
                        "optimal_lag": best_lag,
                        "effect_size": round(effect_size, 6),
                        "strength":    round(effect_size, 6),
                    }

                except Exception as exc:
                    # A systemic failure here (e.g. a statsmodels API change,
                    # a shape mismatch) must not look identical to "no
                    # relationship" -- the report's headline honesty claim
                    # rests on distinguishing "not tested"/"nothing found"
                    # from "the test itself broke". Log it so a run that
                    # silently loses every pair is visible in desktop.log
                    # instead of just quietly becoming "no supported causal
                    # chain".
                    _LOGGER.warning(
                        "Granger test failed for pair (%s -> %s): %s",
                        cause, effect, exc,
                    )
                    continue  # skip this pair; still test the others

        # Benjamini-Hochberg controls the false-discovery rate over all
        # ordered metric pairs.  This is important because a laptop can expose
        # many correlated resource metrics.
        ordered = sorted(candidates.items(), key=lambda item: item[1]["p_value"])
        accepted: Dict[Tuple[str, str], Dict] = {}
        total = len(ordered)
        cutoff = 0
        for rank, (_pair, info) in enumerate(ordered, start=1):
            if info["p_value"] <= self.significance_level * rank / max(total, 1):
                cutoff = rank
        for rank, (pair, info) in enumerate(ordered[:cutoff], start=1):
            if info["effect_size"] < self.min_effect:
                continue
            info["fdr_threshold"] = self.significance_level * cutoff / max(total, 1)
            accepted[pair] = info
        return accepted


# ---------------------------------------------------------------------------
# 2.  Causal Graph Builder
# ---------------------------------------------------------------------------

class CausalGraphBuilder:
    """
    Constructs a directed causal graph (DAG) from Granger causality results
    and anomaly first-detection times.
    
    PRD Reference: §1.1.3 - build_causal_graph
    """

    def build(
        self,
        granger_results: Dict[Tuple[str, str], Dict],
        anomaly_scores: Dict[str, float],
        anomaly_first_seen: Optional[Dict[str, pd.Timestamp]] = None,
    ) -> nx.DiGraph:
        """
        Build a directed causal graph.

        Parameters
        ----------
        granger_results       : output of GrangerAnalyzer.run()
        anomaly_scores        : {metric: anomaly_score (0–1)}
        anomaly_first_seen    : {metric: first anomaly timestamp}
                                Used for cycle-breaking by temporal precedence.

        Returns
        -------
        nx.DiGraph  — nodes carry 'anomaly_score'; edges carry 'strength',
                      'p_value', 'lag'.
        """
        G = nx.DiGraph()

        # Add nodes with metadata
        for metric, score in anomaly_scores.items():
            G.add_node(metric, anomaly_score=score)

        # Add edges from significant Granger pairs
        for (cause, effect), info in granger_results.items():
            G.add_edge(
                cause, effect,
                strength=info["strength"],
                p_value=info["p_value"],
                lag=info["optimal_lag"],
            )

        # Prune cycles to maintain DAG property
        G = self._break_cycles(G, anomaly_first_seen)

        return G

    def _break_cycles(
        self,
        G: nx.DiGraph,
        anomaly_first_seen: Optional[Dict[str, pd.Timestamp]],
    ) -> nx.DiGraph:
        """
        Iteratively remove the weakest edge inside any detected cycle.
        If temporal precedence data is available, prefer to remove edges
        that violate the "cause precedes effect" rule.
        """
        max_iterations = len(G.edges) + 1

        for _ in range(max_iterations):
            try:
                cycle = nx.find_cycle(G, orientation="original")
            except nx.NetworkXNoCycle:
                break

            # Collect candidate edges to remove from this cycle
            cycle_edges = [(u, v) for u, v, _ in cycle]

            # Prefer removing an edge that violates temporal precedence
            removed = False
            if anomaly_first_seen:
                for u, v in cycle_edges:
                    t_u = anomaly_first_seen.get(u)
                    t_v = anomaly_first_seen.get(v)
                    if t_u is not None and t_v is not None and t_u > t_v:
                        # u appeared AFTER v — edge u->v violates temporal ordering
                        if G.has_edge(u, v):
                            G.remove_edge(u, v)
                            removed = True
                            break

            if not removed:
                # Fall back: remove the weakest edge (lowest Granger strength)
                weakest, weakest_strength = None, float("inf")
                for u, v in cycle_edges:
                    strength = G[u][v].get("strength", 0.0) if G.has_edge(u, v) else float("inf")
                    if strength < weakest_strength:
                        weakest_strength, weakest = strength, (u, v)
                if weakest and G.has_edge(*weakest):
                    G.remove_edge(*weakest)

        return G


# ---------------------------------------------------------------------------
# 3.  Event Correlator
# ---------------------------------------------------------------------------

class EventCorrelator:
    """
    Correlates metric anomaly timestamps with external system events
    (deployments, config changes, feature-flag toggles, etc.)

    PRD Reference: §1.1.4 - Event Correlation (5% scoring weight)
    """

    def correlate(
        self,
        anomaly_first_seen: Dict[str, pd.Timestamp],
        events_df: pd.DataFrame,
        max_lag_hours: float = 24.0,
    ) -> List[Dict]:
        """
        For each anomalous metric, find system events that immediately 
        preceded its first anomalous reading.

        Parameters
        ----------
        anomaly_first_seen : {metric: timestamp}
        events_df          : DataFrame with columns ['timestamp', 'description',
                              'type' (optional), 'component' (optional)]
        max_lag_hours      : Maximum look-back window in hours.

        Returns
        -------
        list of dicts sorted by correlation_score (descending).
        """
        if events_df is None or events_df.empty:
            return []

        correlations = []
        required_cols = {"timestamp", "description"}
        if not required_cols.issubset(events_df.columns):
            return []

        for metric, anomaly_time in anomaly_first_seen.items():
            for _, event in events_df.iterrows():
                event_time = pd.Timestamp(event["timestamp"])

                # Cause must precede its effect
                delta_hours = (anomaly_time - event_time).total_seconds() / 3600.0
                if 0 < delta_hours <= max_lag_hours:
                    # Closer in time -> higher score
                    correlation_score = 1.0 / (1.0 + delta_hours)
                    correlations.append({
                        "metric":            metric,
                        "event_description": event["description"],
                        "event_time":        event_time,
                        "event_type":        event.get("type", "unknown"),
                        "anomaly_time":      anomaly_time,
                        "delta_hours":       round(delta_hours, 3),
                        "correlation_score": round(correlation_score, 6),
                    })

        return sorted(correlations, key=lambda x: x["correlation_score"], reverse=True)


# ---------------------------------------------------------------------------
# 4.  Root Cause Ranker
# ---------------------------------------------------------------------------

class RootCauseRanker:
    """
    Scores every node in the causal graph as a candidate root cause using a
    weighted composite metric, augmented by PageRank on the reversed graph.

    PRD Reference: §1.1.4 — Multi-factor scoring framework
        Weight breakdown:
          causal_outflow      40 %  (many downstream effects -> likely root cause)
          temporal_priority   30 %  (early appearance -> likely root cause)
          causal_inflow       20 %  (few upstream causes -> likely root cause)
          anomaly_severity     5 %
          event_correlation    5 %
    """

    DEFAULT_WEIGHTS = {
        "causal_outflow":   0.40,
        "temporal_priority": 0.30,
        "causal_inflow":    0.20,
        "anomaly_severity": 0.05,
        "event_correlation": 0.05,
    }

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or self.DEFAULT_WEIGHTS

    def rank(
        self,
        causal_graph: nx.DiGraph,
        anomaly_scores: Dict[str, float],
        anomaly_first_seen: Dict[str, pd.Timestamp],
        event_correlations: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """
        Score and rank each node in the causal graph.

        Returns
        -------
        list of dicts sorted by composite_score descending:
            {rank, metric, composite_score, confidence, scores_breakdown,
             downstream_effects, causal_chain}
        """
        if len(causal_graph.nodes) == 0:
            return []

        candidates: List[Dict] = []

        # Both are put on a 0-1 scale like every other term. Severity is a
        # multiple of the metric's own limit with no ceiling, so at 5% weight a
        # single metric 30x over its limit still pinned the score at 1.0;
        # PageRank sums to 1 across the graph, so its 30% share shrank as the
        # graph grew.
        max_severity = max((anomaly_scores.get(n, 0.0) for n in causal_graph.nodes), default=0.0)

        # PageRank on *reversed* graph: high rank = influential source
        reversed_g = causal_graph.reverse()
        try:
            pagerank = nx.pagerank(reversed_g, weight="strength")
        except Exception:
            n = len(causal_graph.nodes)
            pagerank = {node: 1.0 / n for node in causal_graph.nodes}

        top_rank = max(pagerank.values()) or 1.0

        # Temporal reference points
        times = [t for t in anomaly_first_seen.values() if t is not None]
        if times:
            t_earliest = min(times)
            t_latest   = max(times)
            t_range    = (t_latest - t_earliest).total_seconds() or 1.0
        else:
            t_earliest = t_latest = t_range = None

        # Degree normalisation
        out_degrees = dict(causal_graph.out_degree())
        in_degrees  = dict(causal_graph.in_degree())
        max_out = max(out_degrees.values()) if out_degrees else 1
        max_in  = max(in_degrees.values())  if in_degrees  else 1

        # With no edges every node has outflow 0 and inflow 1, so 60% of the
        # weight is a constant and the composite collapses onto severity and
        # timing alone. Measured on an injected disk fault: the graph emptied,
        # disk_write_bps scored 1.000 and was labelled "Critical" purely for
        # being the loudest metric. The number is still worth showing -- it
        # ranks by severity, which is real -- but a band that reads as causal
        # certainty is not, so the labels say what the score actually rests on.
        has_causal_evidence = causal_graph.number_of_edges() > 0

        for metric in causal_graph.nodes:
            s: Dict[str, float] = {}

            # 1. Causal outflow
            s["causal_outflow"] = out_degrees.get(metric, 0) / (max_out or 1)

            # 2. Causal inflow penalty (fewer ancestors -> better root cause)
            s["causal_inflow"] = 1.0 - in_degrees.get(metric, 0) / (max_in or 1)

            # 3. Temporal priority
            if t_range and metric in anomaly_first_seen and anomaly_first_seen[metric]:
                offset = (anomaly_first_seen[metric] - t_earliest).total_seconds()
                s["temporal_priority"] = 1.0 - (offset / t_range)
            else:
                s["temporal_priority"] = 0.0

            # 4. Anomaly severity
            s["anomaly_severity"] = float(anomaly_scores.get(metric, 0.0)) / (max_severity or 1.0)

            # 5. Event correlation
            if event_correlations:
                relevant = [
                    ec for ec in event_correlations if ec["metric"] == metric
                ]
                s["event_correlation"] = relevant[0]["correlation_score"] if relevant else 0.0
            else:
                s["event_correlation"] = 0.0

            # Weighted composite (70%) + PageRank component (30%)
            composite = sum(self.weights[k] * s[k] for k in self.weights)
            composite = 0.70 * composite + 0.30 * pagerank.get(metric, 0.0) / top_rank
            composite = round(composite, 6)

            # From the evidence, not the score: the score orders candidates
            # within one incident, and the leader's is high by construction.
            strongest = max(
                (d.get("strength", 0.0) for _, _, d in causal_graph.out_edges(metric, data=True)),
                default=None,
            )
            confidence = self._confidence_label(strongest, has_causal_evidence)

            # Downstream effects (direct successors in causal graph)
            downstream = list(causal_graph.successors(metric))

            # Full causal chain via DFS
            causal_chain = self._trace_chain(causal_graph, metric)

            candidates.append({
                "metric":           metric,
                "composite_score":  composite,
                "confidence":       confidence,
                "scores_breakdown": {k: round(v, 4) for k, v in s.items()},
                "times_over_limit": round(float(anomaly_scores.get(metric, 0.0)), 2),
                "pagerank":         round(pagerank.get(metric, 0.0), 6),
                "downstream_effects": downstream,
                "causal_chain":     causal_chain,
            })

        # Sort descending
        candidates.sort(key=lambda x: x["composite_score"], reverse=True)

        # Add rank labels (1-indexed)
        for i, candidate in enumerate(candidates, start=1):
            candidate["rank"] = i

        return candidates

    @staticmethod
    def _confidence_label(strongest_link: Optional[float], has_causal_evidence: bool = True) -> str:
        """How strong this metric's best outgoing link is (effect size, 0-1)."""
        if not has_causal_evidence:
            # No edge survived, so nothing here was shown to cause anything.
            # Ranking by severity is still useful; calling it "Critical" is a
            # claim the evidence does not support at any score.
            return "Correlation only"
        if strongest_link is None:
            return "No outgoing link"
        if strongest_link >= 0.50:
            return "Strong link"
        if strongest_link >= 0.25:
            return "Moderate link"
        return "Weak link"

    @staticmethod
    def _trace_chain(G: nx.DiGraph, start: str) -> List[str]:
        """
        Depth-first traversal from `start` to capture propagation chain.
        Returns list of node names in discovery order.
        """
        chain = [start]
        visited = {start}
        stack = list(G.successors(start))

        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                chain.append(node)
                stack.extend(G.successors(node))

        return chain


# ---------------------------------------------------------------------------
# 5.  High-Level Pipeline Wrapper
# ---------------------------------------------------------------------------

class CausalInferencePipeline:
    """
    Orchestrates the full causal-inference -> root-cause-ranking workflow.

    Example
    -------
    >>> pipeline = CausalInferencePipeline()
    >>> results  = pipeline.run(
    ...     df=metrics_df,
    ...     anomalous_metrics=['cpu_utilization', 'db_connections_active', 'error_rate_percent'],
    ...     anomaly_scores={'cpu_utilization': 0.92, 'db_connections_active': 0.85, 'error_rate_percent': 0.97},
    ...     anomaly_first_seen={'cpu_utilization': t0, 'db_connections_active': t1, 'error_rate_percent': t2},
    ...     events_df=events,
    ... )
    >>> for rc in results['root_causes'][:3]:
    ...     print(rc['rank'], rc['metric'], rc['confidence'], rc['composite_score'])
    """

    def __init__(
        self,
        max_lag: int = 10,
        significance_level: float = 0.05,
        rc_weights: Optional[Dict[str, float]] = None,
    ):
        self.granger        = GrangerAnalyzer(max_lag, significance_level)
        self.graph_builder  = CausalGraphBuilder()
        self.event_corr     = EventCorrelator()
        self.ranker         = RootCauseRanker(rc_weights)

    def run(
        self,
        df: pd.DataFrame,
        anomalous_metrics: List[str],
        anomaly_scores: Dict[str, float],
        anomaly_first_seen: Dict[str, pd.Timestamp],
        events_df: Optional[pd.DataFrame] = None,
        max_event_lag_hours: float = 24.0,
        edge_allowed: Optional[Callable[[str, str], bool]] = None,
    ) -> Dict:
        """
        Full pipeline from raw metrics -> ranked root causes.

        Returns
        -------
        {
          'granger_results'    : dict of significant causal pairs,
          'causal_graph'       : nx.DiGraph,
          'event_correlations' : list,
          'root_causes'        : list (sorted by composite_score desc),
        }
        """
        granger_results = self.granger.run(df, anomalous_metrics)

        # Drop links the subsystem map forbids *before* breaking cycles. Done
        # the other way round, a cycle of one plausible and one forbidden link
        # could lose the plausible one to cycle-breaking and then the forbidden
        # one to the map, reporting nothing where a valid link had passed.
        permitted = {
            pair: info for pair, info in granger_results.items()
            if edge_allowed is None or edge_allowed(*pair)
        }
        causal_graph = self.graph_builder.build(
            permitted, anomaly_scores, anomaly_first_seen
        )

        event_correlations = self.event_corr.correlate(
            anomaly_first_seen, events_df, max_event_lag_hours
        ) if events_df is not None else []

        root_causes = self.ranker.rank(
            causal_graph, anomaly_scores, anomaly_first_seen, event_correlations
        )
        _LOGGER.info(
            "Causal analysis: %d metrics, %d links accepted, %d kept by the subsystem map, "
            "%d after cycle-breaking", len(anomalous_metrics), len(granger_results),
            len(permitted), causal_graph.number_of_edges(),
        )

        return {
            "granger_results":    granger_results,
            "granger_pairs_compared": getattr(self.granger, "pairs_compared", len(granger_results)),
            "pairs_pruned_by_topology": len(granger_results) - len(permitted),
            "causal_graph":       causal_graph,
            "event_correlations": event_correlations,
            "root_causes":        root_causes,
        }

