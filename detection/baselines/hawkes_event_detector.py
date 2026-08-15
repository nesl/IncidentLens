#!/usr/bin/env python3
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .common import StreamingBaselineBase, haversine_km, prediction_from_tokens, safe_float
from .source_constraint_background import SourceConstraintBackgroundModel
from .satscan_background import poisson_llr


class HawkesEventDetectorBaseline(StreamingBaselineBase):
    """Streaming spatiotemporal Hawkes-style detector.

    This is a pragmatic detector baseline rather than a full MLE Hawkes fitter.
    It models expected support in a candidate recent window as:

        expected = static-layer background + self-exciting influence of prior events

    The self-exciting term decays exponentially in time and space. A window is
    emitted only when the observed semantic support substantially exceeds that
    Hawkes/background expectation. This prevents normal aftershock/cascade-like
    behavior from being flagged as a new event unless there is residual excess.
    """

    def __init__(
        self,
        *,
        source_constraints: Any = None,
        scan_radius_km: float = 4.0,
        window_hours: float = 6.0,
        temporal_decay_hours: float = 3.0,
        spatial_decay_km: float = 2.0,
        excitation_alpha: float = 0.7,
        min_llr: float = 2.0,
        min_residual_score: float = 0.75,
        min_observations: int = 2,
        max_predictions_per_type: int = 20,
        max_history_hours: Optional[float] = 12.0,
        max_tokens_per_type: Optional[int] = 500,
        memory_hours: Optional[float] = None,
        radius_km: float = 1.0,
        timeout_hours: float = 6.0,
        token_min_score: float = 0.08,
    ) -> None:
        super().__init__(
            baseline_name="hawkes_event_detector",
            default_radius_km=radius_km,
            default_timeout_hours=timeout_hours,
            token_min_score=token_min_score,
        )
        self.scan_radius_km = float(scan_radius_km)
        self.window_hours = float(window_hours)
        self.temporal_decay_hours = max(1e-6, float(temporal_decay_hours))
        self.spatial_decay_km = max(1e-6, float(spatial_decay_km))
        self.excitation_alpha = max(0.0, float(excitation_alpha))
        self.min_llr = float(min_llr)
        self.min_residual_score = float(min_residual_score)
        self.min_observations = int(min_observations)
        self.max_predictions_per_type = int(max_predictions_per_type)
        if memory_hours is not None:
            max_history_hours = memory_hours
        self.max_history_hours = (
            None
            if max_history_hours is None or float(max_history_hours) <= 0
            else float(max_history_hours)
        )
        self.max_tokens_per_type = (
            None
            if max_tokens_per_type is None or int(max_tokens_per_type) <= 0
            else int(max_tokens_per_type)
        )
        self.background = SourceConstraintBackgroundModel(source_constraints)

    def _prune_token_history(self) -> Dict[str, Any]:
        """Bound retained token history before the expensive Hawkes scan.

        ``window_hours`` limits the local candidate window, but every previous
        token can still become a seed or history point. Long real-data chunks can
        therefore make each update increasingly expensive. This keeps a recent
        per-incident-type memory before fitting/scanning.
        """
        if not self.tokens:
            return {
                "enabled": bool(self.max_history_hours or self.max_tokens_per_type),
                "before": 0,
                "after": 0,
                "dropped_by_time": 0,
                "dropped_by_count": 0,
            }

        before = len(self.tokens)
        latest_by_type: Dict[str, Any] = {}
        for tok in self.tokens:
            incident_type = str(tok.get("incident_type"))
            tok_time = tok.get("time")
            if tok_time is None:
                continue
            old_time = latest_by_type.get(incident_type)
            if old_time is None or tok_time > old_time:
                latest_by_type[incident_type] = tok_time

        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        dropped_by_time = 0
        for tok in self.tokens:
            incident_type = str(tok.get("incident_type"))
            if self.max_history_hours is not None and incident_type in latest_by_type and tok.get("time") is not None:
                age_hours = (latest_by_type[incident_type] - tok["time"]).total_seconds() / 3600.0
                if age_hours > self.max_history_hours:
                    dropped_by_time += 1
                    continue
            buckets[incident_type].append(tok)

        dropped_by_count = 0
        kept: List[Dict[str, Any]] = []
        for incident_type, toks in buckets.items():
            toks_sorted = sorted(toks, key=lambda t: t.get("time"))
            if self.max_tokens_per_type is not None and len(toks_sorted) > self.max_tokens_per_type:
                dropped_by_count += len(toks_sorted) - self.max_tokens_per_type
                toks_sorted = toks_sorted[-self.max_tokens_per_type :]
            kept.extend(toks_sorted)

        # Preserve global chronological order for downstream diagnostics.
        self.tokens = sorted(kept, key=lambda t: t.get("time"))
        return {
            "enabled": bool(self.max_history_hours or self.max_tokens_per_type),
            "before": before,
            "after": len(self.tokens),
            "dropped_by_time": dropped_by_time,
            "dropped_by_count": dropped_by_count,
            "max_history_hours": self.max_history_hours,
            "max_tokens_per_type": self.max_tokens_per_type,
        }

    def _time_horizon_hours(self, toks: List[Dict[str, Any]]) -> float:
        if len(toks) <= 1:
            return max(1.0, self.window_hours)
        times = [t["time"] for t in toks]
        return max(self.window_hours, (max(times) - min(times)).total_seconds() / 3600.0, 1.0)

    def _background_expected(
        self,
        *,
        seed: Dict[str, Any],
        toks: List[Dict[str, Any]],
        total_score: float,
        horizon_hours: float,
    ) -> float:
        # Kernel-smoothed background mass around the candidate center.
        seed_lat = float(seed["latitude"])
        seed_lon = float(seed["longitude"])
        total_mass = 0.0
        local_mass = 0.0
        for tok in toks:
            mass = self.background.factor(tok)
            total_mass += mass
            dist = haversine_km(seed_lat, seed_lon, float(tok["latitude"]), float(tok["longitude"]))
            local_mass += mass * math.exp(-dist / self.spatial_decay_km)
        spatial_fraction = min(1.0, max(1e-9, local_mass / max(total_mass, 1e-9)))
        time_fraction = min(1.0, max(1e-9, self.window_hours / max(horizon_hours, 1e-9)))
        return max(1e-9, total_score * spatial_fraction * time_fraction)

    def _triggered_expected(
        self,
        *,
        seed: Dict[str, Any],
        cluster: List[Dict[str, Any]],
        history: List[Dict[str, Any]],
    ) -> float:
        """Approximate Hawkes-triggered support expected for observed points.

        For each observed point in the candidate window, sum the decayed influence
        of earlier points. This is intentionally conservative: strong recent
        nearby history increases expected support and suppresses duplicate alerts.
        """
        if not history or not cluster or self.excitation_alpha <= 0:
            return 0.0
        expected = 0.0
        for event in cluster:
            event_time = event["time"]
            local_influence = 0.0
            for past in history:
                dt = (event_time - past["time"]).total_seconds() / 3600.0
                if dt <= 0:
                    continue
                # Ignore vanishingly small contributions for speed and stability.
                if dt > 8.0 * self.temporal_decay_hours:
                    continue
                dist = haversine_km(
                    float(event["latitude"]),
                    float(event["longitude"]),
                    float(past["latitude"]),
                    float(past["longitude"]),
                )
                if dist > 8.0 * self.spatial_decay_km:
                    continue
                kernel = math.exp(-dt / self.temporal_decay_hours) * math.exp(-dist / self.spatial_decay_km)
                local_influence += safe_float(past.get("score"), 0.0) * kernel
            expected += self.excitation_alpha * local_influence
        # Do not let the approximate pointwise influence completely dominate;
        # this is a detector baseline, not an exact integrated likelihood.
        return max(0.0, expected)

    def update(self, observation_output: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        new_tokens = self._remember(observation_output)
        prune_summary = self._prune_token_history()
        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for tok in self.tokens:
            if self.background.allowed(tok):
                by_type[str(tok["incident_type"])].append(tok)

        predictions: Dict[str, Dict[str, Any]] = {}
        for incident_type, toks_unsorted in by_type.items():
            toks = sorted(toks_unsorted, key=lambda t: t["time"])
            if len(toks) < self.min_observations:
                continue
            self.background.fit(toks)
            total_score = sum(safe_float(t.get("score"), 0.0) for t in toks)
            horizon_hours = self._time_horizon_hours(toks)
            candidates: List[Tuple[float, str, Dict[str, Any]]] = []
            support_seen = set()

            for seed in toks:
                cluster: List[Dict[str, Any]] = []
                history: List[Dict[str, Any]] = []
                for tok in toks:
                    gap = (seed["time"] - tok["time"]).total_seconds() / 3600.0
                    dist = haversine_km(float(seed["latitude"]), float(seed["longitude"]), float(tok["latitude"]), float(tok["longitude"]))
                    if 0.0 <= gap <= self.window_hours and dist <= self.scan_radius_km:
                        cluster.append(tok)
                    elif gap > 0.0:
                        history.append(tok)
                obs_ids = {str(t.get("obs_id")) for t in cluster}
                observed = sum(safe_float(t.get("score"), 0.0) for t in cluster)
                if len(obs_ids) < self.min_observations:
                    continue
                key = "|".join(sorted(obs_ids))
                if key in support_seen:
                    continue
                support_seen.add(key)

                background_expected = self._background_expected(
                    seed=seed,
                    toks=toks,
                    total_score=total_score,
                    horizon_hours=horizon_hours,
                )
                triggered_expected = self._triggered_expected(seed=seed, cluster=cluster, history=history)
                expected = max(1e-9, background_expected + triggered_expected)
                residual = observed - expected
                llr = poisson_llr(observed, expected)
                if residual < self.min_residual_score or llr < self.min_llr:
                    continue

                pred = prediction_from_tokens(
                    baseline_name=self.baseline_name,
                    method="hawkes_background_residual_poisson_llr",
                    incident_type=incident_type,
                    tokens=cluster,
                    radius_km=max(self.default_radius_km, self.scan_radius_km),
                    timeout_hours=self.default_timeout_hours,
                    rationale=(
                        f"Hawkes-style detector: observed semantic score {observed:.3f} exceeded "
                        f"background plus self-exciting expectation {expected:.3f} "
                        f"(background={background_expected:.3f}, triggered={triggered_expected:.3f}, "
                        f"residual={residual:.3f}, Poisson LLR={llr:.3f})."
                    ),
                )
                pred["score"] = max(safe_float(pred.get("score"), 0.0), llr)
                pred["affected_region"]["scan_radius_km"] = self.scan_radius_km
                pred["diagnostics"] = {
                    "observed_score": observed,
                    "expected_score": expected,
                    "background_expected_score": background_expected,
                    "triggered_expected_score": triggered_expected,
                    "residual_score": residual,
                    "poisson_llr": llr,
                    "temporal_decay_hours": self.temporal_decay_hours,
                    "spatial_decay_km": self.spatial_decay_km,
                    "excitation_alpha": self.excitation_alpha,
                    "source_constraints_used": bool(self.background.weighted_preferences or self.background.absolute_constraints),
                }
                candidates.append((llr, str(pred["prediction_id"]), pred))

            for _, pred_id, pred in sorted(candidates, key=lambda x: x[0], reverse=True)[: self.max_predictions_per_type]:
                predictions[pred_id] = pred

        self.predictions = predictions
        self._record_timing("baseline_update", time.perf_counter() - start)
        return {
            "baseline_name": self.baseline_name,
            "ran": True,
            "new_tokens": len(new_tokens),
            "memory_tokens": len(self.tokens),
            "memory_pruned": prune_summary,
            "num_predictions": len(self.predictions),
        }
