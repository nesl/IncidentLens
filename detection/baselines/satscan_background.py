#!/usr/bin/env python3
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .common import StreamingBaselineBase, haversine_km, prediction_from_tokens, safe_float
from .source_constraint_background import SourceConstraintBackgroundModel


def poisson_llr(observed: float, expected: float) -> float:
    """One-sided Poisson log-likelihood ratio for elevated risk windows."""
    observed = max(0.0, float(observed))
    expected = max(1e-9, float(expected))
    if observed <= expected:
        return 0.0
    return observed * math.log(observed / expected) - (observed - expected)


class SaTScanBackgroundBaseline(StreamingBaselineBase):
    """Kulldorff/SaTScan-style scan statistic with a static-layer background.

    This keeps the same streaming shape as HotspotScanBaseline, but replaces the
    raw total-score threshold with a Poisson likelihood-ratio score:

        observed = semantic score inside a candidate space-time cylinder
        expected = total score * spatial background fraction * time fraction

    The spatial background fraction is estimated from known grid cells and the
    source-constraint weighted preferences. If no static features are present in
    tokens, the model naturally falls back to a uniform empirical background.
    """

    def __init__(
        self,
        *,
        source_constraints: Any = None,
        grid_cell_km: float = 2.0,
        scan_radius_km: float = 4.0,
        window_hours: float = 6.0,
        min_llr: float = 2.0,
        min_observations: int = 2,
        min_observed_score: float = 1.0,
        max_predictions_per_type: int = 20,
        max_history_hours: Optional[float] = 12.0,
        max_tokens_per_type: Optional[int] = 500,
        memory_hours: Optional[float] = None,
        radius_km: float = 1.0,
        timeout_hours: float = 6.0,
        token_min_score: float = 0.08,
    ) -> None:
        super().__init__(
            baseline_name="satscan_background",
            default_radius_km=radius_km,
            default_timeout_hours=timeout_hours,
            token_min_score=token_min_score,
        )
        self.grid_cell_km = float(grid_cell_km)
        self.scan_radius_km = float(scan_radius_km)
        self.window_hours = float(window_hours)
        self.min_llr = float(min_llr)
        self.min_observations = int(min_observations)
        self.min_observed_score = float(min_observed_score)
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
        """Bound retained token history before the expensive scan.

        ``window_hours`` limits which tokens can join one candidate cylinder, but
        without this method every previous token remains a possible seed. Long
        real-data chunks can therefore make the scan grow super-linearly. This
        keeps only recent tokens, then applies a per-incident-type count cap.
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

    def _cell(self, lat: float, lon: float) -> Tuple[int, int]:
        lat_km = lat * 111.0
        lon_km = lon * 111.0 * max(0.2, math.cos(math.radians(lat)))
        return int(math.floor(lat_km / self.grid_cell_km)), int(math.floor(lon_km / self.grid_cell_km))

    def _time_horizon_hours(self, toks: List[Dict[str, Any]]) -> float:
        if len(toks) <= 1:
            return max(1.0, self.window_hours)
        times = [t["time"] for t in toks]
        span = (max(times) - min(times)).total_seconds() / 3600.0
        return max(self.window_hours, span, 1.0)

    def _cell_representatives(self, toks: List[Dict[str, Any]]) -> Dict[Tuple[int, int], Dict[str, Any]]:
        reps: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for tok in toks:
            key = self._cell(float(tok["latitude"]), float(tok["longitude"]))
            if key not in reps:
                reps[key] = tok
        return reps

    def _expected_score(
        self,
        *,
        seed: Dict[str, Any],
        toks: List[Dict[str, Any]],
        total_score: float,
        horizon_hours: float,
        cell_reps: Dict[Tuple[int, int], Dict[str, Any]],
    ) -> Tuple[float, float, float]:
        if total_score <= 0:
            return 0.0, 0.0, 0.0
        seed_lat = float(seed["latitude"])
        seed_lon = float(seed["longitude"])
        total_mass = 0.0
        window_mass = 0.0
        for rep in cell_reps.values():
            mass = self.background.factor(rep)
            total_mass += mass
            dist = haversine_km(seed_lat, seed_lon, float(rep["latitude"]), float(rep["longitude"]))
            if dist <= self.scan_radius_km:
                window_mass += mass
        if total_mass <= 0:
            spatial_fraction = 1.0 / max(1, len(cell_reps))
        else:
            spatial_fraction = max(1e-9, min(1.0, window_mass / total_mass))
        time_fraction = max(1e-9, min(1.0, self.window_hours / max(1e-9, horizon_hours)))
        return max(1e-9, total_score * spatial_fraction * time_fraction), spatial_fraction, time_fraction

    def update(self, observation_output: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        new_tokens = self._remember(observation_output)
        prune_summary = self._prune_token_history()
        by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for tok in self.tokens:
            if self.background.allowed(tok):
                by_type[str(tok["incident_type"])].append(tok)

        predictions: Dict[str, Dict[str, Any]] = {}
        for incident_type, toks in by_type.items():
            if len(toks) < self.min_observations:
                continue
            self.background.fit(toks)
            total_score = sum(safe_float(t.get("score"), 0.0) for t in toks)
            horizon_hours = self._time_horizon_hours(toks)
            cell_reps = self._cell_representatives(toks)
            candidates: List[Tuple[float, str, Dict[str, Any]]] = []
            support_seen = set()

            for seed in toks:
                cluster: List[Dict[str, Any]] = []
                for tok in toks:
                    gap = abs((seed["time"] - tok["time"]).total_seconds()) / 3600.0
                    if gap > self.window_hours:
                        continue
                    dist = haversine_km(float(seed["latitude"]), float(seed["longitude"]), float(tok["latitude"]), float(tok["longitude"]))
                    if dist <= self.scan_radius_km:
                        cluster.append(tok)
                obs_ids = {str(t.get("obs_id")) for t in cluster}
                observed = sum(safe_float(t.get("score"), 0.0) for t in cluster)
                if len(obs_ids) < self.min_observations or observed < self.min_observed_score:
                    continue
                key = "|".join(sorted(obs_ids))
                if key in support_seen:
                    continue
                support_seen.add(key)

                expected, spatial_fraction, time_fraction = self._expected_score(
                    seed=seed,
                    toks=toks,
                    total_score=total_score,
                    horizon_hours=horizon_hours,
                    cell_reps=cell_reps,
                )
                llr = poisson_llr(observed, expected)
                if llr < self.min_llr:
                    continue
                pred = prediction_from_tokens(
                    baseline_name=self.baseline_name,
                    method="satscan_background_poisson_llr",
                    incident_type=incident_type,
                    tokens=cluster,
                    radius_km=max(self.default_radius_km, self.scan_radius_km),
                    timeout_hours=self.default_timeout_hours,
                    rationale=(
                        f"SaTScan-style background baseline: observed semantic score {observed:.3f} "
                        f"exceeded background-expected score {expected:.3f} "
                        f"inside a {self.scan_radius_km} km, {self.window_hours} h scan cylinder "
                        f"(Poisson LLR={llr:.3f})."
                    ),
                )
                pred["score"] = max(safe_float(pred.get("score"), 0.0), llr)
                pred["affected_region"]["scan_radius_km"] = self.scan_radius_km
                pred["affected_region"]["grid_cell_km"] = self.grid_cell_km
                pred["diagnostics"] = {
                    "observed_score": observed,
                    "expected_score": expected,
                    "poisson_llr": llr,
                    "spatial_background_fraction": spatial_fraction,
                    "time_fraction": time_fraction,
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
