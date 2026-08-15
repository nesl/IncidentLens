#!/usr/bin/env python3
from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from .common import (
    StreamingBaselineBase,
    extract_event_tokens,
    haversine_km,
    prediction_from_tokens,
    safe_float,
)


class LateFusionVotingBaseline(StreamingBaselineBase):
    """Emit incidents when multiple modalities vote in a local space-time window.

    Optimized streaming implementation.

    The original implementation recomputed every possible local vote window over
    every remembered token after every report. That is O(n^2) per update and is
    too expensive for large real streams.

    This implementation processes only newly arrived semantic tokens:
      * non-token observations return immediately;
      * each new token searches only nearby same-type active tokens using
        space/time buckets;
      * qualifying local windows update one stable prediction key;
      * old tokens and predictions are pruned on a cadence.
    """

    def __init__(
        self,
        *,
        vote_radius_km: float = 5.0,
        window_hours: float = 6.0,
        min_modalities: int = 2,
        min_total_score: float = 0.8,
        radius_km: float = 1.0,
        timeout_hours: float = 6.0,
        # Real data commonly emits low=0.2 possible_incidents. A very low
        # threshold creates tokens for weak evidence in many reports. Keep this
        # conservative by default, but callers can lower it for parity runs.
        token_min_score: float = 0.20,
        max_history_hours: Optional[float] = None,
        max_active_tokens_per_type: int = 4000,
        max_neighbor_tokens_to_check: int = 3000,
        max_predictions: int = 5000,
        prune_every_updates: int = 100,
        prune_interval_hours: float = 0.5,
    ) -> None:
        super().__init__(
            baseline_name="late_fusion_voting",
            default_radius_km=radius_km,
            default_timeout_hours=timeout_hours,
            token_min_score=token_min_score,
        )
        self.vote_radius_km = float(vote_radius_km)
        self.window_hours = float(window_hours)
        self.min_modalities = int(min_modalities)
        self.min_total_score = float(min_total_score)

        # Matching only needs the voting window. Predictions still receive the
        # requested timeout, but old support tokens do not need to be rescanned
        # indefinitely.
        self.max_history_hours = float(max_history_hours if max_history_hours is not None else window_hours)
        self.max_active_tokens_per_type = int(max_active_tokens_per_type)
        self.max_neighbor_tokens_to_check = int(max_neighbor_tokens_to_check)
        self.max_predictions = int(max_predictions)
        self.prune_every_updates = max(1, int(prune_every_updates))
        self.prune_interval_hours = float(prune_interval_hours)

        self._next_token_id = 0
        self._active_tokens: Dict[int, Dict[str, Any]] = {}
        self._token_bucket: Dict[int, Tuple[str, Tuple[int, int, int]]] = {}
        self._bucket_index: Dict[str, Dict[Tuple[int, int, int], Set[int]]] = defaultdict(lambda: defaultdict(set))
        self._prediction_updated_at: Dict[str, datetime] = {}
        self._prediction_support_token_ids: Dict[str, Set[int]] = {}
        self._last_prune_time: Optional[datetime] = None

    def reset(self) -> None:
        try:
            super().reset()  # type: ignore[misc]
        except AttributeError:
            self.update_count = 0
            self.observations = []
            self.tokens = []
            self.predictions = {}

        self._next_token_id = 0
        self._active_tokens.clear()
        self._token_bucket.clear()
        self._bucket_index.clear()
        self._prediction_updated_at.clear()
        self._prediction_support_token_ids.clear()
        self._last_prune_time = None

    @staticmethod
    def _token_time(tok: Dict[str, Any]) -> Optional[datetime]:
        value = tok.get("time")
        return value if isinstance(value, datetime) else None

    @staticmethod
    def _slug(value: Any) -> str:
        text = str(value or "unknown").strip().lower()
        text = re.sub(r"[^a-z0-9]+", "_", text)
        text = re.sub(r"_+", "_", text).strip("_")
        return text or "unknown"

    def _remember_tokens(self, observation_output: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.update_count += 1
        self.observations.append(observation_output)

        # Keep raw observation memory bounded. The baseline state lives in active
        # tokens and predictions; all historical observation dicts are not needed
        # for the streaming result.
        if len(self.observations) > 2000:
            del self.observations[:-2000]

        return extract_event_tokens(observation_output, min_score=self.token_min_score)

    def _bucket_steps(self) -> Tuple[float, float, float]:
        lat_step = max(self.vote_radius_km / 111.0, 1e-6)
        lon_km_per_degree = 111.0 * math.cos(math.radians(34.0))
        lon_step = max(self.vote_radius_km / max(lon_km_per_degree, 1e-6), 1e-6)
        time_step_hours = max(self.window_hours, 1e-6)
        return lat_step, lon_step, time_step_hours

    def _bucket_key(self, tok: Dict[str, Any]) -> Tuple[int, int, int]:
        lat_step, lon_step, time_step_hours = self._bucket_steps()
        t = self._token_time(tok)
        time_bucket = int(math.floor(t.timestamp() / 3600.0 / time_step_hours)) if t is not None else 0
        lat_bucket = int(math.floor(float(tok["latitude"]) / lat_step))
        lon_bucket = int(math.floor(float(tok["longitude"]) / lon_step))
        return lat_bucket, lon_bucket, time_bucket

    def _prediction_key_for_token(self, tok: Dict[str, Any]) -> str:
        incident_type = self._slug(tok.get("incident_type"))
        lat_b, lon_b, time_b = self._bucket_key(tok)
        return f"{incident_type}__vote_{lat_b}_{lon_b}_{time_b}"

    def _new_token_id(self) -> int:
        token_id = self._next_token_id
        self._next_token_id += 1
        return token_id

    def _insert_token_index(self, token_id: int, tok: Dict[str, Any]) -> None:
        incident_type = str(tok.get("incident_type") or "")
        bucket = self._bucket_key(tok)
        self._bucket_index[incident_type][bucket].add(token_id)
        self._token_bucket[token_id] = (incident_type, bucket)

    def _remove_token_index(self, token_id: int) -> None:
        item = self._token_bucket.pop(token_id, None)
        if item is None:
            return
        incident_type, bucket = item
        bucket_ids = self._bucket_index.get(incident_type, {}).get(bucket)
        if bucket_ids is not None:
            bucket_ids.discard(token_id)
            if not bucket_ids:
                self._bucket_index[incident_type].pop(bucket, None)

    def _neighbor_token_ids(self, tok: Dict[str, Any]) -> List[int]:
        incident_type = str(tok.get("incident_type") or "")
        lat_b, lon_b, time_b = self._bucket_key(tok)
        out: List[int] = []
        buckets = self._bucket_index.get(incident_type, {})
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                for dtime in (-1, 0, 1):
                    out.extend(buckets.get((lat_b + dlat, lon_b + dlon, time_b + dtime), ()))
                    if self.max_neighbor_tokens_to_check > 0 and len(out) >= self.max_neighbor_tokens_to_check:
                        return out[: self.max_neighbor_tokens_to_check]
        return out

    def _tokens_in_vote_window(self, seed: Dict[str, Any], candidate: Dict[str, Any]) -> bool:
        if str(seed.get("incident_type") or "") != str(candidate.get("incident_type") or ""):
            return False

        st = self._token_time(seed)
        ct = self._token_time(candidate)
        if st is None or ct is None:
            return False

        gap = abs((st - ct).total_seconds()) / 3600.0
        if gap > self.window_hours:
            return False

        try:
            dist = haversine_km(
                float(seed["latitude"]),
                float(seed["longitude"]),
                float(candidate["latitude"]),
                float(candidate["longitude"]),
            )
        except Exception:
            return False

        return dist <= self.vote_radius_km

    def _remove_token_fully(self, token_id: int) -> None:
        self._remove_token_index(token_id)
        self._active_tokens.pop(token_id, None)

    def _maybe_prune(self, current_time: Optional[datetime]) -> Dict[str, Any]:
        if current_time is None or self.max_history_hours <= 0:
            return {"ran": False, "removed_tokens": 0, "reason": "no_current_time_or_disabled"}

        should_prune = self.update_count % self.prune_every_updates == 0
        if self._last_prune_time is None:
            should_prune = True
        elif (current_time - self._last_prune_time).total_seconds() / 3600.0 >= self.prune_interval_hours:
            should_prune = True

        if not should_prune:
            return {"ran": False, "removed_tokens": 0, "reason": "cadence_wait"}

        cutoff_seconds = self.max_history_hours * 3600.0
        removed_ids: Set[int] = set()

        for token_id, tok in list(self._active_tokens.items()):
            t = self._token_time(tok)
            if t is None:
                continue
            if (current_time - t).total_seconds() > cutoff_seconds:
                removed_ids.add(token_id)

        # Second safety valve: cap active tokens per incident type.
        by_type: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        for token_id, tok in self._active_tokens.items():
            by_type[str(tok.get("incident_type") or "")].append((token_id, tok))

        for _incident_type, items in by_type.items():
            if self.max_active_tokens_per_type <= 0 or len(items) <= self.max_active_tokens_per_type:
                continue
            items.sort(
                key=lambda item: (
                    self._token_time(item[1]) or datetime.min,
                    safe_float(item[1].get("score"), 0.0),
                ),
                reverse=True,
            )
            for token_id, _tok in items[self.max_active_tokens_per_type :]:
                removed_ids.add(token_id)

        for token_id in removed_ids:
            self._remove_token_fully(token_id)

        # Drop predictions whose support has disappeared or whose last update is
        # too old. This keeps result export from accumulating stale vote windows.
        active_ids = set(self._active_tokens)
        prediction_cutoff_seconds = max(self.max_history_hours, self.default_timeout_hours) * 3600.0
        for pred_id in list(self.predictions):
            support_ids = self._prediction_support_token_ids.get(pred_id, set())
            last_update = self._prediction_updated_at.get(pred_id)
            support_alive = bool(support_ids & active_ids)
            too_old = bool(last_update is not None and (current_time - last_update).total_seconds() > prediction_cutoff_seconds)
            if not support_alive or too_old:
                self.predictions.pop(pred_id, None)
                self._prediction_support_token_ids.pop(pred_id, None)
                self._prediction_updated_at.pop(pred_id, None)

        # Final prediction cap, keeping most recently updated windows.
        if self.max_predictions > 0 and len(self.predictions) > self.max_predictions:
            keep = {
                pred_id
                for pred_id, _updated_at in sorted(
                    self._prediction_updated_at.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[: self.max_predictions]
            }
            for pred_id in list(self.predictions):
                if pred_id not in keep:
                    self.predictions.pop(pred_id, None)
                    self._prediction_support_token_ids.pop(pred_id, None)
                    self._prediction_updated_at.pop(pred_id, None)

        self._last_prune_time = current_time
        self.tokens = sorted(self._active_tokens.values(), key=lambda t: self._token_time(t) or datetime.min)
        return {
            "ran": True,
            "removed_tokens": len(removed_ids),
            "remaining_tokens": len(self._active_tokens),
            "remaining_predictions": len(self.predictions),
        }

    def _update_vote_prediction(
        self,
        *,
        seed: Dict[str, Any],
        cluster: List[Dict[str, Any]],
        support_token_ids: Set[int],
        current_time: Optional[datetime],
    ) -> bool:
        modalities = {str(t.get("modality")) for t in cluster if t.get("modality")}
        total_score = sum(safe_float(t.get("score"), 0.0) for t in cluster)

        if len(modalities) < self.min_modalities or total_score < self.min_total_score:
            return False

        incident_type = str(seed.get("incident_type") or "")
        pred = prediction_from_tokens(
            baseline_name=self.baseline_name,
            method="late_fusion_voting",
            incident_type=incident_type,
            tokens=cluster,
            radius_km=self.default_radius_km,
            timeout_hours=self.default_timeout_hours,
            rationale=(
                f"Late-fusion voting baseline: {len(modalities)} modalities voted for the same incident type "
                f"within {self.vote_radius_km} km and {self.window_hours} h. The implementation used "
                f"incremental bucketed vote windows, token_min_score={self.token_min_score:g}, "
                f"and max_history={self.max_history_hours:g} h."
            ),
        )

        pred_id = self._prediction_key_for_token(seed)
        pred["prediction_id"] = pred_id
        pred["baseline_internal_vote_window_id"] = pred_id
        pred["baseline_support_token_ids"] = sorted(support_token_ids)
        pred["baseline_modalities"] = sorted(modalities)
        pred["baseline_total_vote_score"] = round(float(total_score), 6)

        self.predictions[pred_id] = pred
        self._prediction_support_token_ids[pred_id] = set(support_token_ids)
        if current_time is not None:
            self._prediction_updated_at[pred_id] = current_time
        return True

    def update(self, observation_output: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        new_tokens = self._remember_tokens(observation_output)

        if not new_tokens:
            self._record_timing("baseline_update", time.perf_counter() - start)
            return {
                "baseline_name": self.baseline_name,
                "ran": True,
                "new_tokens": 0,
                "num_predictions": len(self.predictions),
                "skipped_vote_update": True,
                "num_active_tokens": len(self._active_tokens),
            }

        times = [self._token_time(tok) for tok in new_tokens if self._token_time(tok) is not None]
        current_time = max(times) if times else None
        prune_summary = self._maybe_prune(current_time)

        candidate_neighbor_checks = 0
        vote_windows_checked = 0
        vote_windows_emitted = 0

        for seed in new_tokens:
            token_id = self._new_token_id()
            seed["_baseline_token_id"] = token_id
            self._active_tokens[token_id] = seed

            cluster = [seed]
            support_ids: Set[int] = {token_id}

            for neighbor_id in self._neighbor_token_ids(seed):
                neighbor = self._active_tokens.get(neighbor_id)
                if neighbor is None:
                    continue
                candidate_neighbor_checks += 1
                if self._tokens_in_vote_window(seed, neighbor):
                    cluster.append(neighbor)
                    support_ids.add(neighbor_id)

            self._insert_token_index(token_id, seed)
            vote_windows_checked += 1
            if self._update_vote_prediction(
                seed=seed,
                cluster=cluster,
                support_token_ids=support_ids,
                current_time=current_time,
            ):
                vote_windows_emitted += 1

        self.tokens = sorted(self._active_tokens.values(), key=lambda t: self._token_time(t) or datetime.min)

        elapsed = time.perf_counter() - start
        self._record_timing("baseline_update", elapsed)
        return {
            "baseline_name": self.baseline_name,
            "ran": True,
            "new_tokens": len(new_tokens),
            "num_predictions": len(self.predictions),
            "skipped_vote_update": False,
            "num_active_tokens": len(self._active_tokens),
            "candidate_neighbor_checks": candidate_neighbor_checks,
            "vote_windows_checked": vote_windows_checked,
            "vote_windows_emitted": vote_windows_emitted,
            "prune": prune_summary,
            "token_min_score": self.token_min_score,
            "max_history_hours": self.max_history_hours,
            "max_active_tokens_per_type": self.max_active_tokens_per_type,
            "baseline_update_seconds_current": round(elapsed, 6),
        }
