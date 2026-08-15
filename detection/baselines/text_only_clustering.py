#!/usr/bin/env python3
from __future__ import annotations

import math
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .common import (
    StreamingBaselineBase,
    extract_event_tokens,
    haversine_km,
    prediction_from_tokens,
    safe_float,
)


TEXT_SENSOR_TYPES = {
    "text",
    "citizen",
    "citizen_data",
    "twitter",
    "twitter_data",
    "social",
    "social_media",
    "news",
    "news_data",
}


def is_text_observation(observation_output: Dict[str, Any]) -> bool:
    sensor_type = str(observation_output.get("sensor_type") or "").strip().lower()
    provenance = observation_output.get("provenance") if isinstance(observation_output.get("provenance"), dict) else {}
    metadata = observation_output.get("metadata") if isinstance(observation_output.get("metadata"), dict) else {}
    modality = str(provenance.get("modality") or metadata.get("modality") or "").strip().lower()
    return sensor_type in TEXT_SENSOR_TYPES or modality == "text" or "text" in sensor_type


class TextOnlyClusteringBaseline(StreamingBaselineBase):
    """Online text-only space-time clustering baseline.

    This version avoids recomputing connected components over all historical
    text tokens after every report.  It only processes newly arrived text tokens,
    matches them against nearby active text tokens using space/time buckets, and
    incrementally creates or merges clusters.

    This is especially important in mixed real-data streams where most reports
    are CCTV/traffic/air/weather and should not make the text-only baseline do
    any clustering work.
    """

    def __init__(
        self,
        *,
        eps_space_km: float = 5.0,
        eps_time_hours: float = 12.0,
        min_cluster_observations: int = 1,
        min_cluster_score: float = 0.30,
        radius_km: float = 1.5,
        timeout_hours: float = 12.0,
        token_min_score: float = 0.08,
        max_history_hours: Optional[float] = None,
        max_active_tokens_per_type: int = 3000,
        max_tokens_per_cluster: int = 600,
        max_neighbor_tokens_to_check: int = 2500,
        prune_every_updates: int = 100,
        prune_interval_hours: float = 0.5,
    ) -> None:
        super().__init__(
            baseline_name="text_only_clustering",
            default_radius_km=radius_km,
            default_timeout_hours=timeout_hours,
            token_min_score=token_min_score,
        )
        self.eps_space_km = float(eps_space_km)
        self.eps_time_hours = float(eps_time_hours)
        self.min_cluster_observations = int(min_cluster_observations)
        self.min_cluster_score = float(min_cluster_score)

        # Default to only the matching window.  Predictions still receive
        # default_timeout_hours, but active matching does not need to keep all
        # old text tokens forever.
        self.max_history_hours = float(max_history_hours if max_history_hours is not None else eps_time_hours)
        self.max_active_tokens_per_type = int(max_active_tokens_per_type)
        self.max_tokens_per_cluster = int(max_tokens_per_cluster)
        self.max_neighbor_tokens_to_check = int(max_neighbor_tokens_to_check)
        self.prune_every_updates = max(1, int(prune_every_updates))
        self.prune_interval_hours = float(prune_interval_hours)

        self._next_token_id = 0
        self._next_cluster_id = 0

        self._active_tokens: Dict[int, Dict[str, Any]] = {}
        self._token_to_cluster: Dict[int, str] = {}
        self._token_bucket: Dict[int, Tuple[str, Tuple[int, int, int]]] = {}
        self._bucket_index: Dict[str, Dict[Tuple[int, int, int], Set[int]]] = defaultdict(lambda: defaultdict(set))
        self._clusters: Dict[str, Dict[str, Any]] = {}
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
        self._next_cluster_id = 0
        self._active_tokens.clear()
        self._token_to_cluster.clear()
        self._token_bucket.clear()
        self._bucket_index.clear()
        self._clusters.clear()
        self._last_prune_time = None

    @staticmethod
    def _token_time(tok: Dict[str, Any]) -> Optional[datetime]:
        value = tok.get("time")
        return value if isinstance(value, datetime) else None

    def _remember_text_tokens(self, observation_output: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.update_count += 1
        self.observations.append(observation_output)

        # Keep raw observation memory bounded.  The baseline result is carried in
        # predictions/timing; keeping every non-text report object is unnecessary.
        if len(self.observations) > 2000:
            del self.observations[:-2000]

        if not is_text_observation(observation_output):
            return []

        return extract_event_tokens(observation_output, min_score=self.token_min_score)

    def _bucket_steps(self) -> Tuple[float, float, float]:
        lat_step = max(self.eps_space_km / 111.0, 1e-6)
        # LA/California-ish default.  Exact haversine checks below still enforce
        # the true threshold, so this only affects candidate retrieval.
        lon_km_per_degree = 111.0 * math.cos(math.radians(34.0))
        lon_step = max(self.eps_space_km / max(lon_km_per_degree, 1e-6), 1e-6)
        time_step_hours = max(self.eps_time_hours, 1e-6)
        return lat_step, lon_step, time_step_hours

    def _bucket_key(self, tok: Dict[str, Any]) -> Tuple[int, int, int]:
        lat_step, lon_step, time_step_hours = self._bucket_steps()
        t = self._token_time(tok)
        time_bucket = int(math.floor(t.timestamp() / 3600.0 / time_step_hours)) if t is not None else 0
        lat_bucket = int(math.floor(float(tok["latitude"]) / lat_step))
        lon_bucket = int(math.floor(float(tok["longitude"]) / lon_step))
        return lat_bucket, lon_bucket, time_bucket

    def _new_token_id(self) -> int:
        token_id = self._next_token_id
        self._next_token_id += 1
        return token_id

    def _new_cluster_id(self, incident_type: str) -> str:
        cluster_id = f"{incident_type.replace(' ', '_')}__{self._next_cluster_id:08d}"
        self._next_cluster_id += 1
        return cluster_id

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

    def _tokens_connect(self, a: Dict[str, Any], b: Dict[str, Any]) -> bool:
        if str(a.get("incident_type") or "") != str(b.get("incident_type") or ""):
            return False

        at = self._token_time(a)
        bt = self._token_time(b)
        if at is None or bt is None:
            return False

        gap = abs((at - bt).total_seconds()) / 3600.0
        if gap > self.eps_time_hours:
            return False

        try:
            dist = haversine_km(
                float(a["latitude"]),
                float(a["longitude"]),
                float(b["latitude"]),
                float(b["longitude"]),
            )
        except Exception:
            return False

        return dist <= self.eps_space_km

    def _qualifies(self, tokens: Sequence[Dict[str, Any]]) -> bool:
        obs_ids = {str(t.get("obs_id")) for t in tokens if t.get("obs_id") is not None}
        score = sum(safe_float(t.get("score"), 0.0) for t in tokens)
        return not (len(obs_ids) < self.min_cluster_observations and score < self.min_cluster_score)

    def _trim_cluster_tokens(self, cluster: Dict[str, Any]) -> None:
        tokens = list(cluster.get("tokens") or [])
        if self.max_tokens_per_cluster <= 0 or len(tokens) <= self.max_tokens_per_cluster:
            return

        tokens = sorted(
            tokens,
            key=lambda t: (self._token_time(t) or datetime.min, safe_float(t.get("score"), 0.0)),
            reverse=True,
        )[: self.max_tokens_per_cluster]
        tokens.sort(key=lambda t: self._token_time(t) or datetime.min)

        kept_ids = {int(t["_baseline_token_id"]) for t in tokens if "_baseline_token_id" in t}
        for old in list(cluster.get("tokens") or []):
            old_id = old.get("_baseline_token_id")
            if old_id is not None and int(old_id) not in kept_ids:
                self._remove_token_fully(int(old_id), remove_from_cluster=False)

        cluster["tokens"] = tokens
        cluster["token_ids"] = kept_ids

    def _update_prediction_for_cluster(self, cluster_id: str) -> None:
        cluster = self._clusters.get(cluster_id)
        if not cluster:
            self.predictions.pop(cluster_id, None)
            return

        tokens = list(cluster.get("tokens") or [])
        if not tokens or not self._qualifies(tokens):
            self.predictions.pop(cluster_id, None)
            return

        incident_type = str(cluster.get("incident_type") or tokens[0].get("incident_type") or "")
        obs_ids = {str(t.get("obs_id")) for t in tokens if t.get("obs_id") is not None}

        pred = prediction_from_tokens(
            baseline_name=self.baseline_name,
            method="text_only_clustering",
            incident_type=incident_type,
            tokens=tokens,
            radius_km=self.default_radius_km,
            timeout_hours=self.default_timeout_hours,
            rationale=(
                f"Online text-only clustering baseline: {len(obs_ids)} text/citizen/twitter/news semantic observations "
                f"of the same incident type were connected under eps_space={self.eps_space_km} km "
                f"and eps_time={self.eps_time_hours} h. The implementation used "
                f"max_history={self.max_history_hours:g} h and incremental bucketed matching."
            ),
        )
        pred["prediction_id"] = cluster_id
        pred["baseline_internal_cluster_id"] = cluster_id
        self.predictions[cluster_id] = pred

    def _create_cluster(self, tok: Dict[str, Any]) -> str:
        incident_type = str(tok.get("incident_type") or "")
        cluster_id = self._new_cluster_id(incident_type)
        token_id = int(tok["_baseline_token_id"])
        self._clusters[cluster_id] = {
            "cluster_id": cluster_id,
            "incident_type": incident_type,
            "tokens": [tok],
            "token_ids": {token_id},
        }
        self._token_to_cluster[token_id] = cluster_id
        return cluster_id

    def _merge_clusters(self, cluster_ids: Iterable[str]) -> str:
        ids = [cid for cid in dict.fromkeys(cluster_ids) if cid in self._clusters]
        if not ids:
            raise ValueError("Cannot merge empty cluster id list")
        if len(ids) == 1:
            return ids[0]

        ids.sort(key=lambda cid: len(self._clusters[cid].get("tokens") or []), reverse=True)
        root_id = ids[0]
        root = self._clusters[root_id]
        root_tokens = list(root.get("tokens") or [])
        root_token_ids = set(root.get("token_ids") or set())

        for cid in ids[1:]:
            other = self._clusters.pop(cid, None)
            if not other:
                continue
            for tok in other.get("tokens") or []:
                token_id = int(tok["_baseline_token_id"])
                root_tokens.append(tok)
                root_token_ids.add(token_id)
                self._token_to_cluster[token_id] = root_id
            self.predictions.pop(cid, None)

        root_tokens.sort(key=lambda t: self._token_time(t) or datetime.min)
        root["tokens"] = root_tokens
        root["token_ids"] = root_token_ids
        self._trim_cluster_tokens(root)
        return root_id

    def _add_token_to_cluster(self, token_id: int, tok: Dict[str, Any], cluster_id: str) -> None:
        cluster = self._clusters[cluster_id]
        cluster.setdefault("tokens", []).append(tok)
        cluster.setdefault("token_ids", set()).add(token_id)
        cluster["tokens"].sort(key=lambda t: self._token_time(t) or datetime.min)
        self._token_to_cluster[token_id] = cluster_id
        self._trim_cluster_tokens(cluster)

    def _remove_token_fully(self, token_id: int, *, remove_from_cluster: bool = True) -> Optional[str]:
        self._remove_token_index(token_id)
        self._active_tokens.pop(token_id, None)
        cluster_id = self._token_to_cluster.pop(token_id, None)

        if remove_from_cluster and cluster_id is not None and cluster_id in self._clusters:
            cluster = self._clusters[cluster_id]
            cluster["tokens"] = [
                t for t in (cluster.get("tokens") or [])
                if int(t.get("_baseline_token_id", -1)) != int(token_id)
            ]
            cluster["token_ids"] = {
                int(t["_baseline_token_id"]) for t in cluster["tokens"] if "_baseline_token_id" in t
            }
            if not cluster["tokens"]:
                self._clusters.pop(cluster_id, None)
                self.predictions.pop(cluster_id, None)
            else:
                self._update_prediction_for_cluster(cluster_id)

        return cluster_id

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
        removed = 0
        touched_clusters: Set[str] = set()

        for token_id, tok in list(self._active_tokens.items()):
            t = self._token_time(tok)
            if t is None:
                continue
            if (current_time - t).total_seconds() > cutoff_seconds:
                cid = self._remove_token_fully(token_id, remove_from_cluster=True)
                if cid:
                    touched_clusters.add(cid)
                removed += 1

        by_type: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
        for token_id, tok in self._active_tokens.items():
            by_type[str(tok.get("incident_type") or "")].append((token_id, tok))

        for incident_type, items in by_type.items():
            if self.max_active_tokens_per_type <= 0 or len(items) <= self.max_active_tokens_per_type:
                continue
            items.sort(
                key=lambda item: (
                    self._token_time(item[1]) or datetime.min,
                    safe_float(item[1].get("score"), 0.0),
                ),
                reverse=True,
            )
            drop = items[self.max_active_tokens_per_type :]
            for token_id, _ in drop:
                cid = self._remove_token_fully(token_id, remove_from_cluster=True)
                if cid:
                    touched_clusters.add(cid)
                removed += 1

        for cid in touched_clusters:
            if cid in self._clusters:
                self._update_prediction_for_cluster(cid)
            else:
                self.predictions.pop(cid, None)

        self._last_prune_time = current_time
        self.tokens = sorted(self._active_tokens.values(), key=lambda t: self._token_time(t) or datetime.min)
        return {"ran": True, "removed_tokens": removed, "remaining_tokens": len(self._active_tokens)}

    def update(self, observation_output: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        new_tokens = self._remember_text_tokens(observation_output)

        # Critical fast path: non-text reports and text reports with no usable
        # semantic token do not trigger any cluster work.
        if not new_tokens:
            self._record_timing("baseline_update", time.perf_counter() - start)
            return {
                "baseline_name": self.baseline_name,
                "ran": True,
                "text_only": True,
                "new_tokens": 0,
                "num_predictions": len(self.predictions),
                "skipped_cluster_update": True,
                "num_active_tokens": len(self._active_tokens),
                "num_clusters": len(self._clusters),
            }

        touched_clusters: Set[str] = set()
        current_times = [self._token_time(tok) for tok in new_tokens if self._token_time(tok) is not None]
        current_time = max(current_times) if current_times else None

        prune_summary = self._maybe_prune(current_time)

        candidate_neighbor_checks = 0
        exact_matches = 0
        new_cluster_count = 0
        merge_count = 0

        for tok in new_tokens:
            token_id = self._new_token_id()
            tok["_baseline_token_id"] = token_id
            self._active_tokens[token_id] = tok

            neighbor_cluster_ids: Set[str] = set()
            for neighbor_id in self._neighbor_token_ids(tok):
                neighbor = self._active_tokens.get(neighbor_id)
                if neighbor is None:
                    continue
                candidate_neighbor_checks += 1
                if self._tokens_connect(tok, neighbor):
                    exact_matches += 1
                    cid = self._token_to_cluster.get(neighbor_id)
                    if cid:
                        neighbor_cluster_ids.add(cid)

            if not neighbor_cluster_ids:
                cluster_id = self._create_cluster(tok)
                new_cluster_count += 1
            else:
                if len(neighbor_cluster_ids) > 1:
                    merge_count += len(neighbor_cluster_ids) - 1
                cluster_id = self._merge_clusters(neighbor_cluster_ids)
                self._add_token_to_cluster(token_id, tok, cluster_id)

            self._insert_token_index(token_id, tok)
            touched_clusters.add(cluster_id)

        for cluster_id in touched_clusters:
            self._update_prediction_for_cluster(cluster_id)

        self.tokens = sorted(self._active_tokens.values(), key=lambda t: self._token_time(t) or datetime.min)

        elapsed = time.perf_counter() - start
        self._record_timing("baseline_update", elapsed)
        return {
            "baseline_name": self.baseline_name,
            "ran": True,
            "text_only": True,
            "new_tokens": len(new_tokens),
            "num_predictions": len(self.predictions),
            "skipped_cluster_update": False,
            "num_active_tokens": len(self._active_tokens),
            "num_clusters": len(self._clusters),
            "touched_clusters": len(touched_clusters),
            "candidate_neighbor_checks": candidate_neighbor_checks,
            "exact_neighbor_matches": exact_matches,
            "new_clusters": new_cluster_count,
            "merged_clusters": merge_count,
            "prune": prune_summary,
            "token_min_score": self.token_min_score,
            "max_history_hours": self.max_history_hours,
            "max_active_tokens_per_type": self.max_active_tokens_per_type,
            "max_tokens_per_cluster": self.max_tokens_per_cluster,
            "baseline_update_seconds_current": round(elapsed, 6),
        }
