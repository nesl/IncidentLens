#!/usr/bin/env python3
"""Common streaming-baseline utilities for incident prediction baselines.

Baselines consume the observation-model output produced by full_pipeline.py and
emit low-level incident predictions with a lightweight, shared schema.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

RESULT_SCHEMA_VERSION = "incident_results.v1"


def now_z() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_datetime(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso_z(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def stable_id(namespace: str, parts: Sequence[Any]) -> str:
    payload = namespace + "|" + "|".join(str(p) for p in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(jsonable(v) for v in value)
    if hasattr(value, "to_dict"):
        try:
            return jsonable(value.to_dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return jsonable(dict(value.__dict__))
        except Exception:
            pass
    return str(value)


def write_json_atomic(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as outfile:
        json.dump(jsonable(payload), outfile, ensure_ascii=False, indent=2, sort_keys=True)
        outfile.write("\n")
    tmp.replace(path)


def read_json_object_if_exists(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as infile:
            value = json.load(infile)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def append_jsonl(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as outfile:
        outfile.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")


def observation_id(obs: Dict[str, Any]) -> str:
    return str(obs.get("report_id") or stable_id("obs", [obs.get("report_date"), obs.get("sensor_id"), obs.get("sensor_type")]))


def observation_time(obs: Dict[str, Any]) -> Optional[datetime]:
    return parse_datetime(obs.get("report_date"))


def observation_location(obs: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    loc = obs.get("location") if isinstance(obs.get("location"), dict) else {}
    lat = loc.get("latitude", loc.get("lat"))
    lon = loc.get("longitude", loc.get("lon"))
    try:
        if lat is None or lon is None:
            return None
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def label_names(labels: Iterable[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    for item in labels or []:
        if isinstance(item, dict) and item.get("name"):
            out.append(str(item.get("name")))
    return sorted(set(out))


def best_effect_score(obs: Dict[str, Any]) -> float:
    return max([safe_float(e.get("score"), 0.0) for e in obs.get("observed_effects", []) if isinstance(e, dict)] or [0.0])


def extract_event_tokens(obs: Dict[str, Any], *, min_score: float = 0.0) -> List[Dict[str, Any]]:
    """Convert one observation-model output into incident-type event tokens."""
    loc = observation_location(obs)
    dt = observation_time(obs)
    if loc is None or dt is None:
        return []
    effects = [e for e in obs.get("observed_effects", []) if isinstance(e, dict)]
    incidents = [i for i in obs.get("possible_incidents", []) if isinstance(i, dict)]
    if not effects or not incidents:
        return []
    best_eff = max([safe_float(e.get("score"), 0.0) for e in effects] or [0.0])
    tokens: List[Dict[str, Any]] = []
    for inc in incidents:
        inc_type = str(inc.get("name") or "").strip()
        if not inc_type:
            continue
        inc_score = safe_float(inc.get("score"), 0.0)
        score = clamp01(best_eff * max(inc_score, 0.001))
        if score < min_score:
            continue
        tokens.append({
            "obs_id": observation_id(obs),
            "time": dt,
            "time_iso": iso_z(dt),
            "latitude": loc[0],
            "longitude": loc[1],
            "sensor_id": obs.get("sensor_id"),
            "sensor_type": obs.get("sensor_type"),
            "modality": obs.get("sensor_type"),
            "incident_type": inc_type,
            "score": score,
            "incident_score": inc_score,
            "best_effect_score": best_eff,
            "effects": label_names(effects),
            "effect_evidence": [str(e.get("evidence")) for e in effects if e.get("evidence")],
            "incident_evidence": [str(inc.get("evidence"))] if inc.get("evidence") else [],
        })
    return tokens


def centroid(tokens: Sequence[Dict[str, Any]]) -> Optional[Tuple[float, float]]:
    if not tokens:
        return None
    total = sum(max(0.001, safe_float(t.get("score"), 1.0)) for t in tokens)
    if total <= 0:
        total = float(len(tokens))
    lat = sum(float(t["latitude"]) * max(0.001, safe_float(t.get("score"), 1.0)) for t in tokens) / total
    lon = sum(float(t["longitude"]) * max(0.001, safe_float(t.get("score"), 1.0)) for t in tokens) / total
    return lat, lon


def spatial_spread_km(tokens: Sequence[Dict[str, Any]], center: Tuple[float, float]) -> float:
    if not tokens:
        return 0.0
    return max(haversine_km(center[0], center[1], float(t["latitude"]), float(t["longitude"])) for t in tokens)


def token_points(tokens: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pts = []
    seen = set()
    for t in tokens:
        key = (round(float(t["latitude"]), 7), round(float(t["longitude"]), 7), str(t.get("obs_id")))
        if key in seen:
            continue
        seen.add(key)
        pts.append({
            "observation_id": t.get("obs_id"),
            "latitude": float(t["latitude"]),
            "longitude": float(t["longitude"]),
            "score": round(safe_float(t.get("score"), 0.0), 6),
            "sensor_type": t.get("sensor_type"),
            "time": t.get("time_iso"),
        })
    return pts


def prediction_from_tokens(
    *,
    baseline_name: str,
    method: str,
    incident_type: str,
    tokens: Sequence[Dict[str, Any]],
    radius_km: float,
    timeout_hours: float,
    rationale: str,
    min_state: str = "active",
) -> Dict[str, Any]:
    toks = list(tokens)
    times = sorted([t["time"] for t in toks if isinstance(t.get("time"), datetime)])
    center = centroid(toks) or (float(toks[0]["latitude"]), float(toks[0]["longitude"]))
    spread = spatial_spread_km(toks, center)
    radius = max(float(radius_km), spread + float(radius_km) * 0.25)
    start = times[0] if times else None
    last = times[-1] if times else None
    end = (last + timedelta(hours=float(timeout_hours))) if last is not None else None
    obs_ids = sorted({str(t.get("obs_id")) for t in toks if t.get("obs_id")})
    modalities = sorted({str(t.get("modality")) for t in toks if t.get("modality")})
    effects = sorted({e for t in toks for e in t.get("effects", [])})
    confidence = clamp01(sum(safe_float(t.get("score"), 0.0) for t in toks) / max(1.0, math.sqrt(len(toks)) * 1.2))
    pred_id = stable_id(baseline_name, [method, incident_type, "|".join(obs_ids), iso_z(start)])
    start_iso = iso_z(start)
    end_iso = iso_z(end)
    affected_region = {
        "kind": "point_buffer_union_summary",
        "geometry_type": "point_buffer_union",
        "center": {"latitude": center[0], "longitude": center[1]},
        "radius_km": round(radius, 6),
        "support_points": token_points(toks),
        "reconstruct_hull_from_points": True,
    }
    return {
        # Canonical baseline schema fields used in the paper/evaluation notes.
        "pred_id": pred_id,
        "method": method,
        "incident_type": incident_type,
        "start_time": start_iso,
        "end_time": end_iso,
        "affected_region": affected_region,
        "confidence": round(confidence, 6),
        "supporting_observations": obs_ids,
        # Compatibility fields matching the full_pipeline / IncidentLens export format.
        "prediction_id": pred_id,
        "baseline_name": baseline_name,
        "level": "low_level",
        "state": min_state,
        "active_interval": {"start": start_iso, "end": end_iso, "end_inferred_from_timeout": True},
        "time_first_hypothesis": start_iso,
        "time_first_incident_predicted": start_iso,
        "time_last_observed": iso_z(last),
        "state_times": {min_state: start_iso} if start is not None else {},
        "supporting_evidence_summary": {
            "num_observations": len(obs_ids),
            "sensor_types": modalities,
            "effects": effects,
            "total_token_score": round(sum(safe_float(t.get("score"), 0.0) for t in toks), 6),
        },
        "rationale": rationale,
    }


@dataclass
class StreamingBaselineBase:
    baseline_name: str
    token_min_score: float = 0.08
    default_radius_km: float = 1.0
    default_timeout_hours: float = 6.0
    observations: List[Dict[str, Any]] = field(default_factory=list)
    tokens: List[Dict[str, Any]] = field(default_factory=list)
    predictions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    update_count: int = 0
    timing: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def reset(self) -> None:
        self.observations.clear()
        self.tokens.clear()
        self.predictions.clear()
        self.update_count = 0
        self.timing.clear()

    def update(self, observation_output: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def _remember(self, observation_output: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.update_count += 1
        self.observations.append(observation_output)
        new_tokens = extract_event_tokens(observation_output, min_score=self.token_min_score)
        self.tokens.extend(new_tokens)
        return new_tokens

    def _record_timing(self, component: str, seconds: float) -> None:
        stats = self.timing.setdefault(component, {"count": 0.0, "total_seconds": 0.0})
        stats["count"] += 1.0
        stats["total_seconds"] += float(seconds)
        stats["avg_seconds"] = stats["total_seconds"] / max(1.0, stats["count"])
        stats["avg_ms"] = stats["avg_seconds"] * 1000.0

    def visible_predictions(self) -> List[Dict[str, Any]]:
        return sorted(self.predictions.values(), key=lambda p: (str(p.get("active_interval", {}).get("start")), str(p.get("prediction_id"))))

    def export_result_summaries(self, *, result_dir: str | Path, scope: Dict[str, Any], last_output: Optional[Dict[str, Any]] = None) -> None:
        result_dir = Path(result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        now = now_z()
        low_payload = {
            "schema_version": RESULT_SCHEMA_VERSION,
            "baseline_name": self.baseline_name,
            "scope": scope,
            "updated_at": now,
            "num_low_level_incidents": len(self.predictions),
            "low_level_incidents": self.visible_predictions(),
        }
        high_payload = {
            "schema_version": RESULT_SCHEMA_VERSION,
            "baseline_name": self.baseline_name,
            "scope": scope,
            "updated_at": now,
            "num_high_level_incidents": 0,
            "high_level_incidents": [],
            "note": "This baseline emits only low-level incident predictions.",
        }
        timing_payload = read_json_object_if_exists(result_dir / "timing.json")
        timing_payload.setdefault("schema_version", RESULT_SCHEMA_VERSION)
        timing_payload["baseline_name"] = self.baseline_name
        timing_payload["scope"] = scope
        timing_payload["updated_at"] = now
        timing_payload["num_observations"] = len(self.observations)
        timing_payload["num_event_tokens"] = len(self.tokens)
        timing_payload["num_predictions"] = len(self.predictions)
        timing_payload["by_component"] = {
            name: {
                "count": int(stats.get("count", 0.0)),
                "total_seconds": round(stats.get("total_seconds", 0.0), 6),
                "avg_seconds": round(stats.get("avg_seconds", 0.0), 6),
                "avg_ms": round(stats.get("avg_ms", 0.0), 3),
            }
            for name, stats in self.timing.items()
        }
        if last_output is not None and isinstance(last_output.get("_timing"), dict):
            # Keep the full-pipeline observation-model/cache timings alongside baseline timings.
            obs_stats = timing_payload.setdefault("observation_pipeline_components", {})
            for key, value in last_output.get("_timing", {}).items():
                if not isinstance(value, (int, float)):
                    continue
                stats = obs_stats.setdefault(key, {"count": 0, "total_seconds": 0.0})
                stats["count"] = int(stats.get("count") or 0) + 1
                stats["total_seconds"] = round(float(stats.get("total_seconds") or 0.0) + float(value), 6)
                stats["avg_seconds"] = round(stats["total_seconds"] / max(1, stats["count"]), 6)
                stats["avg_ms"] = round(stats["avg_seconds"] * 1000.0, 3)
        write_json_atomic(result_dir / "low_level_results.json", low_payload)
        write_json_atomic(result_dir / "high_level_results.json", high_payload)
        write_json_atomic(result_dir / "timing.json", timing_payload)
