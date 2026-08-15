#!/usr/bin/env python3
"""Fast, non-LLM incident-composition baselines.

These functions intentionally do *not* touch the online/full pipeline.  They are
small offline linkers that can be called by evaluation code on an existing
result directory containing low_level_results_denoised.json, directly on a
low-level JSON file, or on already-denoised in-memory low-level rows supplied by
the evaluator.

Public entry points
-------------------
- simple_proximity_only_linker(...)
- same_type_temporal_overlap_linker(...)
- run_all_composition_baselines(...)

Each function returns an in-memory payload shaped similarly to
high_level_results.json, with a top-level ``high_level_incidents`` list.  Nothing
is written to disk.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

LOW_LEVEL_FILENAME = "low_level_results.json"
DENOISED_LOW_LEVEL_FILENAME = "low_level_results_denoised.json"


@dataclass(frozen=True)
class LowLevelIncident:
    prediction_id: str
    incident_type: str
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    latitude: Optional[float]
    longitude: Optional[float]
    x_km: Optional[float]
    y_km: Optional[float]
    confidence: Optional[float]
    raw: Dict[str, Any]


def norm_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_dt(value: Any) -> Optional[datetime]:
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


def dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if value is None:
            return default
        out = float(value)
        if not math.isfinite(out):
            return default
        return out
    except (TypeError, ValueError):
        return default


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as infile:
        value = json.load(infile)
    return value if isinstance(value, dict) else {}


def resolve_low_level_path(path_or_dir: str | Path, *, prefer_denoised: bool = True) -> Path:
    """Resolve a result directory or explicit low-level file path."""
    path = Path(path_or_dir)
    if path.is_file():
        return path
    if prefer_denoised and (path / DENOISED_LOW_LEVEL_FILENAME).exists():
        return path / DENOISED_LOW_LEVEL_FILENAME
    return path / LOW_LEVEL_FILENAME


def _prediction_interval(item: Dict[str, Any]) -> Tuple[Optional[datetime], Optional[datetime]]:
    interval = item.get("active_interval") if isinstance(item.get("active_interval"), dict) else {}
    start = parse_dt(
        interval.get("start")
        or item.get("start_time")
        or item.get("time_first_hypothesis")
        or item.get("time_first_incident_predicted")
        or item.get("time_last_updated")
    )
    end = parse_dt(
        interval.get("end")
        or item.get("end_time")
        or item.get("time_last_observed")
        or item.get("time_last_updated")
    )
    return start, end


def _weighted_latlon_from_points(points: Any) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(points, list):
        return None, None
    total = 0.0
    lat_sum = 0.0
    lon_sum = 0.0
    for point in points:
        if not isinstance(point, dict):
            continue
        lat = safe_float(point.get("latitude", point.get("lat")), None)
        lon = safe_float(point.get("longitude", point.get("lon")), None)
        if lat is None or lon is None:
            continue
        weight = safe_float(
            point.get("coverage_normalized", point.get("coverage", point.get("mass", 1.0))),
            1.0,
        )
        if weight is None or weight <= 0:
            weight = 1.0
        total += weight
        lat_sum += lat * weight
        lon_sum += lon * weight
    if total <= 0:
        return None, None
    return lat_sum / total, lon_sum / total


def _center_from_affected_region(affected: Any) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(affected, dict):
        return None, None
    center = affected.get("center") if isinstance(affected.get("center"), dict) else {}
    lat = safe_float(center.get("latitude", center.get("lat")), None)
    lon = safe_float(center.get("longitude", center.get("lon")), None)
    if lat is not None and lon is not None:
        return lat, lon
    return _weighted_latlon_from_points(affected.get("support_points"))


def low_level_incident_from_dict(item: Dict[str, Any], *, fallback_id: str) -> LowLevelIncident:
    start, end = _prediction_interval(item)

    lat, lon = _weighted_latlon_from_points(item.get("hypothesis_source_points"))
    if lat is None or lon is None:
        lat, lon = _weighted_latlon_from_points(item.get("propagated_coverage_points"))
    if lat is None or lon is None:
        lat, lon = _center_from_affected_region(item.get("affected_region"))

    x_km = y_km = None
    xy = item.get("source_xy_km")
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        x_km = safe_float(xy[0], None)
        y_km = safe_float(xy[1], None)

    return LowLevelIncident(
        prediction_id=str(item.get("prediction_id") or item.get("pred_id") or fallback_id),
        incident_type=norm_label(item.get("incident_type") or "unknown"),
        start_time=start,
        end_time=end,
        latitude=lat,
        longitude=lon,
        x_km=x_km,
        y_km=y_km,
        confidence=safe_float(item.get("confidence"), None),
        raw=item,
    )


def low_level_incidents_from_rows(rows: Sequence[Any]) -> List[LowLevelIncident]:
    """Convert raw low-level result dictionaries into baseline input objects."""
    return [
        low_level_incident_from_dict(item, fallback_id=f"low_level_{idx:04d}")
        for idx, item in enumerate(rows)
        if isinstance(item, dict)
    ]


def load_low_level_incidents(
    path_or_dir: str | Path,
    *,
    prefer_denoised: bool = True,
    low_level_rows: Optional[Sequence[Any]] = None,
    source_label: Optional[str] = None,
) -> Tuple[List[LowLevelIncident], Path]:
    """Load low-level incidents from disk or evaluator-supplied rows.

    ``low_level_rows`` is intended for evaluate_results.py, which can apply the
    same cumulative-leakage denoising in memory when
    low_level_results_denoised.json has not already been materialized.
    """
    if low_level_rows is not None:
        return low_level_incidents_from_rows(low_level_rows), Path(source_label or "<in_memory_low_level_rows>")

    path = resolve_low_level_path(path_or_dir, prefer_denoised=prefer_denoised)
    if not path.exists():
        return [], path
    data = read_json(path)
    rows = data.get("low_level_incidents", [])
    if not isinstance(rows, list):
        return [], path
    return low_level_incidents_from_rows(rows), path


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0088
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * radius * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def incident_distance_km(a: LowLevelIncident, b: LowLevelIncident) -> Optional[float]:
    if a.latitude is not None and a.longitude is not None and b.latitude is not None and b.longitude is not None:
        return haversine_km(a.latitude, a.longitude, b.latitude, b.longitude)
    if a.x_km is not None and a.y_km is not None and b.x_km is not None and b.y_km is not None:
        return math.hypot(a.x_km - b.x_km, a.y_km - b.y_km)
    return None


def temporal_gap_hours(a: LowLevelIncident, b: LowLevelIncident) -> Optional[float]:
    """Return 0 for overlap; positive gap in hours for disjoint intervals."""
    if a.start_time is None or b.start_time is None:
        return None
    a_end = a.end_time or a.start_time
    b_end = b.end_time or b.start_time
    if a_end < a.start_time:
        a_end = a.start_time
    if b_end < b.start_time:
        b_end = b.start_time
    latest_start = max(a.start_time, b.start_time)
    earliest_end = min(a_end, b_end)
    if earliest_end >= latest_start:
        return 0.0
    if a_end < b.start_time:
        return (b.start_time - a_end).total_seconds() / 3600.0
    return (a.start_time - b_end).total_seconds() / 3600.0


def _connected_components(num_nodes: int, edge_ok: Callable[[int, int], bool]) -> List[List[int]]:
    parent = list(range(num_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if edge_ok(i, j):
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for idx in range(num_nodes):
        groups.setdefault(find(idx), []).append(idx)
    return list(groups.values())


def _incident_type_counts(group: Sequence[LowLevelIncident]) -> Dict[str, int]:
    return dict(Counter(item.incident_type for item in group))


def _majority_type(group: Sequence[LowLevelIncident]) -> str:
    counts = Counter(item.incident_type for item in group if item.incident_type)
    if not counts:
        return "unknown"
    # Counter preserves first occurrence order for ties in modern Python.
    return counts.most_common(1)[0][0]


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else None


def _min(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return min(vals) if vals else None


def _max(values: Iterable[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return max(vals) if vals else None


def _make_composite_payload(
    *,
    method_name: str,
    group_index: int,
    group: Sequence[LowLevelIncident],
    incident_type: str,
    relationship: str,
    parameters: Dict[str, Any],
) -> Dict[str, Any]:
    child_ids = sorted(item.prediction_id for item in group)
    distances: List[Optional[float]] = []
    gaps: List[Optional[float]] = []
    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            distances.append(incident_distance_km(group[i], group[j]))
            gaps.append(temporal_gap_hours(group[i], group[j]))

    avg_conf = _mean(item.confidence for item in group)
    confidence = min(1.0, max(0.0, 0.50 + 0.08 * (len(group) - 2)))
    if avg_conf is not None:
        confidence = round((confidence + avg_conf) / 2.0, 6)

    composite_id = str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"{method_name}:{relationship}:{incident_type}:{'|'.join(child_ids)}",
    ))
    return {
        "composite_id": composite_id,
        "incident_type": incident_type,
        "child_prediction_ids": child_ids,
        "confidence": confidence,
        "links": [
            {
                "child_prediction_id": item.prediction_id,
                "confidence": confidence,
                "relationship": relationship,
            }
            for item in group
        ],
        "composition_reasoning": {
            "method": method_name,
            "group_id": f"baseline_group_{group_index:03d}",
            "relationship": relationship,
            "child_count": len(group),
            "incident_type_counts": _incident_type_counts(group),
            "distance_km": {
                "min": _min(distances),
                "mean": _mean(distances),
                "max": _max(distances),
            },
            "temporal_gap_hours": {
                "min": _min(gaps),
                "mean": _mean(gaps),
                "max": _max(gaps),
            },
            "parameters": parameters,
        },
        "rationale": (
            f"{method_name} linked {len(group)} low-level incidents using "
            f"{relationship} criteria."
        ),
    }


def _payload(
    *,
    method_name: str,
    source_path: Path,
    low_level_incidents: Sequence[LowLevelIncident],
    composites: List[Dict[str, Any]],
    parameters: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": "composition_baseline_v1",
        "method": method_name,
        "low_level_source_file": str(source_path),
        "num_input_low_level_incidents": len(low_level_incidents),
        "num_high_level_incidents": len(composites),
        "high_level_incidents": composites,
        "parameters": parameters,
    }


def simple_proximity_only_linker(
    low_level_results_path_or_dir: str | Path,
    *,
    max_distance_km: float = 20.0,
    min_children: int = 2,
    prefer_denoised: bool = True,
    low_level_rows: Optional[Sequence[Any]] = None,
    source_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Group low-level predictions using only centroid proximity.

    A high-level composite is emitted for every connected component with at
    least ``min_children`` nodes and pairwise graph edges where distance is at
    most ``max_distance_km``.  The emitted high-level type is intentionally the
    generic "operational incident complex" because this baseline does not use
    child incident semantics.
    """
    incidents, source_path = load_low_level_incidents(
        low_level_results_path_or_dir,
        prefer_denoised=prefer_denoised,
        low_level_rows=low_level_rows,
        source_label=source_label,
    )
    parameters = {
        "max_distance_km": float(max_distance_km),
        "min_children": int(min_children),
        "prefer_denoised": bool(prefer_denoised),
    }

    def edge_ok(i: int, j: int) -> bool:
        dist = incident_distance_km(incidents[i], incidents[j])
        return dist is not None and dist <= max_distance_km

    components = _connected_components(len(incidents), edge_ok)
    groups = [component for component in components if len(component) >= min_children]
    composites = [
        _make_composite_payload(
            method_name="simple_proximity_only_linker",
            group_index=idx,
            group=[incidents[i] for i in component],
            incident_type="operational incident complex",
            relationship="proximity_link",
            parameters=parameters,
        )
        for idx, component in enumerate(groups)
    ]
    return _payload(
        method_name="simple_proximity_only_linker",
        source_path=source_path,
        low_level_incidents=incidents,
        composites=composites,
        parameters=parameters,
    )


def same_type_temporal_overlap_linker(
    low_level_results_path_or_dir: str | Path,
    *,
    max_temporal_gap_hours: float = 0.0,
    min_children: int = 2,
    max_distance_km: Optional[float] = None,
    prefer_denoised: bool = True,
    low_level_rows: Optional[Sequence[Any]] = None,
    source_label: Optional[str] = None,
) -> Dict[str, Any]:
    """Group low-level predictions with matching type and overlapping time.

    By default this is a strict temporal-overlap linker: two incidents are
    connected only if they have the same normalized low-level incident type and
    their active intervals overlap.  Set ``max_temporal_gap_hours`` above zero to
    allow a small gap, and set ``max_distance_km`` to additionally restrict
    links to an operational area.
    """
    incidents, source_path = load_low_level_incidents(
        low_level_results_path_or_dir,
        prefer_denoised=prefer_denoised,
        low_level_rows=low_level_rows,
        source_label=source_label,
    )
    parameters = {
        "max_temporal_gap_hours": float(max_temporal_gap_hours),
        "max_distance_km": None if max_distance_km is None else float(max_distance_km),
        "min_children": int(min_children),
        "prefer_denoised": bool(prefer_denoised),
    }

    def edge_ok(i: int, j: int) -> bool:
        a, b = incidents[i], incidents[j]
        if not a.incident_type or a.incident_type == "unknown" or a.incident_type != b.incident_type:
            return False
        gap = temporal_gap_hours(a, b)
        if gap is None or gap > max_temporal_gap_hours:
            return False
        if max_distance_km is not None:
            dist = incident_distance_km(a, b)
            if dist is None or dist > max_distance_km:
                return False
        return True

    components = _connected_components(len(incidents), edge_ok)
    groups = [component for component in components if len(component) >= min_children]
    composites = [
        _make_composite_payload(
            method_name="same_type_temporal_overlap_linker",
            group_index=idx,
            group=[incidents[i] for i in component],
            incident_type=_majority_type([incidents[i] for i in component]),
            relationship="same_type_temporal_overlap_link",
            parameters=parameters,
        )
        for idx, component in enumerate(groups)
    ]
    return _payload(
        method_name="same_type_temporal_overlap_linker",
        source_path=source_path,
        low_level_incidents=incidents,
        composites=composites,
        parameters=parameters,
    )


def run_all_composition_baselines(
    low_level_results_path_or_dir: str | Path,
    *,
    proximity_max_distance_km: float = 20.0,
    same_type_max_temporal_gap_hours: float = 0.0,
    same_type_max_distance_km: Optional[float] = None,
    min_children: int = 2,
    prefer_denoised: bool = True,
    low_level_rows: Optional[Sequence[Any]] = None,
    source_label: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run all composition baselines and return in-memory payloads by name."""
    return {
        "simple_proximity_only_linker": simple_proximity_only_linker(
            low_level_results_path_or_dir,
            max_distance_km=proximity_max_distance_km,
            min_children=min_children,
            prefer_denoised=prefer_denoised,
            low_level_rows=low_level_rows,
            source_label=source_label,
        ),
        "same_type_temporal_overlap_linker": same_type_temporal_overlap_linker(
            low_level_results_path_or_dir,
            max_temporal_gap_hours=same_type_max_temporal_gap_hours,
            max_distance_km=same_type_max_distance_km,
            min_children=min_children,
            prefer_denoised=prefer_denoised,
            low_level_rows=low_level_rows,
            source_label=source_label,
        ),
    }
