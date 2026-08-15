#!/usr/bin/env python3
"""Predict final incident records from clustered candidate incidents.

The incident prediction module consumes candidate incidents produced by
`incident_clustering.py` and emits final incident records:

    E_hat_k = (c_hat_k, S_hat_k, A_hat_k(t), I_hat_k, phi_hat_k, p_hat_k, O_k)

where each prediction includes an incident type, source region, affected region,
active interval, state, confidence, and supporting evidence.

The detector remains hypothesis/cluster driven. LLM reasoning is optional and
bounded: when enabled, the LLM only receives structured candidate summaries,
recent incident memory, and interpretation criteria, and must return structured
JSON. A deterministic heuristic fallback is provided for development.
"""

from __future__ import annotations

import copy
import json
import math
import re
import sys
import uuid
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:  # package execution
    from detection.incident_clustering import CandidateIncident  # type: ignore
except Exception:  # script/local execution
    try:
        from incident_clustering import CandidateIncident  # type: ignore
    except Exception:  # very defensive fallback for isolated testing
        CandidateIncident = Any  # type: ignore

try:
    from detection.hypothesis_proposal import GridConfig, iso_z, parse_datetime, write_json  # type: ignore
except Exception:
    try:
        from hypothesis_proposal import GridConfig, iso_z, parse_datetime, write_json  # type: ignore
    except Exception:
        GridConfig = Any  # type: ignore

        def parse_datetime(value: Any) -> Optional[datetime]:
            if value is None or value == "":
                return None
            text = str(value)
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            try:
                dt = datetime.fromisoformat(text)
            except ValueError:
                return None
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)

        def iso_z(dt: datetime) -> str:
            return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

        def write_json(path: str | Path, value: Dict[str, Any], *, overwrite: bool = True) -> Path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and not overwrite:
                raise FileExistsError(path)
            with path.open("w", encoding="utf-8") as outfile:
                json.dump(value, outfile, ensure_ascii=False, indent=2, sort_keys=True)
                outfile.write("\n")
            return path


DEFAULT_INCIDENT_PREDICTION_LAYER = "incident_predictions"
DEFAULT_INCIDENT_PREDICTION_POLYGON_COVERAGE_LAYER = "incident_prediction_polygon_coverage"
PREDICTION_SCHEMA_VERSION = "incident_prediction.v1"
MEMORY_SCHEMA_VERSION = "incident_memory.v1"

LOW_LEVEL_STATES = {"hypothesized", "active", "decaying", "ended", "rejected"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def slugify(value: Any, *, max_len: int = 90) -> str:
    text = str(value or "unknown").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return (text or "unknown")[:max_len]


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def read_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as infile:
        value = json.load(infile)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def append_jsonl(path: str | Path, values: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as outfile:
        for value in values:
            outfile.write(json.dumps(value, ensure_ascii=False) + "\n")
            count += 1
    return count


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def candidate_to_dict(candidate: Any) -> Dict[str, Any]:
    if isinstance(candidate, dict):
        return candidate
    if hasattr(candidate, "to_dict"):
        value = candidate.to_dict()
        if isinstance(value, dict):
            return value
    if hasattr(candidate, "__dict__"):
        try:
            return asdict(candidate)  # dataclass
        except Exception:
            return dict(candidate.__dict__)
    return {}


def get_candidate_id(candidate: Any) -> str:
    if isinstance(candidate, dict):
        return str(candidate.get("candidate_id") or uuid.uuid4())
    return str(getattr(candidate, "candidate_id", None) or uuid.uuid4())


def get_candidate_state(candidate: Any) -> str:
    if isinstance(candidate, dict):
        return str(candidate.get("state") or "hypothesized")
    return str(getattr(candidate, "state", "hypothesized") or "hypothesized")


def get_candidate_type(candidate: Any) -> str:
    if isinstance(candidate, dict):
        return str(candidate.get("incident_type") or "unknown")
    return str(getattr(candidate, "incident_type", "unknown") or "unknown")


def get_candidate_mass(candidate: Any) -> float:
    if isinstance(candidate, dict):
        return safe_float(candidate.get("cluster_mass"), 0.0)
    return safe_float(getattr(candidate, "cluster_mass", 0.0), 0.0)


def get_candidate_time(candidate: Any) -> str:
    if isinstance(candidate, dict):
        return str(candidate.get("estimated_start_time") or "")
    return str(getattr(candidate, "estimated_start_time", "") or "")


def get_candidate_affectedness(candidate: Any) -> List[Dict[str, Any]]:
    if isinstance(candidate, dict):
        cells = candidate.get("affectedness_map") or []
    else:
        cells = getattr(candidate, "affectedness_map", []) or []
    return [c for c in cells if isinstance(c, dict)]


def get_candidate_source_region(candidate: Any) -> Dict[str, Any]:
    if isinstance(candidate, dict):
        value = candidate.get("source_region_summary") or {}
    else:
        value = getattr(candidate, "source_region_summary", {}) or {}
    return value if isinstance(value, dict) else {}


def get_candidate_support(candidate: Any) -> Dict[str, Any]:
    if isinstance(candidate, dict):
        value = candidate.get("supporting_evidence") or {}
    else:
        value = getattr(candidate, "supporting_evidence", {}) or {}
    return value if isinstance(value, dict) else {}


def get_candidate_stability(candidate: Any) -> Dict[str, Any]:
    if isinstance(candidate, dict):
        value = candidate.get("stability") or {}
    else:
        value = getattr(candidate, "stability", {}) or {}
    return value if isinstance(value, dict) else {}


def candidate_centroid(candidate: Any) -> Optional[Tuple[float, float]]:
    src = get_candidate_source_region(candidate)
    lat = src.get("latitude", src.get("lat"))
    lon = src.get("longitude", src.get("lon"))
    try:
        if lat is not None and lon is not None:
            return float(lat), float(lon)
    except (TypeError, ValueError):
        pass
    cells = get_candidate_affectedness(candidate)
    if not cells:
        return None
    weights: List[float] = []
    lats: List[float] = []
    lons: List[float] = []
    for cell in cells:
        lat = cell.get("latitude", cell.get("lat"))
        lon = cell.get("longitude", cell.get("lon"))
        try:
            if lat is None or lon is None:
                continue
            lats.append(float(lat))
            lons.append(float(lon))
            weights.append(max(0.001, safe_float(cell.get("coverage_normalized", cell.get("coverage")), 1.0)))
        except (TypeError, ValueError):
            continue
    if not lats:
        return None
    total = sum(weights) or len(weights)
    return sum(a * w for a, w in zip(lats, weights)) / total, sum(a * w for a, w in zip(lons, weights)) / total


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def extract_json_object(text: str) -> Dict[str, Any]:
    text = str(text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        value = json.loads(text[start : end + 1])
        if isinstance(value, dict):
            return value
    raise ValueError("LLM did not return a JSON object")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class IncidentPrediction:
    prediction_id: str
    incident_type: str
    source_region: Dict[str, Any]
    affected_region: Dict[str, Any]
    active_interval: Dict[str, Optional[str]]
    state: str
    confidence: float
    supporting_evidence: Dict[str, Any]
    candidate_ids: List[str]
    level: str = "low_level"  # low_level or high_level/composed
    rationale: str = ""
    llm_assessment: Dict[str, Any] = field(default_factory=dict)
    composition: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionHistoryItem:
    prediction_id: str
    incident_type: str
    state: str
    confidence: float
    source_region: Dict[str, Any]
    affected_region: Dict[str, Any]
    active_interval: Dict[str, Optional[str]]
    candidate_ids: List[str]
    level: str
    updated_at: str


# ---------------------------------------------------------------------------
# Incident memory and composition
# ---------------------------------------------------------------------------


class IncidentMemory:
    """Recent incident memory M_t used for merge/compose decisions."""

    def __init__(self, *, max_records: int = 200, window_hours: float = 24.0) -> None:
        self.max_records = int(max_records)
        self.window_hours = float(window_hours)
        self.records: Dict[str, IncidentPrediction] = {}

    def prune(self, *, reference_time: Optional[datetime] = None) -> None:
        reference_time = reference_time or now_utc()
        cutoff = reference_time - timedelta(hours=self.window_hours)
        keep: Dict[str, IncidentPrediction] = {}
        for key, rec in self.records.items():
            dt = parse_datetime(rec.updated_at)
            if dt is None or dt >= cutoff:
                keep[key] = rec
        if len(keep) > self.max_records:
            selected = sorted(keep.values(), key=lambda r: (safe_float(r.confidence), r.updated_at), reverse=True)[: self.max_records]
            keep = {r.prediction_id: r for r in selected}
        self.records = keep

    def upsert(self, prediction: IncidentPrediction) -> None:
        self.records[prediction.prediction_id] = prediction
        self.prune()

    def extend(self, predictions: Sequence[IncidentPrediction]) -> None:
        for pred in predictions:
            self.records[pred.prediction_id] = pred
        self.prune()

    def recent(self, *, exclude_ids: Optional[set[str]] = None) -> List[IncidentPrediction]:
        exclude_ids = exclude_ids or set()
        return [p for p in self.records.values() if p.prediction_id not in exclude_ids]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "max_records": self.max_records,
            "window_hours": self.window_hours,
            "num_records": len(self.records),
            "records": [p.to_dict() for p in sorted(self.records.values(), key=lambda p: p.updated_at, reverse=True)],
        }

    def save(self, path: str | Path) -> Path:
        return write_json(path, self.to_dict(), overwrite=True)


# ---------------------------------------------------------------------------
# Prediction logic
# ---------------------------------------------------------------------------


def aggregate_cells_from_candidates(candidates: Sequence[Any], *, max_cells: int = 100) -> List[Dict[str, Any]]:
    by_cell: Dict[str, Dict[str, Any]] = {}
    for candidate in candidates:
        mass = max(0.0, get_candidate_mass(candidate))
        for cell in get_candidate_affectedness(candidate):
            try:
                i = int(cell["i"])
                j = int(cell["j"])
            except (KeyError, TypeError, ValueError):
                continue
            key = f"{i}_{j}"
            if key not in by_cell:
                by_cell[key] = {
                    "cell_id": key,
                    "i": i,
                    "j": j,
                    "latitude": cell.get("latitude"),
                    "longitude": cell.get("longitude"),
                    "coverage": 0.0,
                    "num_candidate_cells": 0,
                }
            by_cell[key]["coverage"] += max(0.001, mass) * max(0.05, safe_float(cell.get("coverage_normalized", cell.get("coverage")), 1.0))
            by_cell[key]["num_candidate_cells"] += 1

    cells = sorted(by_cell.values(), key=lambda item: safe_float(item.get("coverage")), reverse=True)[:max_cells]
    max_cov = max((safe_float(c.get("coverage")) for c in cells), default=0.0)
    if max_cov > 0:
        for cell in cells:
            cell["coverage_normalized"] = clamp01(safe_float(cell.get("coverage")) / max_cov)
    return cells


def summarize_region(candidates: Sequence[Any], *, grid_config: Optional[Any] = None, max_cells: int = 100) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cells = aggregate_cells_from_candidates(candidates, max_cells=max_cells)
    centroids = [candidate_centroid(c) for c in candidates]
    centroids = [c for c in centroids if c is not None]
    masses = [max(0.001, get_candidate_mass(c)) for c, loc in zip(candidates, [candidate_centroid(x) for x in candidates]) if loc is not None]

    if centroids:
        if len(masses) != len(centroids):
            masses = [1.0] * len(centroids)
        total = sum(masses) or len(masses)
        lat = sum(c[0] * w for c, w in zip(centroids, masses)) / total
        lon = sum(c[1] * w for c, w in zip(centroids, masses)) / total
    elif cells:
        lat_vals = [safe_float(c.get("latitude")) for c in cells if c.get("latitude") is not None]
        lon_vals = [safe_float(c.get("longitude")) for c in cells if c.get("longitude") is not None]
        lat = sum(lat_vals) / len(lat_vals) if lat_vals else None
        lon = sum(lon_vals) / len(lon_vals) if lon_vals else None
    else:
        lat = lon = None

    centroid_cell = None
    if lat is not None and lon is not None and grid_config is not None:
        try:
            i, j = grid_config.latlon_to_index(float(lat), float(lon), clamp=True)
            centroid_cell = {"i": i, "j": j, "cell_id": f"{i}_{j}"}
        except Exception:
            centroid_cell = None

    all_lats = [safe_float(c.get("latitude")) for c in cells if c.get("latitude") is not None]
    all_lons = [safe_float(c.get("longitude")) for c in cells if c.get("longitude") is not None]
    source_region = {
        "latitude": lat,
        "longitude": lon,
        "centroid_cell": centroid_cell,
        "num_candidate_incidents": len(candidates),
    }
    if all_lats and all_lons:
        source_region["bbox"] = {
            "lat_min": min(all_lats),
            "lat_max": max(all_lats),
            "lon_min": min(all_lons),
            "lon_max": max(all_lons),
        }

    affected_region = {
        "representation": "cell_cluster_and_propagated_area",
        "cells": cells,
        "num_cells": len(cells),
        "description": "Aggregate affectedness cells from clustered hypothesis coverage maps; can include present and projected future coverage.",
    }
    return source_region, affected_region


def estimate_active_interval(candidates: Sequence[Any], *, default_now: Optional[datetime] = None) -> Dict[str, Optional[str]]:
    starts: List[datetime] = []
    for candidate in candidates:
        dt = parse_datetime(get_candidate_time(candidate))
        if dt is not None:
            starts.append(dt)
    default_now = default_now or now_utc()
    start = min(starts) if starts else default_now
    states = {get_candidate_state(c) for c in candidates}
    end: Optional[str] = None
    if states and states.issubset({"ended", "rejected"}):
        end = iso_z(default_now)
    return {"start": iso_z(start), "end": end}


def heuristic_confidence(candidate: Any) -> float:
    mass = get_candidate_mass(candidate)
    state = get_candidate_state(candidate)
    support = get_candidate_support(candidate)
    stability = get_candidate_stability(candidate)

    mass_score = clamp01(mass * 5.0)  # active hypothesis masses are normalized; this keeps scores interpretable.
    report_score = clamp01(num_supporting_reports(candidate) / 4.0)
    sensor_score = clamp01(max(num_sensor_types(candidate), num_sensor_ids(candidate)) / 3.0)
    stability_score = clamp01(stability_signal(candidate))
    state_bonus = {"active": 0.12, "hypothesized": 0.0, "decaying": -0.08, "ended": -0.25, "rejected": -0.4}.get(state, 0.0)
    return clamp01(0.35 * mass_score + 0.25 * report_score + 0.15 * sensor_score + 0.25 * stability_score + state_bonus)


def heuristic_state(candidate: Any, confidence: float) -> str:
    state = get_candidate_state(candidate)
    if state == "rejected" or confidence < 0.12:
        return "rejected"
    if state == "ended":
        return "ended"
    if state == "decaying":
        return "decaying"
    if confidence >= 0.62 and state in {"active", "hypothesized"}:
        return "active"
    return "hypothesized"


def low_level_prediction_from_candidate(
    candidate: Any,
    *,
    grid_config: Optional[Any],
    assessment: Optional[Dict[str, Any]] = None,
    max_cells: int = 100,
) -> IncidentPrediction:
    assessment = assessment or {}
    candidate_id = get_candidate_id(candidate)
    incident_type = str(assessment.get("incident_type") or get_candidate_type(candidate))
    source_region, affected_region = summarize_region([candidate], grid_config=grid_config, max_cells=max_cells)
    confidence = clamp01(safe_float(assessment.get("confidence"), heuristic_confidence(candidate)))
    state = str(assessment.get("state") or heuristic_state(candidate, confidence))
    if state not in LOW_LEVEL_STATES:
        state = heuristic_state(candidate, confidence)
    interval = estimate_active_interval([candidate])
    support = get_candidate_support(candidate)
    prediction_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"low|{candidate_id}|{incident_type}"))
    return IncidentPrediction(
        prediction_id=prediction_id,
        incident_type=incident_type,
        source_region=source_region,
        affected_region=affected_region,
        active_interval=interval,
        state=state,
        confidence=confidence,
        supporting_evidence={
            "candidate_id": candidate_id,
            "cluster_mass": get_candidate_mass(candidate),
            "candidate_state": get_candidate_state(candidate),
            "supporting_evidence": support,
            "member_particle_ids": candidate_to_dict(candidate).get("member_particle_ids", []),
        },
        candidate_ids=[candidate_id],
        level="low_level",
        rationale=str(assessment.get("rationale") or f"Candidate {candidate_id[:8]} has cluster mass {get_candidate_mass(candidate):.4f} and state {get_candidate_state(candidate)}."),
        llm_assessment=assessment,
        updated_at=iso_z(now_utc()),
    )


def cluster_predictions_for_composition(
    predictions: Sequence[IncidentPrediction],
    *,
    max_distance_km: float = 12.0,
    min_confidence: float = 0.25,
) -> List[List[IncidentPrediction]]:
    usable = [p for p in predictions if p.state in {"hypothesized", "active", "decaying"} and p.confidence >= min_confidence]
    groups: List[List[IncidentPrediction]] = []
    used: set[str] = set()
    for p in sorted(usable, key=lambda x: x.confidence, reverse=True):
        if p.prediction_id in used:
            continue
        group = [p]
        used.add(p.prediction_id)
        p_lat = p.source_region.get("latitude")
        p_lon = p.source_region.get("longitude")
        for q in usable:
            if q.prediction_id in used:
                continue
            q_lat = q.source_region.get("latitude")
            q_lon = q.source_region.get("longitude")
            if p_lat is None or p_lon is None or q_lat is None or q_lon is None:
                continue
            distance = haversine_km(float(p_lat), float(p_lon), float(q_lat), float(q_lon))
            same_type = p.incident_type == q.incident_type
            related = same_type or {p.incident_type, q.incident_type} & {"wildfire", "fire", "road closure", "road vehicle accident", "flood"}
            if related and distance <= max_distance_km:
                group.append(q)
                used.add(q.prediction_id)
        if len(group) >= 2:
            groups.append(group)
    return groups


def high_level_prediction_from_group(
    group: Sequence[IncidentPrediction],
    *,
    grid_config: Optional[Any],
    max_cells: int = 160,
    assessment: Optional[Dict[str, Any]] = None,
) -> IncidentPrediction:
    assessment = assessment or {}
    types = [p.incident_type for p in group]
    dominant = max(set(types), key=types.count) if types else "incident"
    unique_types = sorted(set(types))
    if len(unique_types) == 1:
        incident_type = str(assessment.get("incident_type") or f"regional {dominant}")
    else:
        incident_type = str(assessment.get("incident_type") or "composed regional disruption")

    pseudo_candidates = []
    for p in group:
        pseudo_candidates.append(
            {
                "candidate_id": p.prediction_id,
                "incident_type": p.incident_type,
                "state": p.state,
                "cluster_mass": p.confidence,
                "source_region_summary": p.source_region,
                "estimated_start_time": (p.active_interval or {}).get("start"),
                "affectedness_map": (p.affected_region or {}).get("cells", []),
                "supporting_evidence": p.supporting_evidence,
                "stability": {"stability_score": p.confidence},
            }
        )
    source_region, affected_region = summarize_region(pseudo_candidates, grid_config=grid_config, max_cells=max_cells)
    confidence = clamp01(safe_float(assessment.get("confidence"), sum(p.confidence for p in group) / max(1, len(group)) + 0.08 * min(3, len(group) - 1)))
    states = [p.state for p in group]
    if "active" in states and confidence >= 0.55:
        default_state = "active"
    elif "decaying" in states:
        default_state = "decaying"
    else:
        default_state = "hypothesized"
    state = str(assessment.get("state") or default_state)
    starts = [(p.active_interval or {}).get("start") for p in group]
    dts = [parse_datetime(s) for s in starts if s]
    dts = [d for d in dts if d is not None]
    interval = {"start": iso_z(min(dts)) if dts else iso_z(now_utc()), "end": None}
    component_ids = [p.prediction_id for p in group]
    prediction_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "high|" + "|".join(sorted(component_ids))))
    return IncidentPrediction(
        prediction_id=prediction_id,
        incident_type=incident_type,
        source_region=source_region,
        affected_region=affected_region,
        active_interval=interval,
        state=state,
        confidence=confidence,
        supporting_evidence={
            "component_prediction_ids": component_ids,
            "component_incident_types": unique_types,
            "component_states": states,
            "component_confidences": [p.confidence for p in group],
        },
        candidate_ids=[cid for p in group for cid in p.candidate_ids],
        level="high_level",
        rationale=str(assessment.get("rationale") or f"Composes {len(group)} nearby low-level incident predictions: {', '.join(unique_types)}."),
        llm_assessment=assessment,
        composition={"component_prediction_ids": component_ids, "mode": "spatiotemporal_composition"},
        updated_at=iso_z(now_utc()),
    )




# ---------------------------------------------------------------------------
# Evidence-aware symbolic sampling and anonymization for LLM pruning
# ---------------------------------------------------------------------------


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if value is None:
        return []
    return [value]


def num_supporting_reports(candidate: Any) -> int:
    support = get_candidate_support(candidate)
    value = support.get("num_reports")
    if value is not None:
        return max(0, int(safe_float(value, 0.0)))
    return len({str(x) for x in _as_list(support.get("report_ids")) if x is not None})


def num_sensor_types(candidate: Any) -> int:
    support = get_candidate_support(candidate)
    value = support.get("num_sensor_types")
    if value is not None:
        return max(0, int(safe_float(value, 0.0)))
    return len({str(x) for x in _as_list(support.get("sensor_types")) if x is not None})


def num_sensor_ids(candidate: Any) -> int:
    support = get_candidate_support(candidate)
    value = support.get("num_sensors")
    if value is not None:
        return max(0, int(safe_float(value, 0.0)))
    return len({str(x) for x in _as_list(support.get("sensor_ids")) if x is not None})


def num_effects(candidate: Any) -> int:
    support = get_candidate_support(candidate)
    return len({str(x) for x in _as_list(support.get("effects")) if x is not None})


def stability_signal(candidate: Any) -> float:
    stability = get_candidate_stability(candidate)
    explicit = stability.get("stability_score", stability.get("score"))
    if explicit is not None:
        return clamp01(safe_float(explicit, 0.5))
    age_score = clamp01(safe_float(stability.get("age_updates"), 1.0) / 3.0)
    support_score = clamp01(safe_float(stability.get("recent_support_count"), num_supporting_reports(candidate)) / 3.0)
    history = [safe_float(x) for x in _as_list(stability.get("mass_history"))]
    if len(history) >= 2 and max(history) > 0:
        trend_score = clamp01(history[-1] / max(history))
    else:
        trend_score = 0.5
    return clamp01(0.45 * age_score + 0.35 * support_score + 0.20 * trend_score)


def candidate_datetime(candidate: Any) -> Optional[datetime]:
    return parse_datetime(get_candidate_time(candidate))


def candidate_pair_distance_km(a: Any, b: Any) -> Optional[float]:
    ac = candidate_centroid(a)
    bc = candidate_centroid(b)
    if ac is None or bc is None:
        return None
    return haversine_km(ac[0], ac[1], bc[0], bc[1])


def candidate_pair_time_delta_hours(a: Any, b: Any) -> Optional[float]:
    at = candidate_datetime(a)
    bt = candidate_datetime(b)
    if at is None or bt is None:
        return None
    return abs((at.astimezone(timezone.utc) - bt.astimezone(timezone.utc)).total_seconds()) / 3600.0


def normalized_candidate_distance(
    a: Any,
    b: Any,
    *,
    spatial_scale_km: float = 5.0,
    temporal_scale_hours: float = 3.0,
) -> float:
    d_km = candidate_pair_distance_km(a, b)
    d_h = candidate_pair_time_delta_hours(a, b)
    spatial = 1.0 if d_km is None else min(3.0, d_km / max(0.1, spatial_scale_km))
    temporal = 1.0 if d_h is None else min(3.0, d_h / max(0.1, temporal_scale_hours))
    type_penalty = 0.65 if get_candidate_type(a) != get_candidate_type(b) else 0.0
    return math.sqrt(spatial * spatial + temporal * temporal) + type_penalty


def same_type_neighbor_stats(
    candidate: Any,
    candidates: Sequence[Any],
    *,
    spatial_window_km: float = 8.0,
    temporal_window_hours: float = 6.0,
) -> Dict[str, Any]:
    distances: List[float] = []
    time_deltas: List[float] = []
    local_count = 0
    local_mass = 0.0
    local_reports = 0
    ctype = get_candidate_type(candidate)
    for other in candidates:
        if get_candidate_id(other) == get_candidate_id(candidate):
            continue
        if get_candidate_type(other) != ctype:
            continue
        d_km = candidate_pair_distance_km(candidate, other)
        d_h = candidate_pair_time_delta_hours(candidate, other)
        if d_km is not None:
            distances.append(d_km)
        if d_h is not None:
            time_deltas.append(d_h)
        if (d_km is None or d_km <= spatial_window_km) and (d_h is None or d_h <= temporal_window_hours):
            local_count += 1
            local_mass += max(0.0, get_candidate_mass(other))
            local_reports += num_supporting_reports(other)
    return {
        "same_type_neighbor_count": len(distances),
        "nearest_same_type_distance_km": round(min(distances), 3) if distances else None,
        "mean_same_type_distance_km": round(sum(distances) / len(distances), 3) if distances else None,
        "nearest_same_type_time_delta_hours": round(min(time_deltas), 3) if time_deltas else None,
        "local_same_type_count": local_count,
        "local_same_type_mass": round(local_mass, 6),
        "local_same_type_reports": local_reports,
    }


def symbolic_plausibility_score(candidate: Any, candidates: Sequence[Any]) -> float:
    """Evidence-only plausibility score used before any LLM call.

    This deliberately avoids absolute coordinates, dates, place names, URLs, and
    report/sensor identifiers. It rewards direct support, multimodal evidence,
    candidate stability, mass, and local same-type corroboration.
    """
    mass_score = clamp01(get_candidate_mass(candidate) * 5.0)
    report_score = clamp01(num_supporting_reports(candidate) / 4.0)
    modality_score = clamp01(max(num_sensor_types(candidate), num_sensor_ids(candidate)) / 3.0)
    effect_score = clamp01(num_effects(candidate) / 3.0)
    stability_score = stability_signal(candidate)
    neigh = same_type_neighbor_stats(candidate, candidates)
    neighborhood_score = clamp01(
        0.45 * safe_float(neigh.get("local_same_type_count"), 0.0) / 3.0
        + 0.35 * safe_float(neigh.get("local_same_type_reports"), 0.0) / 8.0
        + 0.20 * safe_float(neigh.get("local_same_type_mass"), 0.0) * 5.0
    )
    state_bonus = {"active": 0.08, "hypothesized": 0.0, "decaying": -0.05, "ended": -0.25, "rejected": -0.35}.get(
        get_candidate_state(candidate),
        0.0,
    )
    return clamp01(
        0.26 * mass_score
        + 0.22 * report_score
        + 0.16 * modality_score
        + 0.08 * effect_score
        + 0.14 * stability_score
        + 0.14 * neighborhood_score
        + state_bonus
    )


def symbolic_diverse_top_k_candidates(
    candidates: Sequence[Any],
    *,
    k: int = 10,
    spatial_diversity_km: float = 5.0,
    temporal_diversity_hours: float = 3.0,
    diversity_weight: float = 0.35,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Select a small evidence-rich but non-redundant candidate set.

    The first selected candidate is the highest symbolic-plausibility candidate.
    Subsequent candidates are selected by a max-marginal-relevance style score:
    high evidence plausibility plus distance/time uniqueness from already selected
    candidates. This prevents ten nearly identical cells/start times from filling
    the LLM context while still keeping strong hypotheses.
    """
    pool = [c for c in candidates if get_candidate_state(c) != "rejected"]
    if k <= 0 or not pool:
        return [], {"mode": "symbolic_diverse_top_k", "k": k, "selected_candidate_ids": [], "candidate_scores": []}

    scored = [(c, symbolic_plausibility_score(c, pool)) for c in pool]
    scored.sort(key=lambda item: item[1], reverse=True)
    if len(scored) <= k:
        selected = [c for c, _ in scored]
    else:
        selected = []
        remaining = list(scored)
        while remaining and len(selected) < k:
            if not selected:
                chosen = remaining.pop(0)
                selected.append(chosen[0])
                continue
            best_idx = 0
            best_value = -1.0
            for idx, (candidate, plausibility) in enumerate(remaining):
                min_dist = min(
                    normalized_candidate_distance(
                        candidate,
                        chosen,
                        spatial_scale_km=spatial_diversity_km,
                        temporal_scale_hours=temporal_diversity_hours,
                    )
                    for chosen in selected
                )
                diversity_score = clamp01(min_dist)
                mmr_score = (1.0 - diversity_weight) * plausibility + diversity_weight * diversity_score
                if mmr_score > best_value:
                    best_idx = idx
                    best_value = mmr_score
            selected.append(remaining.pop(best_idx)[0])

    selected_ids = {get_candidate_id(c) for c in selected}
    score_by_id = {get_candidate_id(c): score for c, score in scored}
    return selected, {
        "mode": "symbolic_diverse_top_k",
        "k": int(k),
        "input_count": len(candidates),
        "eligible_count": len(pool),
        "selected_count": len(selected),
        "selected_candidate_ids": [get_candidate_id(c) for c in selected],
        "dropped_candidate_ids": [get_candidate_id(c) for c, _ in scored if get_candidate_id(c) not in selected_ids],
        "candidate_scores": [
            {
                "candidate_id": get_candidate_id(c),
                "symbolic_plausibility": round(score, 6),
                "selected_for_llm_pruning": get_candidate_id(c) in selected_ids,
            }
            for c, score in scored
        ],
        "spatial_diversity_km": float(spatial_diversity_km),
        "temporal_diversity_hours": float(temporal_diversity_hours),
        "diversity_weight": float(diversity_weight),
        "score_by_candidate_id": score_by_id,
    }


def _weighted_origin(candidates: Sequence[Any]) -> Optional[Tuple[float, float]]:
    locs: List[Tuple[float, float]] = []
    weights: List[float] = []
    for candidate in candidates:
        loc = candidate_centroid(candidate)
        if loc is None:
            continue
        locs.append(loc)
        weights.append(max(0.001, get_candidate_mass(candidate)))
    if not locs:
        return None
    total = sum(weights) or len(weights)
    return sum(lat * w for (lat, _), w in zip(locs, weights)) / total, sum(lon * w for (_, lon), w in zip(locs, weights)) / total


def _time_origin(candidates: Sequence[Any]) -> Optional[datetime]:
    dts = [candidate_datetime(c) for c in candidates]
    dts = [dt for dt in dts if dt is not None]
    return min(dts) if dts else None


def _local_xy_km(lat: float, lon: float, origin: Tuple[float, float]) -> Tuple[float, float]:
    lat0, lon0 = origin
    x = haversine_km(lat0, lon0, lat0, lon)
    if lon < lon0:
        x = -x
    y = haversine_km(lat0, lon0, lat, lon0)
    if lat < lat0:
        y = -y
    return x, y


def _candidate_relative_start_hours(candidate: Any, t0: Optional[datetime]) -> Optional[float]:
    dt = candidate_datetime(candidate)
    if dt is None or t0 is None:
        return None
    return round((dt.astimezone(timezone.utc) - t0.astimezone(timezone.utc)).total_seconds() / 3600.0, 3)


def anonymized_candidate_summary(
    candidate: Any,
    candidates: Sequence[Any],
    *,
    origin: Optional[Tuple[float, float]],
    t0: Optional[datetime],
    symbolic_score: Optional[float] = None,
    max_cells: int = 12,
) -> Dict[str, Any]:
    support = get_candidate_support(candidate)
    loc = candidate_centroid(candidate)
    if loc is not None and origin is not None:
        source_xy = tuple(round(v, 3) for v in _local_xy_km(loc[0], loc[1], origin))
    else:
        source_xy = None

    anon_cells: List[Dict[str, Any]] = []
    for idx, cell in enumerate(get_candidate_affectedness(candidate)[:max_cells]):
        lat = cell.get("latitude", cell.get("lat"))
        lon = cell.get("longitude", cell.get("lon"))
        xy = None
        try:
            if lat is not None and lon is not None and origin is not None:
                xy = tuple(round(v, 3) for v in _local_xy_km(float(lat), float(lon), origin))
        except (TypeError, ValueError):
            xy = None
        anon_cells.append(
            {
                "anon_cell_id": f"cell_{idx}",
                "xy_km": xy,
                "coverage_normalized": round(clamp01(safe_float(cell.get("coverage_normalized", cell.get("coverage")), 0.0)), 3),
            }
        )

    neigh = same_type_neighbor_stats(candidate, candidates)
    return {
        "candidate_id": get_candidate_id(candidate),
        "incident_type": get_candidate_type(candidate),
        "state": get_candidate_state(candidate),
        "cluster_mass": round(get_candidate_mass(candidate), 6),
        "symbolic_plausibility": round(symbolic_score if symbolic_score is not None else symbolic_plausibility_score(candidate, candidates), 6),
        "relative_start_hours": _candidate_relative_start_hours(candidate, t0),
        "source_xy_km": source_xy,
        "affectedness_cells_sample": anon_cells,
        "evidence_counts": {
            "num_reports": num_supporting_reports(candidate),
            "num_sensor_types": num_sensor_types(candidate),
            "num_sensors": num_sensor_ids(candidate),
            "num_effect_types": num_effects(candidate),
        },
        "evidence_kinds": {
            "sensor_types": sorted(str(x) for x in _as_list(support.get("sensor_types")) if x is not None),
            "effects": sorted(str(x) for x in _as_list(support.get("effects")) if x is not None),
        },
        "stability_features": {
            "stability_signal": round(stability_signal(candidate), 3),
            "age_updates": get_candidate_stability(candidate).get("age_updates"),
            "recent_support_count": get_candidate_stability(candidate).get("recent_support_count"),
            "state_reason": get_candidate_stability(candidate).get("state_reason"),
        },
        "same_type_context": neigh,
    }


def anonymized_memory_summary(
    memory: Sequence[IncidentPrediction],
    *,
    origin: Optional[Tuple[float, float]],
    t0: Optional[datetime],
    max_recent: int = 8,
) -> List[Dict[str, Any]]:
    recent: List[Dict[str, Any]] = []
    for p in list(memory)[:max_recent]:
        lat = p.source_region.get("latitude") if isinstance(p.source_region, dict) else None
        lon = p.source_region.get("longitude") if isinstance(p.source_region, dict) else None
        xy = None
        try:
            if lat is not None and lon is not None and origin is not None:
                xy = tuple(round(v, 3) for v in _local_xy_km(float(lat), float(lon), origin))
        except (TypeError, ValueError):
            xy = None
        start_dt = parse_datetime((p.active_interval or {}).get("start"))
        if start_dt is not None and t0 is not None:
            relative_start = round((start_dt - t0).total_seconds() / 3600.0, 3)
        else:
            relative_start = None
        recent.append(
            {
                "prediction_id": p.prediction_id,
                "incident_type": p.incident_type,
                "state": p.state,
                "confidence": round(p.confidence, 3),
                "source_xy_km": xy,
                "relative_start_hours": relative_start,
                "level": p.level,
            }
        )
    return recent


# ---------------------------------------------------------------------------
# Pruned cluster construction and second-stage incident decision
# ---------------------------------------------------------------------------


def normalize_allowed_incident_types(values: Optional[Sequence[str]]) -> List[str]:
    """Normalize the allowed incident vocabulary used by the prediction LLM."""
    seen: set[str] = set()
    result: List[str] = []
    for value in values or []:
        text = str(value or "").strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _incident_type_key(value: Any) -> str:
    """Normalize incident labels for robust matching against the allowed vocabulary."""
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _incident_type_similarity(a: Any, b: Any) -> float:
    """Small dependency-free similarity score for invalid/free-form LLM labels."""
    import difflib

    ka = _incident_type_key(a)
    kb = _incident_type_key(b)
    if not ka or not kb:
        return 0.0
    if ka == kb:
        return 1.0
    if ka in kb or kb in ka:
        # Prefer meaningful containment matches such as "fire" -> "urban fire"
        # without letting very short generic strings dominate everything.
        return 0.72 if min(len(ka), len(kb)) >= 4 else 0.45
    ta = set(ka.split())
    tb = set(kb.split())
    token_overlap = len(ta & tb) / max(1, len(ta | tb))
    seq_score = difflib.SequenceMatcher(None, ka, kb).ratio()
    return max(token_overlap, seq_score)


def validate_incident_type(value: Any, allowed_incident_types: Sequence[str], *, default: str = "incident") -> str:
    """Return exactly one label from the required allowed incident vocabulary.

    Incident prediction is intentionally closed-vocabulary: the LLM may explain
    its reasoning, but the emitted incident_type must be one of the labels loaded
    by full_pipeline.py from the configured line-separated type-list file.
    """
    allowed = normalize_allowed_incident_types(allowed_incident_types)
    if not allowed:
        raise ValueError(
            "Incident prediction requires a non-empty allowed_incident_types list. "
            "Set INCIDENT_TYPE_LIST_PATH / INCIDENT_PREDICTION_TYPES_PATH in full_pipeline.py "
            "to a line-separated incident-type file."
        )

    requested_key = _incident_type_key(value)
    default_key = _incident_type_key(default)

    for item in allowed:
        if _incident_type_key(item) == requested_key:
            return item

    for item in allowed:
        if _incident_type_key(item) == default_key:
            return item

    # Prefer token-level containment matches, e.g. "fire" -> "urban fire"
    # instead of substring-only matches such as "wildfire".
    requested_tokens = set(requested_key.split())
    token_containment_matches = [
        item for item in allowed
        if requested_tokens and requested_tokens <= set(_incident_type_key(item).split())
    ]
    if token_containment_matches:
        return sorted(token_containment_matches, key=lambda item: (len(_incident_type_key(item)), _incident_type_key(item)))[0]

    containment_matches = [
        item for item in allowed
        if requested_key and (requested_key in _incident_type_key(item) or _incident_type_key(item) in requested_key)
    ]
    if containment_matches:
        return sorted(containment_matches, key=lambda item: (len(_incident_type_key(item)), _incident_type_key(item)))[0]

    # If the LLM emits a near miss such as "terrorist incident" while the
    # allowed list says "terrorist attack", coerce to the closest allowed
    # label rather than leaking a free-form type into downstream records.
    scored = sorted(
        ((item, max(_incident_type_similarity(value, item), _incident_type_similarity(default, item))) for item in allowed),
        key=lambda pair: pair[1],
        reverse=True,
    )
    if scored and scored[0][1] >= 0.55:
        return scored[0][0]

    # Final deterministic fallback is still closed-vocabulary.  The original
    # invalid value remains available in llm_assessment/rationale for debugging.
    return allowed[0]


def source_cells_for_candidate(candidate: Any, *, max_cells: int = 80) -> List[Dict[str, Any]]:
    """Return candidate source cells with stable cell ids, masses, and coordinates.

    CandidateIncident.source_region_summary already contains a compact source-cell
    distribution from clustering. When missing, fall back to affectedness cells.
    """
    src = get_candidate_source_region(candidate)
    raw = src.get("cells") if isinstance(src, dict) else None
    if not isinstance(raw, list) or not raw:
        raw = get_candidate_affectedness(candidate)
    cells: List[Dict[str, Any]] = []
    for idx, cell in enumerate(raw or []):
        if not isinstance(cell, dict):
            continue
        try:
            i = int(cell.get("i"))
            j = int(cell.get("j"))
        except (TypeError, ValueError):
            continue
        cell_id = str(cell.get("cell_id") or f"{i}_{j}")
        cells.append(
            {
                "cell_id": cell_id,
                "i": i,
                "j": j,
                "latitude": cell.get("latitude", cell.get("lat")),
                "longitude": cell.get("longitude", cell.get("lon")),
                "mass": safe_float(cell.get("mass", cell.get("coverage", cell.get("coverage_normalized"))), 0.0),
                "coverage": safe_float(cell.get("coverage", cell.get("mass", cell.get("coverage_normalized"))), 0.0),
                "coverage_normalized": clamp01(safe_float(cell.get("coverage_normalized", cell.get("coverage", cell.get("mass"))), 0.0)),
                "num_particles": int(max(0, safe_float(cell.get("num_particles", cell.get("num_candidate_cells")), 0.0))),
            }
        )
    cells.sort(key=lambda c: (safe_float(c.get("mass")), safe_float(c.get("coverage")), safe_float(c.get("coverage_normalized"))), reverse=True)
    return cells[:max_cells]


def symbolic_pruned_source_cells(candidate: Any, *, max_cells: int = 60, min_relative_mass: float = 0.15) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Symbolically prune weak source cells before the LLM sees the cluster.

    This keeps cells that carry non-trivial mass/coverage relative to the strongest
    source cell. If that would remove everything, the strongest source cell is kept.
    """
    cells = source_cells_for_candidate(candidate, max_cells=max_cells)
    if not cells:
        return [], {"mode": "symbolic_source_cell_pruning", "kept_cell_ids": [], "dropped_cell_ids": []}
    max_mass = max(max(safe_float(c.get("mass")), safe_float(c.get("coverage")), safe_float(c.get("coverage_normalized"))) for c in cells) or 1.0
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for cell in cells:
        strength = max(safe_float(cell.get("mass")), safe_float(cell.get("coverage")), safe_float(cell.get("coverage_normalized")))
        if strength / max_mass >= min_relative_mass or len(kept) < 1:
            kept.append(cell)
        else:
            dropped.append(cell)
    return kept, {
        "mode": "symbolic_source_cell_pruning",
        "min_relative_mass": float(min_relative_mass),
        "input_cell_count": len(cells),
        "kept_cell_ids": [str(c.get("cell_id")) for c in kept],
        "dropped_cell_ids": [str(c.get("cell_id")) for c in dropped],
    }


def apply_llm_source_cell_pruning(
    candidate: Any,
    pruning_assessment: Dict[str, Any],
    *,
    max_cells: int = 60,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Combine symbolic source-cell pruning with optional LLM cell decisions."""
    symbolic_cells, metadata = symbolic_pruned_source_cells(candidate, max_cells=max_cells)
    if not symbolic_cells:
        return [], metadata
    by_anon = {f"source_cell_{idx}": cell for idx, cell in enumerate(symbolic_cells)}
    by_cell_id = {str(cell.get("cell_id")): cell for cell in symbolic_cells}
    requested = pruning_assessment.get("kept_source_cell_ids") or pruning_assessment.get("keep_source_cell_ids")
    requested_ids = [str(x) for x in _as_list(requested) if x is not None]
    kept: List[Dict[str, Any]] = []
    if requested_ids:
        for key in requested_ids:
            cell = by_anon.get(key) or by_cell_id.get(key)
            if cell is not None and str(cell.get("cell_id")) not in {str(c.get("cell_id")) for c in kept}:
                kept.append(cell)
    if not kept:
        kept = symbolic_cells
    kept_ids = {str(c.get("cell_id")) for c in kept}
    metadata = {
        **metadata,
        "llm_kept_source_cell_ids": requested_ids,
        "final_kept_cell_ids": [str(c.get("cell_id")) for c in kept],
        "final_dropped_cell_ids": [str(c.get("cell_id")) for c in symbolic_cells if str(c.get("cell_id")) not in kept_ids],
    }
    return kept, metadata


def affected_cells_for_pruned_cluster(candidate: Any, kept_source_cells: Sequence[Dict[str, Any]], *, max_cells: int = 160) -> List[Dict[str, Any]]:
    """Return full coverage cells for visualization/output after source-cell pruning.

    The current clustering module summarizes coverage/source cells, so this keeps
    affectedness cells that overlap the retained source cells where possible. If
    there is no overlap metadata, the full affectedness map remains available.
    """
    kept_ids = {str(c.get("cell_id")) for c in kept_source_cells}
    kept_indices = {(safe_float(c.get("i"), -999999), safe_float(c.get("j"), -999999)) for c in kept_source_cells}
    raw = [c for c in get_candidate_affectedness(candidate) if isinstance(c, dict)]
    if not raw:
        raw = list(kept_source_cells)
    filtered: List[Dict[str, Any]] = []
    saw_explicit_source_mapping = False
    for cell in raw:
        source_key = cell.get("source_cell_id") or cell.get("source_cell") or cell.get("source_id")
        if source_key is not None:
            saw_explicit_source_mapping = True
            if str(source_key) in kept_ids:
                filtered.append(dict(cell))
    # Older CandidateIncident summaries do not preserve per-source-cell coverage
    # provenance. In that case, keep the whole affectedness map so the coverage
    # overlay remains a full coverage view rather than collapsing to source cells.
    cells = filtered if saw_explicit_source_mapping else [dict(c) for c in raw]
    cells.sort(key=lambda c: safe_float(c.get("coverage_normalized", c.get("coverage", c.get("mass"))), 0.0), reverse=True)
    return cells[:max_cells]


def grid_cell_area_km2(grid_config: Optional[Any], *, default_cell_km: float = 0.25) -> float:
    cell_km = default_cell_km
    try:
        if grid_config is not None and getattr(grid_config, "cell_km", None) is not None:
            cell_km = float(getattr(grid_config, "cell_km"))
    except Exception:
        cell_km = default_cell_km
    return max(0.0, cell_km * cell_km)


def summarize_area_coverage(cells: Sequence[Dict[str, Any]], *, grid_config: Optional[Any]) -> Dict[str, Any]:
    unique: Dict[str, Dict[str, Any]] = {}
    for cell in cells:
        try:
            i = int(cell.get("i"))
            j = int(cell.get("j"))
        except (TypeError, ValueError):
            continue
        unique[f"{i}_{j}"] = cell
    area = grid_cell_area_km2(grid_config)
    weighted = 0.0
    for cell in unique.values():
        weighted += clamp01(safe_float(cell.get("coverage_normalized", cell.get("coverage", 1.0)), 1.0)) * area
    return {
        "num_cells": len(unique),
        "cell_area_km2": round(area, 6),
        "total_area_km2": round(len(unique) * area, 6),
        "coverage_weighted_area_km2": round(weighted, 6),
    }


def earliest_observation_time_for_candidate(candidate: Any) -> Optional[str]:
    support = get_candidate_support(candidate)
    candidates: List[datetime] = []
    for key in ("earliest_observation_time", "observation_times", "report_times", "report_dates"):
        for value in _as_list(support.get(key)):
            dt = parse_datetime(value)
            if dt is not None:
                candidates.append(dt)
    # Backward-compatible fallback: older clustering summaries do not carry
    # observation timestamps, so use estimated_start_time rather than inventing one.
    if not candidates:
        dt = candidate_datetime(candidate)
        if dt is not None:
            candidates.append(dt)
    return iso_z(min(candidates)) if candidates else None


def inactive_time_for_candidate(candidate: Any, prediction_state: str, observation_output: Optional[Dict[str, Any]]) -> Optional[str]:
    state = str(prediction_state or get_candidate_state(candidate)).strip().lower()
    if state not in {"decaying", "ended", "inactive", "rejected"}:
        return None
    for value in [
        (observation_output or {}).get("report_date") if isinstance(observation_output, dict) else None,
        candidate_to_dict(candidate).get("updated_at"),
    ]:
        dt = parse_datetime(value)
        if dt is not None:
            return iso_z(dt)
    return iso_z(now_utc())


def build_pruned_cluster_record(
    candidate: Any,
    *,
    pruning_assessment: Optional[Dict[str, Any]],
    prediction_assessment: Optional[Dict[str, Any]],
    allowed_incident_types: Sequence[str],
    grid_config: Optional[Any],
    observation_output: Optional[Dict[str, Any]],
    max_cells: int,
) -> Optional[IncidentPrediction]:
    """Create a final incident prediction from one pruned candidate cluster."""
    pruning_assessment = pruning_assessment or {}
    prediction_assessment = prediction_assessment or {}
    is_incident = prediction_assessment.get("is_incident", prediction_assessment.get("incident", True))
    if is_incident is False or str(is_incident).strip().lower() in {"false", "no", "0", "reject", "not_incident"}:
        return None

    candidate_id = get_candidate_id(candidate)
    kept_source_cells, pruning_metadata = apply_llm_source_cell_pruning(candidate, pruning_assessment, max_cells=max_cells)
    coverage_cells = affected_cells_for_pruned_cluster(candidate, kept_source_cells, max_cells=max_cells)
    incident_type = validate_incident_type(
        prediction_assessment.get("incident_type") or get_candidate_type(candidate),
        allowed_incident_types,
        default=get_candidate_type(candidate),
    )
    confidence = clamp01(safe_float(prediction_assessment.get("confidence"), max(heuristic_confidence(candidate), symbolic_plausibility_score(candidate, [candidate]))))
    state = str(prediction_assessment.get("state") or heuristic_state(candidate, confidence)).strip().lower()
    if state == "inactive":
        state = "ended"
    if state not in LOW_LEVEL_STATES:
        state = heuristic_state(candidate, confidence)
    if state == "hypothesized" and confidence >= 0.62:
        state = "active"

    earliest_obs = earliest_observation_time_for_candidate(candidate)
    inactive_at = inactive_time_for_candidate(candidate, state, observation_output)
    interval = {"start": earliest_obs or estimate_active_interval([candidate]).get("start"), "end": inactive_at}

    # Use pruned source cells for source display and pruned coverage cells for full-coverage display.
    src_summary = get_candidate_source_region(candidate)
    source_region = {
        "latitude": src_summary.get("latitude") if isinstance(src_summary, dict) else None,
        "longitude": src_summary.get("longitude") if isinstance(src_summary, dict) else None,
        "centroid_cell": src_summary.get("centroid_cell") if isinstance(src_summary, dict) else None,
        "source_cells": kept_source_cells,
        "num_source_cells": len(kept_source_cells),
        "source_area_coverage": summarize_area_coverage(kept_source_cells, grid_config=grid_config),
        "num_candidate_incidents": 1,
    }
    affected_region = {
        "representation": "pruned_cluster_coverage_cells",
        "cells": coverage_cells,
        "num_cells": len(coverage_cells),
        "area_coverage": summarize_area_coverage(coverage_cells, grid_config=grid_config),
        "description": "Full coverage cells associated with the pruned source-cell cluster.",
    }
    prediction_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"pred|{candidate_id}|{incident_type}"))
    support = get_candidate_support(candidate)
    return IncidentPrediction(
        prediction_id=prediction_id,
        incident_type=incident_type,
        source_region=source_region,
        affected_region=affected_region,
        active_interval=interval,
        state=state,
        confidence=confidence,
        supporting_evidence={
            "candidate_id": candidate_id,
            "cluster_mass": get_candidate_mass(candidate),
            "candidate_state": get_candidate_state(candidate),
            "member_particle_ids": candidate_to_dict(candidate).get("member_particle_ids", []),
            "hypothesis_info": {
                "num_member_particles": len(_as_list(candidate_to_dict(candidate).get("member_particle_ids"))),
                "member_particle_ids": candidate_to_dict(candidate).get("member_particle_ids", []),
                "symbolic_plausibility": round(symbolic_plausibility_score(candidate, [candidate]), 6),
                "num_supporting_reports": num_supporting_reports(candidate),
                "num_sensor_types": num_sensor_types(candidate),
                "num_sensors": num_sensor_ids(candidate),
                "effects": sorted(str(x) for x in _as_list(support.get("effects")) if x is not None),
                "sensor_types": sorted(str(x) for x in _as_list(support.get("sensor_types")) if x is not None),
            },
            "source_cells": kept_source_cells,
            "area_coverage": affected_region["area_coverage"],
            "temporal_summary": {
                "earliest_observation_time": earliest_obs,
                "inactive_time": inactive_at,
                "estimated_cluster_start_time": get_candidate_time(candidate),
            },
            "pruning": pruning_metadata,
        },
        candidate_ids=[candidate_id],
        level="low_level",
        rationale=str(prediction_assessment.get("rationale") or "Prediction LLM accepted the pruned anonymized cluster as an incident."),
        llm_assessment={"pruning": pruning_assessment, "prediction": prediction_assessment},
        updated_at=iso_z(now_utc()),
    )



# ---------------------------------------------------------------------------
# Overlapping-cluster coalescing
# ---------------------------------------------------------------------------


def _prediction_region_cells(prediction: IncidentPrediction, *, prefer_source: bool = False) -> List[Dict[str, Any]]:
    """Return cell dictionaries from a prediction's source/affected region."""
    regions: List[Dict[str, Any]] = []
    if prefer_source:
        if isinstance(prediction.source_region, dict):
            regions.append(prediction.source_region)
        if isinstance(prediction.affected_region, dict):
            regions.append(prediction.affected_region)
    else:
        if isinstance(prediction.affected_region, dict):
            regions.append(prediction.affected_region)
        if isinstance(prediction.source_region, dict):
            regions.append(prediction.source_region)

    cells: List[Dict[str, Any]] = []
    for region in regions:
        for key in ("source_cells", "cells"):
            raw = region.get(key)
            if isinstance(raw, list):
                cells.extend([dict(c) for c in raw if isinstance(c, dict)])
        centroid = region.get("centroid_cell")
        if isinstance(centroid, dict):
            cells.append(dict(centroid))
    return cells


def _cell_key(cell: Dict[str, Any]) -> Optional[str]:
    cell_id = cell.get("cell_id")
    if cell_id is not None and str(cell_id):
        return str(cell_id)
    try:
        return f"{int(cell.get('i'))}_{int(cell.get('j'))}"
    except (TypeError, ValueError):
        return None


def _cell_id_set(cells: Sequence[Dict[str, Any]]) -> set[str]:
    return {key for key in (_cell_key(cell) for cell in cells) if key}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def _prediction_start_dt(prediction: IncidentPrediction) -> Optional[datetime]:
    interval = prediction.active_interval if isinstance(prediction.active_interval, dict) else {}
    return parse_datetime(interval.get("start") or prediction.updated_at)


def _prediction_centroid(prediction: IncidentPrediction) -> Optional[Tuple[float, float]]:
    for region in [prediction.source_region, prediction.affected_region]:
        if not isinstance(region, dict):
            continue
        lat = region.get("latitude", region.get("lat"))
        lon = region.get("longitude", region.get("lon"))
        try:
            if lat is not None and lon is not None:
                return float(lat), float(lon)
        except (TypeError, ValueError):
            pass
        cells = region.get("source_cells") or region.get("cells") or []
        if isinstance(cells, list) and cells:
            weights: List[float] = []
            lats: List[float] = []
            lons: List[float] = []
            for cell in cells:
                if not isinstance(cell, dict):
                    continue
                try:
                    clat = cell.get("latitude", cell.get("lat"))
                    clon = cell.get("longitude", cell.get("lon"))
                    if clat is None or clon is None:
                        continue
                    lats.append(float(clat))
                    lons.append(float(clon))
                    weights.append(max(0.001, safe_float(cell.get("mass", cell.get("coverage", cell.get("coverage_normalized"))), 1.0)))
                except (TypeError, ValueError):
                    continue
            if lats:
                total = sum(weights) or len(weights)
                return sum(lat * w for lat, w in zip(lats, weights)) / total, sum(lon * w for lon, w in zip(lons, weights)) / total
    return None


def _prediction_type_family(value: Any) -> str:
    key = _incident_type_key(value)
    fire_like = {"wildfire", "fire", "urban fire"}
    road_like = {"road closure", "road vehicle accident"}
    protest_like = {"civil protest", "demonstration"}
    public_safety_like = {"active shooter situation", "dangerous person threat", "terrorist attack", "terrorist incident", "bomb threat"}
    if key in fire_like:
        return "fire_like"
    if key in road_like:
        return "road_like"
    if key in protest_like:
        return "protest_like"
    if key in public_safety_like:
        return "public_safety_like"
    return key


def prediction_overlap_features(a: IncidentPrediction, b: IncidentPrediction) -> Dict[str, Any]:
    a_source = _cell_id_set(_prediction_region_cells(a, prefer_source=True))
    b_source = _cell_id_set(_prediction_region_cells(b, prefer_source=True))
    a_aff = _cell_id_set(_prediction_region_cells(a, prefer_source=False))
    b_aff = _cell_id_set(_prediction_region_cells(b, prefer_source=False))
    source_overlap = _jaccard(a_source, b_source)
    affected_overlap = _jaccard(a_aff, b_aff)

    ac = _prediction_centroid(a)
    bc = _prediction_centroid(b)
    distance_km: Optional[float] = None
    if ac is not None and bc is not None:
        distance_km = haversine_km(ac[0], ac[1], bc[0], bc[1])

    at = _prediction_start_dt(a)
    bt = _prediction_start_dt(b)
    time_delta_hours: Optional[float] = None
    if at is not None and bt is not None:
        time_delta_hours = abs((at.astimezone(timezone.utc) - bt.astimezone(timezone.utc)).total_seconds()) / 3600.0

    candidate_overlap = bool(set(a.candidate_ids or []) & set(b.candidate_ids or []))
    return {
        "source_cell_jaccard": round(source_overlap, 6),
        "affected_cell_jaccard": round(affected_overlap, 6),
        "centroid_distance_km": round(distance_km, 6) if distance_km is not None else None,
        "start_time_delta_hours": round(time_delta_hours, 6) if time_delta_hours is not None else None,
        "candidate_id_overlap": candidate_overlap,
        "same_incident_type": _incident_type_key(a.incident_type) == _incident_type_key(b.incident_type),
        "same_type_family": _prediction_type_family(a.incident_type) == _prediction_type_family(b.incident_type),
    }


def predictions_should_merge(
    a: IncidentPrediction,
    b: IncidentPrediction,
    *,
    source_overlap_threshold: float = 0.10,
    affected_overlap_threshold: float = 0.18,
    distance_km_threshold: float = 3.0,
    time_hours_threshold: float = 8.0,
) -> Tuple[bool, Dict[str, Any]]:
    """Return whether two prediction records should be treated as one incident.

    The merge is conservative for different incident labels: same-label clusters
    can merge by overlap or tight centroid/time proximity; different labels only
    merge if their spatial overlap is strong or they are extremely close in time
    and space. This prevents unrelated co-located effects from being collapsed
    too aggressively while fixing duplicate candidate clusters for one incident.
    """
    features = prediction_overlap_features(a, b)
    if features.get("candidate_id_overlap"):
        features["merge_reason"] = "shared_candidate_id"
        return True, features

    same_type = bool(features.get("same_incident_type"))
    same_family = bool(features.get("same_type_family"))
    source_overlap = safe_float(features.get("source_cell_jaccard"), 0.0)
    affected_overlap = safe_float(features.get("affected_cell_jaccard"), 0.0)
    distance = features.get("centroid_distance_km")
    time_delta = features.get("start_time_delta_hours")
    time_ok = time_delta is None or safe_float(time_delta, 0.0) <= float(time_hours_threshold)
    distance_ok = distance is not None and safe_float(distance, 999999.0) <= float(distance_km_threshold)

    if same_type and time_ok and source_overlap >= float(source_overlap_threshold):
        features["merge_reason"] = "same_type_source_cell_overlap"
        return True, features
    if same_type and time_ok and affected_overlap >= float(affected_overlap_threshold):
        features["merge_reason"] = "same_type_affected_cell_overlap"
        return True, features
    if same_type and time_ok and distance_ok:
        features["merge_reason"] = "same_type_close_centroid_and_time"
        return True, features

    strong_source_overlap = max(0.30, float(source_overlap_threshold) * 2.5)
    strong_affected_overlap = max(0.35, float(affected_overlap_threshold) * 1.75)
    very_close_distance = min(1.5, float(distance_km_threshold))
    if same_family and time_ok and source_overlap >= strong_source_overlap:
        features["merge_reason"] = "same_family_strong_source_overlap"
        return True, features
    if same_family and time_ok and affected_overlap >= strong_affected_overlap:
        features["merge_reason"] = "same_family_strong_affected_overlap"
        return True, features
    if same_family and time_ok and distance is not None and safe_float(distance, 999999.0) <= very_close_distance:
        features["merge_reason"] = "same_family_very_close_centroid_and_time"
        return True, features

    features["merge_reason"] = "not_overlapping_enough"
    return False, features


def _merge_cell_lists(cell_lists: Sequence[Sequence[Dict[str, Any]]], *, max_cells: int) -> List[Dict[str, Any]]:
    by_key: Dict[str, Dict[str, Any]] = {}
    for cells in cell_lists:
        for cell in cells:
            if not isinstance(cell, dict):
                continue
            key = _cell_key(cell)
            if not key:
                continue
            existing = by_key.get(key)
            if existing is None:
                existing = dict(cell)
                existing["cell_id"] = key
                existing["mass"] = safe_float(existing.get("mass", existing.get("coverage", existing.get("coverage_normalized"))), 0.0)
                existing["coverage"] = safe_float(existing.get("coverage", existing.get("mass", existing.get("coverage_normalized"))), 0.0)
                existing["num_particles"] = int(max(0, safe_float(existing.get("num_particles", existing.get("num_candidate_cells")), 0.0)))
                by_key[key] = existing
            else:
                existing["mass"] = safe_float(existing.get("mass"), 0.0) + safe_float(cell.get("mass", cell.get("coverage", cell.get("coverage_normalized"))), 0.0)
                existing["coverage"] = safe_float(existing.get("coverage"), 0.0) + safe_float(cell.get("coverage", cell.get("mass", cell.get("coverage_normalized"))), 0.0)
                existing["num_particles"] = int(max(0, safe_float(existing.get("num_particles"), 0.0)) + max(0, safe_float(cell.get("num_particles", cell.get("num_candidate_cells")), 0.0)))
    merged = sorted(
        by_key.values(),
        key=lambda item: max(safe_float(item.get("mass")), safe_float(item.get("coverage")), safe_float(item.get("coverage_normalized"))),
        reverse=True,
    )[:max_cells]
    max_strength = max((max(safe_float(c.get("mass")), safe_float(c.get("coverage")), safe_float(c.get("coverage_normalized"))) for c in merged), default=0.0)
    if max_strength > 0:
        for cell in merged:
            strength = max(safe_float(cell.get("mass")), safe_float(cell.get("coverage")), safe_float(cell.get("coverage_normalized")))
            cell["coverage_normalized"] = clamp01(strength / max_strength)
    return merged


def _merged_prediction_state(predictions: Sequence[IncidentPrediction]) -> str:
    states = [str(p.state or "").lower() for p in predictions]
    if "active" in states:
        return "active"
    if "hypothesized" in states:
        return "hypothesized"
    if "decaying" in states:
        return "decaying"
    if states and all(s in {"ended", "rejected"} for s in states):
        return "ended"
    return states[0] if states else "hypothesized"


def merge_incident_prediction_group(
    predictions: Sequence[IncidentPrediction],
    *,
    grid_config: Optional[Any],
    max_cells_per_prediction: int,
    merge_features: Optional[List[Dict[str, Any]]] = None,
) -> IncidentPrediction:
    """Merge overlapping low-level predictions into one final incident record."""
    group = list(predictions)
    if len(group) == 1:
        return group[0]

    def rank(pred: IncidentPrediction) -> Tuple[int, float, str]:
        state_rank = {"active": 3, "hypothesized": 2, "decaying": 1, "ended": 0, "rejected": -1}.get(str(pred.state).lower(), 0)
        return state_rank, safe_float(pred.confidence), str(pred.updated_at or "")

    primary = sorted(group, key=rank, reverse=True)[0]
    source_cells = _merge_cell_lists(
        [_prediction_region_cells(p, prefer_source=True) for p in group],
        max_cells=max_cells_per_prediction,
    )
    affected_cells = _merge_cell_lists(
        [_prediction_region_cells(p, prefer_source=False) for p in group],
        max_cells=max_cells_per_prediction,
    )

    centroids = [_prediction_centroid(p) for p in group]
    weighted: List[Tuple[Tuple[float, float], float]] = [
        (centroid, max(0.001, safe_float(p.confidence)))
        for p, centroid in zip(group, centroids)
        if centroid is not None
    ]
    if weighted:
        total = sum(w for _, w in weighted)
        lat = sum(c[0] * w for c, w in weighted) / total
        lon = sum(c[1] * w for c, w in weighted) / total
    else:
        lat = primary.source_region.get("latitude") if isinstance(primary.source_region, dict) else None
        lon = primary.source_region.get("longitude") if isinstance(primary.source_region, dict) else None

    centroid_cell = None
    if lat is not None and lon is not None and grid_config is not None:
        try:
            i, j = grid_config.latlon_to_index(float(lat), float(lon), clamp=True)
            centroid_cell = {"i": i, "j": j, "cell_id": f"{i}_{j}"}
        except Exception:
            centroid_cell = None

    starts = [_prediction_start_dt(p) for p in group]
    starts = [dt for dt in starts if dt is not None]
    ends = [parse_datetime((p.active_interval or {}).get("end")) for p in group if isinstance(p.active_interval, dict) and (p.active_interval or {}).get("end")]
    interval = {
        "start": iso_z(min(starts)) if starts else (primary.active_interval or {}).get("start"),
        "end": None if any(str(p.state).lower() in {"active", "hypothesized", "decaying"} for p in group) else (iso_z(max([dt for dt in ends if dt is not None])) if ends else None),
    }

    candidate_ids = sorted({cid for p in group for cid in (p.candidate_ids or [])})
    confidences = [safe_float(p.confidence) for p in group]
    # Keep the best confidence but add a tiny corroboration bonus for duplicate
    # overlapping clusters, capped to avoid overconfidence from split clusters.
    confidence = clamp01(max(confidences or [primary.confidence]) + 0.03 * min(3, len(group) - 1))

    source_region = {
        "latitude": lat,
        "longitude": lon,
        "centroid_cell": centroid_cell,
        "source_cells": source_cells,
        "num_source_cells": len(source_cells),
        "source_area_coverage": summarize_area_coverage(source_cells, grid_config=grid_config),
        "num_candidate_incidents": len(candidate_ids) or len(group),
    }
    affected_region = {
        "representation": "merged_overlapping_prediction_coverage_cells",
        "cells": affected_cells,
        "num_cells": len(affected_cells),
        "area_coverage": summarize_area_coverage(affected_cells, grid_config=grid_config),
        "description": "Coverage/source cells merged from overlapping candidate-cluster predictions that represent the same incident.",
    }

    support_by_prediction = {p.prediction_id: p.supporting_evidence for p in group}
    component_ids = sorted({p.prediction_id for p in group})
    supporting_evidence = dict(primary.supporting_evidence or {})
    supporting_evidence.update(
        {
            "merged_from_prediction_ids": component_ids,
            "merged_from_candidate_ids": candidate_ids,
            "num_merged_predictions": len(group),
            "overlap_merge_features": merge_features or [],
            "supporting_evidence_by_prediction": support_by_prediction,
            "source_cells": source_cells,
            "area_coverage": affected_region["area_coverage"],
        }
    )

    llm_assessment = dict(primary.llm_assessment or {})
    llm_assessment["overlap_merge"] = {
        "merged_from_prediction_ids": component_ids,
        "merge_features": merge_features or [],
        "policy": "coalesce_overlapping_low_level_predictions",
    }

    composition = dict(primary.composition or {})
    composition.update(
        {
            "mode": "merged_overlapping_candidate_clusters",
            "component_prediction_ids": component_ids,
            "component_candidate_ids": candidate_ids,
        }
    )

    return IncidentPrediction(
        prediction_id=primary.prediction_id,
        incident_type=primary.incident_type,
        source_region=source_region,
        affected_region=affected_region,
        active_interval=interval,
        state=_merged_prediction_state(group),
        confidence=confidence,
        supporting_evidence=supporting_evidence,
        candidate_ids=candidate_ids,
        level=primary.level,
        rationale=(primary.rationale or "") + f" Merged {len(group)} overlapping candidate-cluster predictions into one incident record.",
        llm_assessment=llm_assessment,
        composition=composition,
        updated_at=max((str(p.updated_at or "") for p in group), default=primary.updated_at),
    )


def merge_overlapping_incident_predictions(
    predictions: Sequence[IncidentPrediction],
    *,
    grid_config: Optional[Any],
    max_cells_per_prediction: int = 120,
    source_overlap_threshold: float = 0.10,
    affected_overlap_threshold: float = 0.18,
    distance_km_threshold: float = 3.0,
    time_hours_threshold: float = 8.0,
) -> List[IncidentPrediction]:
    """Coalesce overlapping low-level predictions so one incident is emitted once."""
    items = list(predictions)
    n = len(items)
    if n <= 1:
        return items

    parent = list(range(n))
    merge_edges: Dict[int, List[Dict[str, Any]]] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int, features: Dict[str, Any]) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            merge_edges.setdefault(ra, []).append(features)
            return
        parent[rb] = ra
        merge_edges.setdefault(ra, []).extend(merge_edges.pop(rb, []))
        merge_edges.setdefault(ra, []).append(features)

    for i in range(n):
        for j in range(i + 1, n):
            # High-level/composition records represent a different abstraction;
            # do not collapse them into low-level incident records here.
            if items[i].level != items[j].level:
                continue
            should_merge, features = predictions_should_merge(
                items[i],
                items[j],
                source_overlap_threshold=source_overlap_threshold,
                affected_overlap_threshold=affected_overlap_threshold,
                distance_km_threshold=distance_km_threshold,
                time_hours_threshold=time_hours_threshold,
            )
            features = {
                **features,
                "prediction_a": items[i].prediction_id,
                "prediction_b": items[j].prediction_id,
            }
            if should_merge:
                union(i, j, features)

    groups: Dict[int, List[IncidentPrediction]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(find(idx), []).append(item)

    merged: List[IncidentPrediction] = []
    for root, group in groups.items():
        merged.append(
            merge_incident_prediction_group(
                group,
                grid_config=grid_config,
                max_cells_per_prediction=max_cells_per_prediction,
                merge_features=merge_edges.get(root, []),
            )
        )
    return merged


# ---------------------------------------------------------------------------
# Visual/image observation context for prediction LLMs
# ---------------------------------------------------------------------------

VISUAL_SENSOR_TYPES = {
    "alertcalifornia",
    "alert_california",
    "cctv",
    "camera",
    "image",
    "traffic_camera",
    "webcam",
}


def _normalize_sensor_type_text(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _sanitize_evidence_text(value: Any, *, max_chars: int = 240) -> str:
    """Return a compact evidence snippet without paths/IDs/precise coordinates.

    The prediction LLM is allowed to see semantic visual evidence such as
    "visible smoke plume" or "heavy traffic", but it should not see image paths,
    report ids, sensor ids, or exact lat/lon-like numbers that can leak the
    synthetic or historical scenario identity.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    # Remove Unix/Windows-ish paths and URLs.
    text = re.sub(r"https?://\S+", "[url]", text)
    text = re.sub(r"(?:/[A-Za-z0-9_.-]+){2,}", "[path]", text)
    text = re.sub(r"[A-Za-z]:\\[^\s]+", "[path]", text)
    # Remove long hash/id-like tokens and very precise floating point values.
    text = re.sub(r"\b[a-f0-9]{12,}\b", "[id]", text, flags=re.IGNORECASE)
    text = re.sub(r"[-+]?\d{1,3}\.\d{4,}", "[number]", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def _label_evidence_summary(labels: Sequence[Any], *, max_items: int = 5) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for item in labels or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("effect") or item.get("incident") or item.get("incident_type") or "").strip()
        if not name:
            continue
        evidence = _sanitize_evidence_text(item.get("evidence") or item.get("rationale") or item.get("reason") or "")
        result.append(
            {
                "name": name,
                "level": item.get("level"),
                "score": round(clamp01(safe_float(item.get("score"), 0.0)), 3),
                "evidence": evidence,
            }
        )
        if len(result) >= max_items:
            break
    return result


def is_visual_observation_output(observation_output: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(observation_output, dict):
        return False
    sensor_type = _normalize_sensor_type_text(observation_output.get("sensor_type"))
    provenance = observation_output.get("provenance") if isinstance(observation_output.get("provenance"), dict) else {}
    model = observation_output.get("model") if isinstance(observation_output.get("model"), dict) else {}
    diagnostic = model.get("diagnostic") if isinstance(model.get("diagnostic"), dict) else {}
    modality = _normalize_sensor_type_text(provenance.get("modality") or diagnostic.get("modality"))
    if sensor_type in VISUAL_SENSOR_TYPES or modality in {"image", "vision"}:
        return True
    # Some cached outputs keep only a source image path in provenance/model diagnostics.
    for key in ("image_filepath", "image_path"):
        if provenance.get(key) or diagnostic.get(key):
            return True
    return False


def extract_visual_observation_record(observation_output: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Extract semantic image/camera evidence from one observation-model output."""
    if not is_visual_observation_output(observation_output):
        return None
    assert isinstance(observation_output, dict)
    effects = _label_evidence_summary(observation_output.get("observed_effects") or [])
    incidents = _label_evidence_summary(observation_output.get("possible_incidents") or [])
    if not effects and not incidents:
        return None
    loc = observation_output.get("location") if isinstance(observation_output.get("location"), dict) else {}
    lat = loc.get("latitude", loc.get("lat"))
    lon = loc.get("longitude", loc.get("lon"))
    try:
        lat_f = float(lat) if lat is not None else None
        lon_f = float(lon) if lon is not None else None
    except (TypeError, ValueError):
        lat_f = lon_f = None
    return {
        "report_date": observation_output.get("report_date"),
        "sensor_type": str(observation_output.get("sensor_type") or "image"),
        "location": {"latitude": lat_f, "longitude": lon_f} if lat_f is not None and lon_f is not None else None,
        "observed_effects": effects,
        "possible_incidents": incidents,
    }


def visual_observation_context_for_prompt(
    visual_records: Sequence[Dict[str, Any]],
    candidates: Sequence[Any],
    *,
    max_items: int = 8,
) -> List[Dict[str, Any]]:
    """Anonymize recent image/camera observations for LLM pruning/prediction."""
    if not visual_records:
        return []
    origin = _weighted_origin(candidates)
    t0 = _time_origin(candidates)
    # Prefer newer/high-information records, but keep stable order in the prompt.
    selected = list(visual_records)[-max_items:]
    result: List[Dict[str, Any]] = []
    for idx, rec in enumerate(selected):
        loc = rec.get("location") if isinstance(rec.get("location"), dict) else {}
        xy = None
        try:
            if origin is not None and loc.get("latitude") is not None and loc.get("longitude") is not None:
                xy = tuple(round(v, 3) for v in _local_xy_km(float(loc["latitude"]), float(loc["longitude"]), origin))
        except (TypeError, ValueError):
            xy = None
        dt = parse_datetime(rec.get("report_date"))
        rel_t = None
        if dt is not None and t0 is not None:
            rel_t = round((dt.astimezone(timezone.utc) - t0.astimezone(timezone.utc)).total_seconds() / 3600.0, 3)
        result.append(
            {
                "visual_observation_id": f"visual_obs_{idx}",
                "sensor_type": rec.get("sensor_type"),
                "relative_time_hours": rel_t,
                "sensor_xy_km": xy,
                "observed_effects": rec.get("observed_effects") or [],
                "possible_incidents": rec.get("possible_incidents") or [],
            }
        )
    return result



# ---------------------------------------------------------------------------
# Citizen/twitter/text observation context for prediction LLMs
# ---------------------------------------------------------------------------

TEXT_SENSOR_TYPES = {
    "citizen_data",
    "citizen",
    "twitter_data",
    "twitter",
    "social",
    "social_media",
    "text",
    "news",
}


def is_text_observation_output(observation_output: Optional[Dict[str, Any]]) -> bool:
    """Return True for citizen/twitter/text reports with semantic evidence."""
    if not isinstance(observation_output, dict):
        return False
    sensor_type = _normalize_sensor_type_text(observation_output.get("sensor_type"))
    provenance = observation_output.get("provenance") if isinstance(observation_output.get("provenance"), dict) else {}
    model = observation_output.get("model") if isinstance(observation_output.get("model"), dict) else {}
    diagnostic = model.get("diagnostic") if isinstance(model.get("diagnostic"), dict) else {}
    modality = _normalize_sensor_type_text(provenance.get("modality") or diagnostic.get("modality"))
    return sensor_type in TEXT_SENSOR_TYPES or modality in {"text", "social", "citizen", "twitter"}


def extract_text_observation_record(observation_output: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Extract semantic citizen/twitter/text evidence from one observation output.

    Only the effect/incident labels and their evidence snippets are retained.
    Report IDs, sensor IDs, file paths, and exact place/date fields are not sent
    to the LLM prompt; absolute time/location are stored only so this module can
    select nearby observations and convert them to relative coordinates/times.
    """
    if not is_text_observation_output(observation_output):
        return None
    assert isinstance(observation_output, dict)
    effects = _label_evidence_summary(observation_output.get("observed_effects") or [])
    incidents = _label_evidence_summary(observation_output.get("possible_incidents") or [])
    if not effects and not incidents:
        return None
    loc = observation_output.get("location") if isinstance(observation_output.get("location"), dict) else {}
    lat = loc.get("latitude", loc.get("lat"))
    lon = loc.get("longitude", loc.get("lon"))
    try:
        lat_f = float(lat) if lat is not None else None
        lon_f = float(lon) if lon is not None else None
    except (TypeError, ValueError):
        lat_f = lon_f = None
    return {
        "report_date": observation_output.get("report_date"),
        "sensor_type": str(observation_output.get("sensor_type") or "text"),
        "location": {"latitude": lat_f, "longitude": lon_f} if lat_f is not None and lon_f is not None else None,
        "observed_effects": effects,
        "possible_incidents": incidents,
    }


def _record_time_delta_hours(record: Dict[str, Any], candidate: Any, fallback_t0: Optional[datetime]) -> Optional[float]:
    dt = parse_datetime(record.get("report_date"))
    if dt is None:
        return None
    cdt = candidate_datetime(candidate) or fallback_t0
    if cdt is None:
        return None
    return abs((dt.astimezone(timezone.utc) - cdt.astimezone(timezone.utc)).total_seconds()) / 3600.0


def _distance_to_cells_km(lat: float, lon: float, cells: Sequence[Dict[str, Any]]) -> Optional[float]:
    distances: List[float] = []
    for cell in cells or []:
        if not isinstance(cell, dict):
            continue
        clat = cell.get("latitude", cell.get("lat"))
        clon = cell.get("longitude", cell.get("lon"))
        try:
            if clat is None or clon is None:
                continue
            distances.append(haversine_km(float(lat), float(lon), float(clat), float(clon)))
        except (TypeError, ValueError):
            continue
    return min(distances) if distances else None


def text_observation_context_for_pruned_candidates(
    text_records: Sequence[Dict[str, Any]],
    kept_for_prediction: Sequence[Tuple[Any, Dict[str, Any], Sequence[Dict[str, Any]]]],
    *,
    max_items: int = 5,
    max_distance_km: float = 1.0,
    time_window_hours: float = 6.0,
) -> List[Dict[str, Any]]:
    """Select top-K recent text/citizen/twitter records near pruned clusters.

    The spatial filter approximates "inside propagation area" by measuring the
    distance from the text observation location to the pruned cluster's coverage
    cells.  A record is eligible if it falls within ``max_distance_km`` of at
    least one propagated coverage cell.  Eligible records are ranked by joint
    space/time closeness and then anonymized for the LLM.
    """
    if not text_records or not kept_for_prediction or max_items <= 0:
        return []
    candidates = [item[0] for item in kept_for_prediction]
    origin = _weighted_origin(candidates)
    t0 = _time_origin(candidates)

    scored: List[Tuple[float, int, Dict[str, Any], Any, float, Optional[float]]] = []
    max_distance_km = max(0.001, float(max_distance_km))
    time_window_hours = max(0.001, float(time_window_hours))

    for rec_idx, rec in enumerate(text_records):
        loc = rec.get("location") if isinstance(rec.get("location"), dict) else {}
        try:
            lat = float(loc.get("latitude"))
            lon = float(loc.get("longitude"))
        except (TypeError, ValueError):
            continue
        best: Optional[Tuple[float, Any, Optional[float]]] = None
        for candidate, _pruning, kept_source_cells in kept_for_prediction:
            coverage_cells = affected_cells_for_pruned_cluster(candidate, kept_source_cells, max_cells=160)
            distance = _distance_to_cells_km(lat, lon, coverage_cells)
            if distance is None:
                centroid = candidate_centroid(candidate)
                if centroid is not None:
                    distance = haversine_km(lat, lon, centroid[0], centroid[1])
            if distance is None or distance > max_distance_km:
                continue
            time_delta = _record_time_delta_hours(rec, candidate, t0)
            # Joint space/time closeness. Missing time is allowed but penalized.
            time_term = 1.0 if time_delta is None else min(3.0, time_delta / time_window_hours)
            score = (distance / max_distance_km) + 0.75 * time_term
            if best is None or score < best[0]:
                best = (score, candidate, time_delta)
        if best is not None:
            score, candidate, time_delta = best
            # Recompute/report the selected candidate distance using its own pruned propagation cells.
            selected_distance = 0.0
            for cand2, _pruning2, kept_cells2 in kept_for_prediction:
                if get_candidate_id(cand2) != get_candidate_id(candidate):
                    continue
                coverage_cells2 = affected_cells_for_pruned_cluster(cand2, kept_cells2, max_cells=160)
                selected_distance = _distance_to_cells_km(lat, lon, coverage_cells2) or 0.0
                break
            scored.append((score, rec_idx, rec, candidate, selected_distance, time_delta))

    scored.sort(key=lambda item: (item[0], item[1]))
    selected = scored[:max_items]
    result: List[Dict[str, Any]] = []
    for idx, (_score, _rec_idx, rec, candidate, dist_km, time_delta) in enumerate(selected):
        loc = rec.get("location") if isinstance(rec.get("location"), dict) else {}
        xy = None
        try:
            if origin is not None and loc.get("latitude") is not None and loc.get("longitude") is not None:
                xy = tuple(round(v, 3) for v in _local_xy_km(float(loc["latitude"]), float(loc["longitude"]), origin))
        except (TypeError, ValueError):
            xy = None
        dt = parse_datetime(rec.get("report_date"))
        rel_t = None
        if dt is not None and t0 is not None:
            rel_t = round((dt.astimezone(timezone.utc) - t0.astimezone(timezone.utc)).total_seconds() / 3600.0, 3)
        result.append(
            {
                "text_observation_id": f"text_obs_{idx}",
                "sensor_type": rec.get("sensor_type"),
                "matched_candidate_id": get_candidate_id(candidate),
                "relative_time_hours": rel_t,
                "time_delta_to_candidate_hours": round(time_delta, 3) if time_delta is not None else None,
                "sensor_xy_km": xy,
                "distance_to_pruned_propagation_area_km": round(float(dist_km), 3),
                "observed_effects": rec.get("observed_effects") or [],
                "possible_incidents": rec.get("possible_incidents") or [],
            }
        )
    return result

def pruning_prompt(
    candidates: Sequence[Any],
    *,
    sampling_metadata: Optional[Dict[str, Any]] = None,
    max_candidates: int = 10,
    visual_observation_context: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Prompt for stage 1: prune unlikely clusters/source cells without identifiers."""
    selected = list(candidates)[:max_candidates]
    origin = _weighted_origin(selected)
    t0 = _time_origin(selected)
    score_by_id = (sampling_metadata or {}).get("score_by_candidate_id") if isinstance(sampling_metadata, dict) else {}
    if not isinstance(score_by_id, dict):
        score_by_id = {}

    structured_candidates: List[Dict[str, Any]] = []
    for candidate in selected:
        item = anonymized_candidate_summary(
            candidate,
            selected,
            origin=origin,
            t0=t0,
            symbolic_score=safe_float(score_by_id.get(get_candidate_id(candidate)), symbolic_plausibility_score(candidate, selected)),
        )
        source_cells, source_meta = symbolic_pruned_source_cells(candidate, max_cells=20)
        anon_source_cells: List[Dict[str, Any]] = []
        for idx, cell in enumerate(source_cells[:20]):
            lat = cell.get("latitude")
            lon = cell.get("longitude")
            xy = None
            try:
                if lat is not None and lon is not None and origin is not None:
                    xy = tuple(round(v, 3) for v in _local_xy_km(float(lat), float(lon), origin))
            except (TypeError, ValueError):
                xy = None
            anon_source_cells.append(
                {
                    "anon_source_cell_id": f"source_cell_{idx}",
                    "xy_km": xy,
                    "relative_mass": round(clamp01(safe_float(cell.get("mass", cell.get("coverage_normalized")), 0.0)), 3),
                    "num_particles": cell.get("num_particles"),
                }
            )
        item["symbolic_source_cell_pruning"] = {
            "input_cell_count": source_meta.get("input_cell_count"),
            "kept_count_before_llm": len(source_cells),
        }
        item["source_cells_for_optional_pruning"] = anon_source_cells
        structured_candidates.append(item)

    safe_sampling_metadata = {
        key: value
        for key, value in (sampling_metadata or {}).items()
        if key in {"mode", "k", "input_count", "eligible_count", "selected_count", "selected_candidate_ids", "spatial_diversity_km", "temporal_diversity_hours", "diversity_weight", "visual_observation_context_count", "text_observation_context_count"}
    }
    schema = {
        "cluster_pruning": [
            {
                "candidate_id": "candidate id from input",
                "keep_cluster": True,
                "kept_source_cell_ids": ["source_cell_0"],
                "confidence": 0.0,
                "prune_reason": "empty if kept; concise reason if pruned",
                "rationale": "grounded explanation using only anonymized relative evidence",
            }
        ]
    }
    visual_context = list(visual_observation_context or [])
    visual_section = ""
    if visual_context:
        visual_section = (
            "\n\nRecent anonymized image/camera observation evidence:\n"
            + json.dumps(visual_context, ensure_ascii=False, indent=2)
        )
    return (
        "You are stage 1 of an incident detection system: anonymized cluster pruning. "
        "Use only relative local coordinates, relative times, evidence counts, sensor/effect categories, neighborhood consistency, "
        "and the provided anonymized image/camera evidence. "
        "Do not infer or output real locations, dates, landmarks, agencies, incident names, report IDs, or sensor IDs. "
        "For camera/image observations, use their evidence text as semantic visual evidence, not as ground truth. "
        "For each sampled candidate cluster, decide whether the cluster should be kept for incident prediction. "
        "You may also keep only the anonymized source cells that make sense. Prune clusters that are isolated, weakly supported, "
        "temporally inconsistent, or inconsistent with their evidence/effect pattern. Return only valid JSON with this schema:\n"
        + json.dumps(schema, ensure_ascii=False, indent=2)
        + "\n\nSymbolic pre-sampling summary:\n"
        + json.dumps(safe_sampling_metadata, ensure_ascii=False, indent=2)
        + "\n\nAnonymized sampled clusters:\n"
        + json.dumps(structured_candidates, ensure_ascii=False, indent=2)
        + visual_section
    )


def incident_decision_prompt(
    pruned_clusters: Sequence[Dict[str, Any]],
    *,
    allowed_incident_types: Sequence[str],
    visual_observation_context: Optional[Sequence[Dict[str, Any]]] = None,
    text_observation_context: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Prompt for stage 2: yes/no incident prediction and allowed type selection."""
    allowed = normalize_allowed_incident_types(allowed_incident_types)
    schema = {
        "incident_predictions": [
            {
                "candidate_id": "candidate id from input",
                "is_incident": True,
                "incident_type": "one exact string from allowed_incident_types",
                "state": "hypothesized|active|decaying|ended|rejected",
                "confidence": 0.0,
                "rationale": "why the pruned cluster is or is not an incident, using only anonymized evidence",
            }
        ]
    }
    visual_context = list(visual_observation_context or [])
    visual_section = ""
    if visual_context:
        visual_section = (
            "\n\nRecent anonymized image/camera observation evidence:\n"
            + json.dumps(visual_context, ensure_ascii=False, indent=2)
        )
    text_context = list(text_observation_context or [])
    text_section = ""
    if text_context:
        text_section = (
            "\n\nRecent anonymized citizen/twitter/text evidence near pruned propagation areas:\n"
            + json.dumps(text_context, ensure_ascii=False, indent=2)
        )
    return (
        "You are stage 2 of an incident detection system: incident prediction after pruning. "
        "Each input cluster has already been pruned. Your task is only to answer whether each pruned cluster is an incident, "
        "and if yes, choose its type from the allowed vocabulary. Use the pruned cluster evidence, the provided anonymized image/camera evidence, "
        "and any citizen/twitter/text evidence selected because it is close in relative space/time to the pruned propagation area. "
        "Treat camera and text evidence as semantic observations that can help distinguish incident type, e.g. smoke, flames, debris, crowds, blasts, or traffic. "
        "Do not infer or output real locations, dates, landmarks, agencies, incident names, report IDs, or sensor IDs. "
        "The incident_type MUST be exactly one of allowed_incident_types; do not invent, paraphrase, pluralize, or rename labels. Return only valid JSON with this schema:\n"
        + json.dumps(schema, ensure_ascii=False, indent=2)
        + "\n\nallowed_incident_types:\n"
        + json.dumps(allowed, ensure_ascii=False, indent=2)
        + "\n\npruned_clusters:\n"
        + json.dumps(list(pruned_clusters), ensure_ascii=False, indent=2)
        + visual_section
        + text_section
    )


def anonymized_pruned_cluster_summary(
    candidate: Any,
    *,
    kept_source_cells: Sequence[Dict[str, Any]],
    pruning_assessment: Dict[str, Any],
    origin: Optional[Tuple[float, float]],
    t0: Optional[datetime],
    grid_config: Optional[Any],
) -> Dict[str, Any]:
    support = get_candidate_support(candidate)
    anon_cells: List[Dict[str, Any]] = []
    for idx, cell in enumerate(kept_source_cells):
        lat = cell.get("latitude")
        lon = cell.get("longitude")
        xy = None
        try:
            if lat is not None and lon is not None and origin is not None:
                xy = tuple(round(v, 3) for v in _local_xy_km(float(lat), float(lon), origin))
        except (TypeError, ValueError):
            xy = None
        anon_cells.append(
            {
                "anon_source_cell_id": f"source_cell_{idx}",
                "xy_km": xy,
                "relative_mass": round(clamp01(safe_float(cell.get("mass", cell.get("coverage_normalized")), 0.0)), 3),
                "num_particles": cell.get("num_particles"),
            }
        )
    coverage_cells = affected_cells_for_pruned_cluster(candidate, kept_source_cells, max_cells=160)
    return {
        "candidate_id": get_candidate_id(candidate),
        "current_cluster_type": get_candidate_type(candidate),
        "state": get_candidate_state(candidate),
        "relative_start_hours": _candidate_relative_start_hours(candidate, t0),
        "cluster_mass": round(get_candidate_mass(candidate), 6),
        "evidence_counts": {
            "num_reports": num_supporting_reports(candidate),
            "num_sensor_types": num_sensor_types(candidate),
            "num_sensors": num_sensor_ids(candidate),
            "num_effect_types": num_effects(candidate),
            "num_member_particles": len(_as_list(candidate_to_dict(candidate).get("member_particle_ids"))),
        },
        "evidence_kinds": {
            "sensor_types": sorted(str(x) for x in _as_list(support.get("sensor_types")) if x is not None),
            "effects": sorted(str(x) for x in _as_list(support.get("effects")) if x is not None),
        },
        "kept_source_cells": anon_cells,
        "area_coverage": summarize_area_coverage(coverage_cells, grid_config=grid_config),
        "pruning_rationale": pruning_assessment.get("rationale") or pruning_assessment.get("prune_reason"),
    }


# ---------------------------------------------------------------------------
# LLM assessment
# ---------------------------------------------------------------------------


def prediction_prompt(
    candidates: Sequence[Any],
    *,
    recent_memory: Sequence[IncidentPrediction],
    sampling_metadata: Optional[Dict[str, Any]] = None,
    max_candidates: int = 10,
    max_recent: int = 8,
) -> str:
    """Backward-compatible alias for the stage-1 pruning prompt."""
    return pruning_prompt(candidates, sampling_metadata=sampling_metadata, max_candidates=max_candidates)


def invoke_llm_json(llm: Any, prompt: str) -> Dict[str, Any]:
    try:
        from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

        response = llm.invoke([
            SystemMessage(content="Return only valid JSON."),
            HumanMessage(content=prompt),
        ])
    except Exception:
        response = llm.invoke(prompt)
    content = getattr(response, "content", response)
    if isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, dict):
                pieces.append(str(item.get("text") or item.get("content") or ""))
            else:
                pieces.append(str(item))
        content = "\n".join(pieces)
    return extract_json_object(str(content))


# ---------------------------------------------------------------------------
# Prediction tracker
# ---------------------------------------------------------------------------


class IncidentPredictionTracker:
    """Maintains final incident records after pruning and LLM incident decision.

    The tracker now runs in two stages:
      1. symbolic top-K sampling + LLM cluster/source-cell pruning;
      2. LLM yes/no incident prediction over only the pruned clusters.

    If the stage-2 LLM says a pruned cluster is not an incident, the cluster id is
    suppressed from incident/cluster display, but the underlying hypotheses are
    not removed from the hypothesis manager.
    """

    def __init__(
        self,
        *,
        grid_config: Optional[Any] = None,
        llm: Optional[Any] = None,
        model_backend: str = "heuristic",
        model_name: str = "heuristic",
        allowed_incident_types: Optional[Sequence[str]] = None,
        memory_window_hours: float = 24.0,
        max_memory_records: int = 200,
        max_predictions: int = 30,
        active_confidence_threshold: float = 0.62,
        min_display_confidence: float = 0.18,
        compose_distance_km: float = 12.0,
        max_cells_per_prediction: int = 120,
        llm_prune_top_k: int = 10,
        symbolic_sampling_spatial_km: float = 5.0,
        symbolic_sampling_temporal_hours: float = 3.0,
        symbolic_sampling_diversity_weight: float = 0.35,
        suppress_nonincident_clusters: bool = True,
        suppressed_cluster_ttl_updates: int = 3,
        merge_overlapping_predictions: bool = True,
        prediction_merge_source_overlap_threshold: float = 0.10,
        prediction_merge_affected_overlap_threshold: float = 0.18,
        prediction_merge_distance_km: float = 3.0,
        prediction_merge_time_hours: float = 8.0,
        max_visual_observation_context: int = 8,
        visual_observation_memory_hours: float = 6.0,
        max_text_observation_context: int = 5,
        text_observation_memory_hours: float = 6.0,
        text_observation_max_distance_km: float = 1.0,
        enable_sticky_predictions: bool = True,
        sticky_prediction_min_confidence: Optional[float] = None,
        sticky_prediction_max_records: Optional[int] = None,
    ) -> None:
        self.grid_config = grid_config
        self.llm = llm
        self.model_backend = model_backend
        self.model_name = model_name
        self.allowed_incident_types = normalize_allowed_incident_types(allowed_incident_types)
        if not self.allowed_incident_types:
            raise ValueError(
                "IncidentPredictionTracker requires a non-empty allowed_incident_types list. "
                "full_pipeline.py should load this from INCIDENT_TYPE_LIST_PATH / "
                "INCIDENT_PREDICTION_TYPES_PATH before enabling incident prediction."
            )
        self.memory = IncidentMemory(max_records=max_memory_records, window_hours=memory_window_hours)
        self.max_predictions = int(max_predictions)
        self.active_confidence_threshold = float(active_confidence_threshold)
        self.min_display_confidence = float(min_display_confidence)
        self.compose_distance_km = float(compose_distance_km)
        self.max_cells_per_prediction = int(max_cells_per_prediction)
        self.llm_prune_top_k = int(llm_prune_top_k)
        self.symbolic_sampling_spatial_km = float(symbolic_sampling_spatial_km)
        self.symbolic_sampling_temporal_hours = float(symbolic_sampling_temporal_hours)
        self.symbolic_sampling_diversity_weight = float(symbolic_sampling_diversity_weight)
        self.suppress_nonincident_clusters = bool(suppress_nonincident_clusters)
        self.suppressed_cluster_ttl_updates = int(max(0, suppressed_cluster_ttl_updates))
        self.merge_overlapping_predictions = bool(merge_overlapping_predictions)
        self.prediction_merge_source_overlap_threshold = float(prediction_merge_source_overlap_threshold)
        self.prediction_merge_affected_overlap_threshold = float(prediction_merge_affected_overlap_threshold)
        self.prediction_merge_distance_km = float(prediction_merge_distance_km)
        self.prediction_merge_time_hours = float(prediction_merge_time_hours)
        self.max_visual_observation_context = int(max(0, max_visual_observation_context))
        self.visual_observation_memory_hours = float(max(0.0, visual_observation_memory_hours))
        self.visual_observation_records: List[Dict[str, Any]] = []
        self.max_text_observation_context = int(max(0, max_text_observation_context))
        self.text_observation_memory_hours = float(max(0.0, text_observation_memory_hours))
        self.text_observation_max_distance_km = float(max(0.0, text_observation_max_distance_km))
        self.text_observation_records: List[Dict[str, Any]] = []
        self.enable_sticky_predictions = bool(enable_sticky_predictions)
        self.sticky_prediction_min_confidence = (
            float(sticky_prediction_min_confidence)
            if sticky_prediction_min_confidence is not None
            else float(self.min_display_confidence)
        )
        default_sticky_max = max(1, int(max_predictions) * 4)
        self.sticky_prediction_max_records = int(sticky_prediction_max_records or default_sticky_max)
        # Sticky predictions are accepted low-level predictions retained for
        # visualization/debugging even if the supporting candidate cluster later
        # decays, is merged, or temporarily drops out of the current top-K set.
        # They are intentionally separate from self.predictions, which remains
        # the current online prediction state.
        self.sticky_predictions: Dict[str, IncidentPrediction] = {}
        self.predictions: Dict[str, IncidentPrediction] = {}
        self.rejected_cluster_memory: Dict[str, Dict[str, Any]] = {}
        self.last_sampling_metadata: Dict[str, Any] = {}
        self.last_pruning_payload: Dict[str, Any] = {}
        self.last_prediction_payload: Dict[str, Any] = {}
        self.update_index = 0

    def _remember_visual_observation(self, observation_output: Optional[Dict[str, Any]]) -> None:
        record = extract_visual_observation_record(observation_output)
        if record is None:
            return
        self.visual_observation_records.append(record)
        # Bound memory by count and by observation time when possible.
        reference_dt = parse_datetime(record.get("report_date")) or now_utc()
        if self.visual_observation_memory_hours > 0:
            cutoff = reference_dt - timedelta(hours=self.visual_observation_memory_hours)
            kept: List[Dict[str, Any]] = []
            for item in self.visual_observation_records:
                dt = parse_datetime(item.get("report_date"))
                if dt is None or dt >= cutoff:
                    kept.append(item)
            self.visual_observation_records = kept
        max_store = max(1, self.max_visual_observation_context * 4) if self.max_visual_observation_context > 0 else 0
        if max_store and len(self.visual_observation_records) > max_store:
            self.visual_observation_records = self.visual_observation_records[-max_store:]

    def _visual_context_for_prompt(self, candidates: Sequence[Any]) -> List[Dict[str, Any]]:
        if self.max_visual_observation_context <= 0:
            return []
        return visual_observation_context_for_prompt(
            self.visual_observation_records,
            candidates,
            max_items=self.max_visual_observation_context,
        )

    def _remember_text_observation(self, observation_output: Optional[Dict[str, Any]]) -> None:
        record = extract_text_observation_record(observation_output)
        if record is None:
            return
        self.text_observation_records.append(record)
        reference_dt = parse_datetime(record.get("report_date")) or now_utc()
        if self.text_observation_memory_hours > 0:
            cutoff = reference_dt - timedelta(hours=self.text_observation_memory_hours)
            kept: List[Dict[str, Any]] = []
            for item in self.text_observation_records:
                dt = parse_datetime(item.get("report_date"))
                if dt is None or dt >= cutoff:
                    kept.append(item)
            self.text_observation_records = kept
        max_store = max(1, self.max_text_observation_context * 8) if self.max_text_observation_context > 0 else 0
        if max_store and len(self.text_observation_records) > max_store:
            self.text_observation_records = self.text_observation_records[-max_store:]

    def remember_observation_context(self, observation_output: Optional[Dict[str, Any]]) -> None:
        """Remember visual and citizen/twitter/text evidence even on cadence-skipped observations."""
        self._remember_visual_observation(observation_output)
        self._remember_text_observation(observation_output)

    def _text_context_for_pruned_candidates(
        self,
        kept_for_prediction: Sequence[Tuple[Any, Dict[str, Any], Sequence[Dict[str, Any]]]],
    ) -> List[Dict[str, Any]]:
        if self.max_text_observation_context <= 0:
            return []
        return text_observation_context_for_pruned_candidates(
            self.text_observation_records,
            kept_for_prediction,
            max_items=self.max_text_observation_context,
            max_distance_km=self.text_observation_max_distance_km,
            time_window_hours=self.text_observation_memory_hours or 6.0,
        )

    def _call_llm(self, prompt: str, *, failure_label: str) -> Dict[str, Any]:
        if self.model_backend != "langchain" or self.llm is None:
            return {}
        try:
            return invoke_llm_json(self.llm, prompt)
        except Exception as exc:
            log(f"Incident prediction {failure_label} LLM call failed; falling back to heuristic: {exc}")
            return {}

    def _llm_pruning_assessments(
        self,
        candidates: Sequence[Any],
        *,
        sampling_metadata: Dict[str, Any],
        visual_observation_context: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        prompt = pruning_prompt(
            candidates,
            sampling_metadata=sampling_metadata,
            max_candidates=self.llm_prune_top_k,
            visual_observation_context=visual_observation_context,
        )
        payload = self._call_llm(prompt, failure_label="pruning")
        self.last_pruning_payload = payload
        return {
            str(item.get("candidate_id")): item
            for item in payload.get("cluster_pruning", [])
            if isinstance(item, dict) and item.get("candidate_id")
        }

    def _llm_prediction_assessments(
        self,
        pruned_summaries: Sequence[Dict[str, Any]],
        *,
        visual_observation_context: Optional[Sequence[Dict[str, Any]]] = None,
        text_observation_context: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        if not pruned_summaries:
            self.last_prediction_payload = {}
            return {}
        prompt = incident_decision_prompt(
            pruned_summaries,
            allowed_incident_types=self.allowed_incident_types,
            visual_observation_context=visual_observation_context,
            text_observation_context=text_observation_context,
        )
        payload = self._call_llm(prompt, failure_label="incident-decision")
        self.last_prediction_payload = payload
        return {
            str(item.get("candidate_id")): item
            for item in payload.get("incident_predictions", [])
            if isinstance(item, dict) and item.get("candidate_id")
        }

    def _default_prediction_assessment(self, candidate: Any, *, symbolic_score: float) -> Dict[str, Any]:
        # Heuristic fallback for development and cached/non-LLM runs. It still
        # produces a yes/no decision after pruning, but the decision is purely
        # evidence-threshold based.
        confidence = max(heuristic_confidence(candidate), symbolic_score)
        enough_evidence = (
            confidence >= 0.18
            and (num_supporting_reports(candidate) >= 1 or get_candidate_mass(candidate) > 0.0)
        )
        return {
            "candidate_id": get_candidate_id(candidate),
            "is_incident": bool(enough_evidence),
            "incident_type": validate_incident_type(get_candidate_type(candidate), self.allowed_incident_types, default=get_candidate_type(candidate)),
            "state": heuristic_state(candidate, confidence),
            "confidence": confidence,
            "rationale": "Heuristic fallback decision after symbolic/LLM pruning; enable INCIDENT_PREDICTION_BACKEND='langchain' for LLM prediction.",
        }

    def _suppress_cluster(self, candidate: Any, reason: str, assessment: Dict[str, Any]) -> None:
        if not self.suppress_nonincident_clusters:
            return
        cid = get_candidate_id(candidate)
        self.rejected_cluster_memory[cid] = {
            "candidate_id": cid,
            "rejected_at_update": self.update_index,
            "expires_after_update": self.update_index + self.suppressed_cluster_ttl_updates if self.suppressed_cluster_ttl_updates > 0 else None,
            "reason": reason,
            "assessment": assessment,
            "hypotheses_preserved": True,
        }

    def _prune_suppressed_memory(self) -> None:
        keep: Dict[str, Dict[str, Any]] = {}
        for cid, item in self.rejected_cluster_memory.items():
            expires = item.get("expires_after_update")
            if expires is not None and self.update_index > int(expires):
                continue
            keep[cid] = item
        self.rejected_cluster_memory = keep

    def suppressed_candidate_ids(self) -> set[str]:
        self._prune_suppressed_memory()
        return set(self.rejected_cluster_memory.keys())

    def filter_display_candidates(self, candidates: Sequence[Any]) -> List[Any]:
        suppressed = self.suppressed_candidate_ids()
        return [c for c in candidates if get_candidate_id(c) not in suppressed]

    def _is_sticky_prediction_candidate(self, prediction: IncidentPrediction) -> bool:
        """Return True if a prediction should remain visible once accepted.

        Sticky mode is deliberately restricted to low-level incident records.
        High-level/composite records can still be recomputed by composition, but
        the user-facing source-cell detections should not vanish merely because
        the online particle/cluster state churned later in the same run.
        """
        if not self.enable_sticky_predictions:
            return False
        if getattr(prediction, "level", "low_level") == "high_level":
            return False
        if str(getattr(prediction, "state", "")).lower() in {"", "rejected"}:
            return False
        try:
            confidence = float(getattr(prediction, "confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return confidence >= self.sticky_prediction_min_confidence

    def _sticky_copy(self, prediction: IncidentPrediction, *, first_seen_update: Optional[int] = None) -> IncidentPrediction:
        pred = copy.deepcopy(prediction)
        if str(pred.state).lower() in {"ended", "rejected", ""}:
            # Keep accepted detections visible as a stable marker even if the
            # current online state later marks the transient cluster ended.
            pred.state = "decaying"
        if not isinstance(pred.supporting_evidence, dict):
            pred.supporting_evidence = {}
        sticky_meta = dict(pred.supporting_evidence.get("sticky_prediction") or {})
        sticky_meta.setdefault("first_seen_update", first_seen_update if first_seen_update is not None else self.update_index)
        sticky_meta["last_seen_update"] = self.update_index
        sticky_meta["mode"] = "sticky_low_level_prediction"
        sticky_meta["reason"] = (
            "Retained after first accepted low-level prediction so visualization "
            "does not disappear when later clustering/prediction updates churn."
        )
        pred.supporting_evidence["sticky_prediction"] = sticky_meta
        return pred

    def _update_sticky_predictions(self, current_predictions: Sequence[IncidentPrediction]) -> None:
        if not self.enable_sticky_predictions:
            return
        for pred in current_predictions:
            if not self._is_sticky_prediction_candidate(pred):
                continue
            previous = self.sticky_predictions.get(pred.prediction_id)
            first_seen = None
            if previous is not None and isinstance(previous.supporting_evidence, dict):
                meta = previous.supporting_evidence.get("sticky_prediction")
                if isinstance(meta, dict):
                    first_seen = meta.get("first_seen_update")
            self.sticky_predictions[pred.prediction_id] = self._sticky_copy(pred, first_seen_update=first_seen)

        if self.sticky_prediction_max_records > 0 and len(self.sticky_predictions) > self.sticky_prediction_max_records:
            selected = sorted(
                self.sticky_predictions.values(),
                key=lambda p: (
                    str(getattr(p, "state", "")) == "active",
                    safe_float(getattr(p, "confidence", 0.0), 0.0),
                    str(getattr(p, "updated_at", "")),
                ),
                reverse=True,
            )[: self.sticky_prediction_max_records]
            self.sticky_predictions = {p.prediction_id: p for p in selected}

    def sticky_visible_predictions(self) -> List[IncidentPrediction]:
        if not self.enable_sticky_predictions:
            return []
        return [
            p
            for p in self.sticky_predictions.values()
            if getattr(p, "level", "low_level") != "high_level"
            and str(getattr(p, "state", "")).lower() not in {"", "rejected"}
            and safe_float(getattr(p, "confidence", 0.0), 0.0) >= self.sticky_prediction_min_confidence
        ]

    def update(
        self,
        candidates: Sequence[Any],
        *,
        observation_output: Optional[Dict[str, Any]] = None,
    ) -> List[IncidentPrediction]:
        self.update_index += 1
        self.remember_observation_context(observation_output)
        self._prune_suppressed_memory()
        suppressed_now = self.suppressed_candidate_ids()
        candidates = [c for c in list(candidates) if get_candidate_id(c) not in suppressed_now]

        sampled_candidates, sampling_metadata = symbolic_diverse_top_k_candidates(
            candidates,
            k=self.llm_prune_top_k,
            spatial_diversity_km=self.symbolic_sampling_spatial_km,
            temporal_diversity_hours=self.symbolic_sampling_temporal_hours,
            diversity_weight=self.symbolic_sampling_diversity_weight,
        )
        visual_context = self._visual_context_for_prompt(sampled_candidates)
        if isinstance(sampling_metadata, dict):
            sampling_metadata["visual_observation_context_count"] = len(visual_context)
        self.last_sampling_metadata = sampling_metadata
        score_by_id = sampling_metadata.get("score_by_candidate_id", {}) if isinstance(sampling_metadata, dict) else {}

        pruning_by_id = self._llm_pruning_assessments(
            sampled_candidates,
            sampling_metadata=sampling_metadata,
            visual_observation_context=visual_context,
        )

        # Stage 1: prune clusters/source cells. This does not delete hypotheses.
        kept_for_prediction: List[Tuple[Any, Dict[str, Any], List[Dict[str, Any]]]] = []
        origin = _weighted_origin(sampled_candidates)
        t0 = _time_origin(sampled_candidates)
        pruned_summaries: List[Dict[str, Any]] = []

        for candidate in sampled_candidates:
            cid = get_candidate_id(candidate)
            symbolic_score = safe_float(score_by_id.get(cid), symbolic_plausibility_score(candidate, sampled_candidates))
            pruning = dict(pruning_by_id.get(cid, {}))
            if not pruning:
                pruning = {
                    "candidate_id": cid,
                    "keep_cluster": True,
                    "confidence": symbolic_score,
                    "rationale": "Kept by symbolic evidence-aware top-K sampling; no LLM pruning decision was available.",
                }
            keep_cluster = pruning.get("keep_cluster", pruning.get("keep", True))
            if keep_cluster is False or str(keep_cluster).strip().lower() in {"false", "no", "0", "prune", "pruned", "reject", "rejected"}:
                self._suppress_cluster(candidate, pruning.get("prune_reason") or pruning.get("rationale") or "Pruned before prediction.", pruning)
                continue

            kept_source_cells, pruning_meta = apply_llm_source_cell_pruning(
                candidate,
                pruning,
                max_cells=self.max_cells_per_prediction,
            )
            pruning.setdefault("source_cell_pruning", pruning_meta)
            kept_for_prediction.append((candidate, pruning, kept_source_cells))
            pruned_summaries.append(
                anonymized_pruned_cluster_summary(
                    candidate,
                    kept_source_cells=kept_source_cells,
                    pruning_assessment=pruning,
                    origin=origin,
                    t0=t0,
                    grid_config=self.grid_config,
                )
            )

        # Stage 2: incident yes/no + allowed type decision over pruned clusters.
        text_context = self._text_context_for_pruned_candidates(kept_for_prediction)
        if isinstance(sampling_metadata, dict):
            sampling_metadata["text_observation_context_count"] = len(text_context)
            self.last_sampling_metadata = sampling_metadata
        prediction_by_id = self._llm_prediction_assessments(
            pruned_summaries,
            visual_observation_context=visual_context,
            text_observation_context=text_context,
        )
        new_predictions: List[IncidentPrediction] = []
        for candidate, pruning, _kept_source_cells in kept_for_prediction:
            cid = get_candidate_id(candidate)
            symbolic_score = safe_float(score_by_id.get(cid), symbolic_plausibility_score(candidate, sampled_candidates))
            decision = dict(prediction_by_id.get(cid, {}))
            if not decision:
                decision = self._default_prediction_assessment(candidate, symbolic_score=symbolic_score)
            decision["incident_type"] = validate_incident_type(
                decision.get("incident_type") or get_candidate_type(candidate),
                self.allowed_incident_types,
                default=get_candidate_type(candidate),
            )
            is_incident = decision.get("is_incident", True)
            if is_incident is False or str(is_incident).strip().lower() in {"false", "no", "0", "reject", "not_incident"}:
                self._suppress_cluster(candidate, decision.get("rationale") or "Prediction LLM said this pruned cluster is not an incident.", decision)
                continue

            pred = build_pruned_cluster_record(
                candidate,
                pruning_assessment=pruning,
                prediction_assessment=decision,
                allowed_incident_types=self.allowed_incident_types,
                grid_config=self.grid_config,
                observation_output=observation_output,
                max_cells=self.max_cells_per_prediction,
            )
            if pred is None:
                self._suppress_cluster(candidate, "Prediction decision produced no incident record.", decision)
                continue
            if pred.state == "hypothesized" and pred.confidence >= self.active_confidence_threshold:
                pred.state = "active"
            if observation_output is not None:
                pred.supporting_evidence.setdefault("last_observation_report_id", observation_output.get("report_id"))
                pred.supporting_evidence.setdefault("last_observation_time", observation_output.get("report_date"))
            if visual_context:
                pred.supporting_evidence.setdefault("visual_observation_context_used", visual_context[: self.max_visual_observation_context])
            if text_context:
                pred.supporting_evidence.setdefault("text_observation_context_used", text_context[: self.max_text_observation_context])
            self.predictions[pred.prediction_id] = pred
            new_predictions.append(pred)

        kept = [p for p in self.predictions.values() if p.state != "rejected" and p.confidence >= max(0.0, self.min_display_confidence * 0.5)]
        if self.merge_overlapping_predictions:
            kept = merge_overlapping_incident_predictions(
                kept,
                grid_config=self.grid_config,
                max_cells_per_prediction=self.max_cells_per_prediction,
                source_overlap_threshold=self.prediction_merge_source_overlap_threshold,
                affected_overlap_threshold=self.prediction_merge_affected_overlap_threshold,
                distance_km_threshold=self.prediction_merge_distance_km,
                time_hours_threshold=self.prediction_merge_time_hours,
            )
        kept.sort(key=lambda p: (p.state == "active", p.confidence, p.updated_at), reverse=True)
        kept = kept[: self.max_predictions]
        self.predictions = {p.prediction_id: p for p in kept}
        self._update_sticky_predictions(kept)
        self.memory.extend(kept)
        return self.visible_predictions()

    def visible_predictions(self) -> List[IncidentPrediction]:
        current = [
            p
            for p in self.predictions.values()
            if p.state in {"hypothesized", "active", "decaying"} and p.confidence >= self.min_display_confidence
        ]
        # Sticky predictions are added underneath current predictions.  If a
        # current prediction has the same id, the current record wins; otherwise
        # the sticky record remains visible.
        combined: Dict[str, IncidentPrediction] = {p.prediction_id: p for p in self.sticky_visible_predictions()}
        combined.update({p.prediction_id: p for p in current})
        return sorted(
            combined.values(),
            key=lambda x: (x.level == "high_level", x.state == "active", x.confidence),
            reverse=True,
        )

    def save_state(self, path: str | Path) -> Path:
        payload = {
            "schema_version": "incident_prediction_tracker_state.v2.prune_then_predict",
            "update_index": self.update_index,
            "num_predictions": len(self.predictions),
            "num_sticky_predictions": len(self.sticky_predictions),
            "predictions": [p.to_dict() for p in sorted(self.predictions.values(), key=lambda p: p.confidence, reverse=True)],
            "sticky_predictions": [p.to_dict() for p in sorted(self.sticky_predictions.values(), key=lambda p: p.confidence, reverse=True)],
            "visible_predictions": [p.to_dict() for p in self.visible_predictions()],
            "memory": self.memory.to_dict(),
            "last_symbolic_sampling": self.last_sampling_metadata,
            "last_pruning_payload": self.last_pruning_payload,
            "last_prediction_payload": self.last_prediction_payload,
            "suppressed_clusters": list(self.rejected_cluster_memory.values()),
            "allowed_incident_types": list(self.allowed_incident_types),
            "visual_observation_memory": {
                "num_records": len(self.visual_observation_records),
                "max_prompt_records": self.max_visual_observation_context,
                "memory_window_hours": self.visual_observation_memory_hours,
            },
            "text_observation_memory": {
                "num_records": len(self.text_observation_records),
                "max_prompt_records": self.max_text_observation_context,
                "memory_window_hours": self.text_observation_memory_hours,
                "max_distance_km": self.text_observation_max_distance_km,
            },
        }
        return write_json(path, payload, overwrite=True)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def prediction_display_intensity(prediction: IncidentPrediction) -> int:
    if prediction.level == "high_level":
        base = 85
    elif prediction.state == "active":
        base = 75
    elif prediction.state == "hypothesized":
        base = 55
    elif prediction.state == "decaying":
        base = 40
    else:
        base = 20
    return max(10, min(100, int(round(base + 20 * clamp01(prediction.confidence)))))


def prediction_grid_points(
    predictions: Sequence[IncidentPrediction],
    *,
    max_cells_per_prediction: int = 40,
    low_level_color: str = "white",
    high_level_color: str = "blue",
    display_mode: str = "source",
) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []
    for prediction in predictions:
        mode = str(display_mode or "source").strip().lower()
        if mode == "coverage":
            cells = (prediction.affected_region or {}).get("cells", [])
        else:
            cells = (prediction.source_region or {}).get("source_cells", [])
            if not cells:
                cells = (prediction.affected_region or {}).get("cells", [])[:1]
        if not isinstance(cells, list):
            cells = []
        cells = [c for c in cells if isinstance(c, dict)][:max_cells_per_prediction]
        if not cells:
            centroid = (prediction.source_region or {}).get("centroid_cell")
            if isinstance(centroid, dict):
                cells = [{**centroid, "coverage_normalized": 1.0}]
        for idx, cell in enumerate(cells):
            try:
                i = int(cell["i"])
                j = int(cell["j"])
            except (KeyError, TypeError, ValueError):
                continue
            coverage = clamp01(safe_float(cell.get("coverage_normalized", cell.get("coverage")), 1.0 if idx == 0 else 0.5))
            intensity = int(round(prediction_display_intensity(prediction) * max(0.3, coverage)))
            text = (
                f"incident prediction ({display_mode}): {prediction.incident_type}\n"
                f"level={prediction.level}\n"
                f"state={prediction.state}\n"
                f"confidence={prediction.confidence:.3f}\n"
                f"start={(prediction.active_interval or {}).get('start')}\n"
                f"prediction={prediction.prediction_id[:8]}"
            )
            points.append(
                {
                    "i": i,
                    "j": j,
                    "color_intensity": max(1, min(100, intensity)),
                    "color": high_level_color if prediction.level == "high_level" else low_level_color,
                    "text": text,
                    "data": prediction.to_dict(),
                }
            )
    return points


def _post_grid_json(grid_server: Any, method: str, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if hasattr(grid_server, "_request_json"):
        return grid_server._request_json(method, path, payload)  # type: ignore[attr-defined]

    base_url = str(getattr(grid_server, "base_url", "http://127.0.0.1:8000")).rstrip("/")
    timeout_seconds = float(getattr(grid_server, "timeout_seconds", 2.0))
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        base_url + path,
        data=data,
        method=method.upper(),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        raw = response.read().decode("utf-8")
    if not raw:
        return {}
    value = json.loads(raw)
    return value if isinstance(value, dict) else {"value": value}




def _prediction_source_hull_polygon_payload(
    predictions: Sequence[IncidentPrediction],
    points: Sequence[Dict[str, Any]],
    *,
    layer_name: str = DEFAULT_INCIDENT_PREDICTION_POLYGON_COVERAGE_LAYER,
    cell_km: float = 0.25,
    visible: Optional[bool] = None,
    color: str = "#00E5FF",
    color_intensity: int = 70,
    fill_opacity: float = 0.32,
    stroke_opacity: float = 0.85,
) -> Dict[str, Any]:
    """Build a server request for a convex hull around displayed source cells.

    The white source cells remain the primary low-level prediction marker.  This
    payload asks the visualization server to compute the outer convex polygon
    from those same displayed cells and fill the middle as an incident-coverage
    hull.  The server owns the grid geometry, so we send grid indices rather than
    absolute polygon coordinates.
    """
    source_cells: List[Dict[str, Any]] = []
    seen: set[Tuple[int, int]] = set()
    prediction_ids: List[str] = []
    incident_types: List[str] = []

    for prediction in predictions:
        if getattr(prediction, "level", "low_level") == "high_level":
            continue
        prediction_ids.append(str(getattr(prediction, "prediction_id", "")))
        incident_types.append(str(getattr(prediction, "incident_type", "incident")))

    allowed_prediction_ids = {pid for pid in prediction_ids if pid}
    for point in points:
        data = point.get("data") if isinstance(point.get("data"), dict) else {}
        if data.get("level") == "high_level":
            continue
        if allowed_prediction_ids and data.get("prediction_id") not in allowed_prediction_ids:
            continue
        try:
            i = int(point["i"])
            j = int(point["j"])
        except (KeyError, TypeError, ValueError):
            continue
        key = (i, j)
        if key in seen:
            continue
        seen.add(key)
        source_cells.append({"i": i, "j": j})

    polygons: List[Dict[str, Any]] = []
    if source_cells:
        unique_types = sorted({t for t in incident_types if t})
        polygons.append(
            {
                "polygon_id": "all_low_level_prediction_source_hull",
                "cells": source_cells,
                "color": color,
                "color_intensity": int(color_intensity),
                "fill_opacity": float(fill_opacity),
                "stroke_opacity": float(stroke_opacity),
                "weight": 2,
                "text": (
                    "incident coverage hull from low-level prediction source cells\n"
                    f"predictions={len(allowed_prediction_ids)}\n"
                    f"source_cells={len(source_cells)}\n"
                    f"incident_types={unique_types}"
                ),
                "data": {
                    "mode": "convex_hull_of_displayed_low_level_prediction_source_cells",
                    "prediction_ids": sorted(allowed_prediction_ids),
                    "incident_types": unique_types,
                    "num_source_cells": len(source_cells),
                },
            }
        )

    return {
        "layer_name": layer_name,
        "cell_km": float(cell_km),
        "polygons": polygons,
        "visible": visible,
    }


def _highlight_prediction_source_hull_polygon(
    grid_server: Optional[Any],
    predictions: Sequence[IncidentPrediction],
    points: Sequence[Dict[str, Any]],
    *,
    cell_km: float,
    layer_name: str = DEFAULT_INCIDENT_PREDICTION_POLYGON_COVERAGE_LAYER,
    visible: Optional[bool] = None,
    color: str = "#00E5FF",
    color_intensity: int = 70,
    fill_opacity: float = 0.32,
) -> Optional[Dict[str, Any]]:
    if grid_server is None:
        return None
    payload = _prediction_source_hull_polygon_payload(
        predictions,
        points,
        layer_name=layer_name,
        cell_km=cell_km,
        visible=visible,
        color=color,
        color_intensity=color_intensity,
        fill_opacity=fill_opacity,
    )
    try:
        return _post_grid_json(grid_server, "POST", "/grid/highlight_polygon_from_cells_replace", payload)
    except Exception as exc:
        # Older visualization servers do not have polygon support. Do not fail
        # incident prediction just because the optional hull overlay is missing.
        log(f"WARNING: could not display incident coverage polygon layer {layer_name!r}: {exc}")
        return None

def highlight_incident_predictions(
    grid_server: Optional[Any],
    predictions: Sequence[IncidentPrediction],
    *,
    layer_name: str = DEFAULT_INCIDENT_PREDICTION_LAYER,
    cell_km: float = 0.25,
    visible: bool = True,
    max_cells_per_prediction: int = 40,
    low_level_color: str = "white",
    high_level_color: str = "blue",
    display_mode: str = "source",
    emit_source_hull_polygon: bool = True,
    source_hull_polygon_layer_name: str = DEFAULT_INCIDENT_PREDICTION_POLYGON_COVERAGE_LAYER,
    source_hull_polygon_visible: Optional[bool] = None,
    source_hull_polygon_color: str = "#00E5FF",
    source_hull_polygon_intensity: int = 70,
    source_hull_polygon_fill_opacity: float = 0.32,
) -> Optional[Dict[str, Any]]:
    if grid_server is None:
        return None
    points = prediction_grid_points(
        predictions,
        max_cells_per_prediction=max_cells_per_prediction,
        low_level_color=low_level_color,
        high_level_color=high_level_color,
        display_mode=display_mode,
    )
    payload = {
        "layer_name": layer_name,
        "cell_km": float(cell_km),
        "data": points,
        "visible": bool(visible),
    }
    result: Optional[Dict[str, Any]] = None
    if hasattr(grid_server, "replace_layer_points"):
        result = grid_server.replace_layer_points(payload)  # type: ignore[attr-defined]
    else:
        try:
            result = _post_grid_json(grid_server, "POST", "/highlight_batch_replace", payload)
        except Exception as replace_exc:
            try:
                _post_grid_json(
                    grid_server,
                    "POST",
                    "/grid/clear_layer",
                    {"layer_name": layer_name, "visible": bool(visible)},
                )
                if not points:
                    result = {"status": "ok", "mode": "clear_fallback", "layer_name": layer_name, "num_cells": 0}
                else:
                    result = _post_grid_json(grid_server, "POST", "/highlight_batch_direct", payload)
            except Exception:
                raise replace_exc

    if emit_source_hull_polygon and str(display_mode or "source").strip().lower() == "source":
        polygon_result = _highlight_prediction_source_hull_polygon(
            grid_server,
            predictions,
            points,
            cell_km=cell_km,
            layer_name=source_hull_polygon_layer_name,
            visible=source_hull_polygon_visible,
            color=source_hull_polygon_color,
            color_intensity=source_hull_polygon_intensity,
            fill_opacity=source_hull_polygon_fill_opacity,
        )
        if isinstance(result, dict):
            result["source_hull_polygon"] = polygon_result
    return result


# ---------------------------------------------------------------------------
# Batch entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    CANDIDATES_PATH = Path("detection/incidents/candidate_incidents.json")
    OUTPUT_PATH = Path("detection/incidents/incident_predictions.json")
    payload = read_json(CANDIDATES_PATH)
    candidates = payload.get("candidates", []) if isinstance(payload.get("candidates"), list) else []
    tracker = IncidentPredictionTracker(model_backend="heuristic")
    predictions = tracker.update(candidates)
    tracker.save_state(OUTPUT_PATH)
    log(f"Predicted {len(predictions)} incident record(s).")
    log(f"Saved incident predictions to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
