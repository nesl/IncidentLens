#!/usr/bin/env python3
"""Compose low-level incident predictions into operational complexes.

This module runs after ``incident_prediction.py``.  It treats the records emitted
by ``IncidentPredictionTracker`` as already-detected low-level incidents, then
maintains a separate graph of composite/operational-complex incidents.

The LLM, when enabled, only receives anonymized relative features: local x/y
coordinates in kilometers, relative start times, durations/gaps, evidence/effect
categories, confidence/state summaries, and symbolic compatibility scores.  It
never receives real coordinates, place names, absolute datetimes, URLs, sensor
IDs, report IDs, or incident names.
"""

from __future__ import annotations

import json
import math
import re
import sys
import uuid
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:  # package execution
    from detection.incident_prediction import (  # type: ignore
        IncidentPrediction,
        clamp01,
        extract_json_object,
        haversine_km,
        iso_z,
        parse_datetime,
        safe_float,
        write_json,
    )
except Exception:  # script/local execution
    try:
        from incident_prediction import (  # type: ignore
            IncidentPrediction,
            clamp01,
            extract_json_object,
            haversine_km,
            iso_z,
            parse_datetime,
            safe_float,
            write_json,
        )
    except Exception:  # isolated tests / very defensive fallback
        IncidentPrediction = Any  # type: ignore

        def clamp01(value: float) -> float:
            return max(0.0, min(1.0, float(value)))

        def safe_float(value: Any, default: float = 0.0) -> float:
            try:
                if value is None:
                    return default
                return float(value)
            except (TypeError, ValueError):
                return default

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

        def write_json(path: str | Path, value: Dict[str, Any], *, overwrite: bool = True) -> Path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and not overwrite:
                raise FileExistsError(path)
            with path.open("w", encoding="utf-8") as outfile:
                json.dump(value, outfile, ensure_ascii=False, indent=2, sort_keys=True)
                outfile.write("\n")
            return path


COMPOSITION_SCHEMA_VERSION = "incident_composition.v1"
DEFAULT_COMPOSITION_LAYER = "incident_compositions"
COMPOSITE_STATES = {"hypothesized", "active", "ended", "rejected"}
OPERATIONAL_RELATIONSHIP = "operational_complex"

# Intentionally broad; this is only a weak symbolic prior.  The LLM should still
# judge ambiguous groups from anonymized features.
RELATED_TYPE_GROUPS = [
    {"wildfire", "fire", "road closure", "road vehicle accident", "smoke", "air quality"},
    {"flood", "road closure", "road vehicle accident", "water"},
    {"civil protest", "demonstration", "road closure", "road vehicle accident", "terrorist incident", "dangerous person threat"},
    {"active shooter situation", "school closing", "dangerous person threat", "terrorist incident"},
]

COMPOSITE_PALETTE = [
    "magenta",
    "orange",
    "lime",
    "yellow",
    "violet",
    "deepskyblue",
    "gold",
    "hotpink",
    "springgreen",
    "white",
]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def append_jsonl(path: str | Path, values: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as outfile:
        for value in values:
            outfile.write(json.dumps(value, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as infile:
        value = json.load(infile)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def stable_id(namespace: str, parts: Sequence[Any]) -> str:
    text = namespace + "|" + "|".join(str(p) for p in parts)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, text))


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


def _dictish(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_dict"):
        try:
            out = value.to_dict()
            if isinstance(out, dict):
                return out
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return dict(value.__dict__)
        except Exception:
            pass
    return {}


# ---------------------------------------------------------------------------
# Prediction access helpers
# ---------------------------------------------------------------------------


def prediction_to_dict(prediction: Any) -> Dict[str, Any]:
    if isinstance(prediction, dict):
        return prediction
    if hasattr(prediction, "to_dict"):
        value = prediction.to_dict()
        if isinstance(value, dict):
            return value
    return _dictish(prediction)


def prediction_id(prediction: Any) -> str:
    if isinstance(prediction, dict):
        return str(prediction.get("prediction_id") or prediction.get("id") or uuid.uuid4())
    return str(getattr(prediction, "prediction_id", None) or uuid.uuid4())


def prediction_type(prediction: Any) -> str:
    if isinstance(prediction, dict):
        return str(prediction.get("incident_type") or "unknown")
    return str(getattr(prediction, "incident_type", "unknown") or "unknown")


def prediction_state(prediction: Any) -> str:
    if isinstance(prediction, dict):
        return str(prediction.get("state") or "hypothesized")
    return str(getattr(prediction, "state", "hypothesized") or "hypothesized")


def prediction_confidence(prediction: Any) -> float:
    if isinstance(prediction, dict):
        return clamp01(safe_float(prediction.get("confidence"), 0.0))
    return clamp01(safe_float(getattr(prediction, "confidence", 0.0), 0.0))


def prediction_level(prediction: Any) -> str:
    if isinstance(prediction, dict):
        return str(prediction.get("level") or "low_level")
    return str(getattr(prediction, "level", "low_level") or "low_level")


def prediction_source_region(prediction: Any) -> Dict[str, Any]:
    if isinstance(prediction, dict):
        value = prediction.get("source_region") or {}
    else:
        value = getattr(prediction, "source_region", {}) or {}
    return value if isinstance(value, dict) else {}


def prediction_affected_region(prediction: Any) -> Dict[str, Any]:
    if isinstance(prediction, dict):
        value = prediction.get("affected_region") or {}
    else:
        value = getattr(prediction, "affected_region", {}) or {}
    return value if isinstance(value, dict) else {}


def prediction_interval(prediction: Any) -> Dict[str, Optional[str]]:
    if isinstance(prediction, dict):
        value = prediction.get("active_interval") or {}
    else:
        value = getattr(prediction, "active_interval", {}) or {}
    if not isinstance(value, dict):
        return {"start": None, "end": None}
    return {"start": value.get("start"), "end": value.get("end")}


def prediction_supporting_evidence(prediction: Any) -> Dict[str, Any]:
    if isinstance(prediction, dict):
        value = prediction.get("supporting_evidence") or {}
    else:
        value = getattr(prediction, "supporting_evidence", {}) or {}
    return value if isinstance(value, dict) else {}


def prediction_candidate_ids(prediction: Any) -> List[str]:
    if isinstance(prediction, dict):
        value = prediction.get("candidate_ids") or []
    else:
        value = getattr(prediction, "candidate_ids", []) or []
    return [str(x) for x in _as_list(value) if x is not None]


def prediction_cells(prediction: Any, *, prefer_source: bool = False) -> List[Dict[str, Any]]:
    src = prediction_source_region(prediction)
    aff = prediction_affected_region(prediction)
    cells = src.get("source_cells") if prefer_source else aff.get("cells")
    if not isinstance(cells, list) or not cells:
        cells = aff.get("cells") if prefer_source else src.get("source_cells")
    if not isinstance(cells, list):
        cells = []
    return [c for c in cells if isinstance(c, dict)]


def prediction_cell_ids(prediction: Any) -> Set[str]:
    ids: Set[str] = set()
    for cell in prediction_cells(prediction):
        try:
            i = int(cell.get("i"))
            j = int(cell.get("j"))
        except (TypeError, ValueError):
            continue
        ids.add(f"{i}_{j}")
    return ids


def prediction_centroid(prediction: Any) -> Optional[Tuple[float, float]]:
    src = prediction_source_region(prediction)
    lat = src.get("latitude", src.get("lat"))
    lon = src.get("longitude", src.get("lon"))
    try:
        if lat is not None and lon is not None:
            return float(lat), float(lon)
    except (TypeError, ValueError):
        pass

    cells = prediction_cells(prediction, prefer_source=True) or prediction_cells(prediction)
    if not cells:
        return None
    lats: List[float] = []
    lons: List[float] = []
    weights: List[float] = []
    for cell in cells:
        lat = cell.get("latitude", cell.get("lat"))
        lon = cell.get("longitude", cell.get("lon"))
        try:
            if lat is None or lon is None:
                continue
            lats.append(float(lat))
            lons.append(float(lon))
            weights.append(max(0.001, safe_float(cell.get("coverage_normalized", cell.get("coverage", cell.get("mass"))), 1.0)))
        except (TypeError, ValueError):
            continue
    if not lats:
        return None
    total = sum(weights) or len(weights)
    return sum(lat * w for lat, w in zip(lats, weights)) / total, sum(lon * w for lon, w in zip(lons, weights)) / total


def prediction_start_dt(prediction: Any) -> Optional[datetime]:
    return parse_datetime(prediction_interval(prediction).get("start"))


def prediction_end_dt(prediction: Any) -> Optional[datetime]:
    return parse_datetime(prediction_interval(prediction).get("end"))


def prediction_duration_hours(prediction: Any) -> Optional[float]:
    start = prediction_start_dt(prediction)
    end = prediction_end_dt(prediction)
    if start is None:
        return None
    if end is None:
        return None
    return max(0.0, (end - start).total_seconds() / 3600.0)


def extract_evidence_terms(prediction: Any, key: str) -> Set[str]:
    support = prediction_supporting_evidence(prediction)
    out: Set[str] = set()

    direct = support.get(key)
    if direct is not None:
        out |= {str(x).strip().lower() for x in _as_list(direct) if str(x).strip()}

    for nested_key in ("hypothesis_info", "supporting_evidence"):
        nested = support.get(nested_key)
        if isinstance(nested, dict):
            value = nested.get(key)
            out |= {str(x).strip().lower() for x in _as_list(value) if str(x).strip()}

    # Common alternate names used by older summaries.
    if key == "effects":
        for alt in ("effect", "observed_effects"):
            value = support.get(alt)
            out |= {str(x).strip().lower() for x in _as_list(value) if str(x).strip()}
    if key == "sensor_types":
        for alt in ("modalities", "source_types"):
            value = support.get(alt)
            out |= {str(x).strip().lower() for x in _as_list(value) if str(x).strip()}
    return out


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


def type_compatibility(a: str, b: str) -> float:
    aa = str(a or "").strip().lower()
    bb = str(b or "").strip().lower()
    if not aa or not bb:
        return 0.0
    if aa == bb:
        return 1.0
    for group in RELATED_TYPE_GROUPS:
        if aa in group and bb in group:
            return 0.65
    if aa in bb or bb in aa:
        return 0.55
    return 0.15


def spatial_compatibility(a: Any, b: Any, *, spatial_scale_km: float) -> Tuple[float, Optional[float], float]:
    overlap = 0.0
    a_cells = prediction_cell_ids(a)
    b_cells = prediction_cell_ids(b)
    if a_cells or b_cells:
        overlap = len(a_cells & b_cells) / max(1, len(a_cells | b_cells))

    ac = prediction_centroid(a)
    bc = prediction_centroid(b)
    distance: Optional[float] = None
    proximity = 0.35 if overlap > 0 else 0.0
    if ac is not None and bc is not None:
        distance = haversine_km(ac[0], ac[1], bc[0], bc[1])
        proximity = math.exp(-distance / max(0.1, spatial_scale_km))
    return max(overlap, proximity), distance, overlap


def temporal_gap_hours(a: Any, b: Any) -> Optional[float]:
    a_start = prediction_start_dt(a)
    b_start = prediction_start_dt(b)
    if a_start is None or b_start is None:
        return None
    a_end = prediction_end_dt(a) or a_start
    b_end = prediction_end_dt(b) or b_start
    if a_start <= b_end and b_start <= a_end:
        return 0.0
    if a_end < b_start:
        return (b_start - a_end).total_seconds() / 3600.0
    return (a_start - b_end).total_seconds() / 3600.0


def temporal_compatibility(a: Any, b: Any) -> Tuple[float, Optional[float]]:
    gap_h = temporal_gap_hours(a, b)
    if gap_h is None:
        return 0.35, None
    gap_d = gap_h / 24.0
    if gap_h <= 6:
        return 1.0, gap_h
    if gap_h <= 24:
        return 0.9, gap_h
    if gap_h <= 72:
        return 0.78, gap_h
    if gap_d <= 14:
        return 0.62, gap_h
    if 21 <= gap_d <= 45:  # monthly-like recurrence/operational cycle.
        return 0.68, gap_h
    if gap_d <= 120:
        return 0.45, gap_h
    if gap_d <= 365:
        return 0.25, gap_h
    return 0.08, gap_h


def pair_features(a: Any, b: Any, *, spatial_scale_km: float = 25.0) -> Dict[str, Any]:
    type_score = type_compatibility(prediction_type(a), prediction_type(b))
    spatial_score, distance, overlap = spatial_compatibility(a, b, spatial_scale_km=spatial_scale_km)
    temporal_score, gap_h = temporal_compatibility(a, b)
    effect_score = jaccard(extract_evidence_terms(a, "effects"), extract_evidence_terms(b, "effects"))
    sensor_score = jaccard(extract_evidence_terms(a, "sensor_types"), extract_evidence_terms(b, "sensor_types"))
    confidence_score = min(prediction_confidence(a), prediction_confidence(b))

    # Operational complexes can include cross-type cascading incidents, so type
    # and time are important but not hard gates.
    score = clamp01(
        0.24 * type_score
        + 0.24 * spatial_score
        + 0.18 * temporal_score
        + 0.14 * effect_score
        + 0.08 * sensor_score
        + 0.12 * confidence_score
    )
    return {
        "prediction_ids": [prediction_id(a), prediction_id(b)],
        "type_compatibility": round(type_score, 6),
        "spatial_compatibility": round(spatial_score, 6),
        "centroid_distance_km": round(distance, 6) if distance is not None else None,
        "coverage_cell_jaccard": round(overlap, 6),
        "temporal_compatibility": round(temporal_score, 6),
        "temporal_gap_hours": round(gap_h, 6) if gap_h is not None else None,
        "effect_signature_similarity": round(effect_score, 6),
        "sensor_signature_similarity": round(sensor_score, 6),
        "confidence_floor": round(confidence_score, 6),
        "symbolic_pair_score": round(score, 6),
    }


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CompositionEdge:
    edge_id: str
    parent_composite_id: str
    child_prediction_id: str
    relationship: str = OPERATIONAL_RELATIONSHIP
    confidence: float = 0.0
    features: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    llm_assessment: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CompositeIncident:
    composite_id: str
    composite_type: str
    state: str
    confidence: float
    child_prediction_ids: List[str]
    active_interval: Dict[str, Optional[str]]
    spatial_summary: Dict[str, Any]
    temporal_summary: Dict[str, Any]
    evidence_summary: Dict[str, Any]
    composition: Dict[str, Any]
    rationale: str = ""
    llm_assessment: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Summaries and anonymized LLM context
# ---------------------------------------------------------------------------


def _weighted_origin(predictions: Sequence[Any]) -> Optional[Tuple[float, float]]:
    locs: List[Tuple[float, float]] = []
    weights: List[float] = []
    for p in predictions:
        loc = prediction_centroid(p)
        if loc is None:
            continue
        locs.append(loc)
        weights.append(max(0.001, prediction_confidence(p)))
    if not locs:
        return None
    total = sum(weights) or len(weights)
    return sum(lat * w for (lat, _), w in zip(locs, weights)) / total, sum(lon * w for (_, lon), w in zip(locs, weights)) / total


def _time_origin(predictions: Sequence[Any]) -> Optional[datetime]:
    dts = [prediction_start_dt(p) for p in predictions]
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


def _relative_start_hours(prediction: Any, t0: Optional[datetime]) -> Optional[float]:
    dt = prediction_start_dt(prediction)
    if dt is None or t0 is None:
        return None
    return round((dt - t0).total_seconds() / 3600.0, 3)


def anonymized_prediction_summary(prediction: Any, *, origin: Optional[Tuple[float, float]], t0: Optional[datetime]) -> Dict[str, Any]:
    loc = prediction_centroid(prediction)
    xy = None
    if loc is not None and origin is not None:
        xy = tuple(round(v, 3) for v in _local_xy_km(loc[0], loc[1], origin))
    cells = prediction_cells(prediction)[:8]
    anon_cells: List[Dict[str, Any]] = []
    for idx, cell in enumerate(cells):
        lat = cell.get("latitude", cell.get("lat"))
        lon = cell.get("longitude", cell.get("lon"))
        cell_xy = None
        try:
            if lat is not None and lon is not None and origin is not None:
                cell_xy = tuple(round(v, 3) for v in _local_xy_km(float(lat), float(lon), origin))
        except (TypeError, ValueError):
            cell_xy = None
        anon_cells.append(
            {
                "anon_cell_id": f"cell_{idx}",
                "xy_km": cell_xy,
                "coverage_normalized": round(clamp01(safe_float(cell.get("coverage_normalized", cell.get("coverage")), 0.0)), 3),
            }
        )
    return {
        "prediction_id": prediction_id(prediction),
        "incident_type": prediction_type(prediction),
        "state": prediction_state(prediction),
        "level": prediction_level(prediction),
        "confidence": round(prediction_confidence(prediction), 3),
        "relative_start_hours": _relative_start_hours(prediction, t0),
        "duration_hours": round(prediction_duration_hours(prediction), 3) if prediction_duration_hours(prediction) is not None else None,
        "source_xy_km": xy,
        "num_coverage_cells": len(prediction_cells(prediction)),
        "coverage_cells_sample": anon_cells,
        "evidence_kinds": {
            "effects": sorted(extract_evidence_terms(prediction, "effects")),
            "sensor_types": sorted(extract_evidence_terms(prediction, "sensor_types")),
        },
    }


def group_interval(predictions: Sequence[Any]) -> Dict[str, Optional[str]]:
    starts = [prediction_start_dt(p) for p in predictions]
    ends = [prediction_end_dt(p) for p in predictions]
    starts = [dt for dt in starts if dt is not None]
    ends = [dt for dt in ends if dt is not None]
    return {
        "start": iso_z(min(starts)) if starts else None,
        "end": iso_z(max(ends)) if ends else None,
    }


def aggregate_cells(predictions: Sequence[Any], *, max_cells: int = 200) -> List[Dict[str, Any]]:
    by_cell: Dict[str, Dict[str, Any]] = {}
    for pred in predictions:
        conf = max(0.001, prediction_confidence(pred))
        for cell in prediction_cells(pred):
            try:
                i = int(cell.get("i"))
                j = int(cell.get("j"))
            except (TypeError, ValueError):
                continue
            key = f"{i}_{j}"
            if key not in by_cell:
                by_cell[key] = {
                    "cell_id": key,
                    "i": i,
                    "j": j,
                    "latitude": cell.get("latitude", cell.get("lat")),
                    "longitude": cell.get("longitude", cell.get("lon")),
                    "coverage": 0.0,
                    "component_prediction_ids": [],
                }
            strength = max(0.05, safe_float(cell.get("coverage_normalized", cell.get("coverage", cell.get("mass"))), 1.0))
            by_cell[key]["coverage"] += conf * strength
            by_cell[key]["component_prediction_ids"].append(prediction_id(pred))
    cells = sorted(by_cell.values(), key=lambda c: safe_float(c.get("coverage")), reverse=True)[:max_cells]
    max_cov = max((safe_float(c.get("coverage")) for c in cells), default=0.0)
    if max_cov > 0:
        for cell in cells:
            cell["coverage_normalized"] = clamp01(safe_float(cell.get("coverage")) / max_cov)
            cell["component_prediction_ids"] = sorted(set(cell.get("component_prediction_ids", [])))
    return cells


def summarize_spatial(predictions: Sequence[Any], *, max_cells: int = 200) -> Dict[str, Any]:
    cells = aggregate_cells(predictions, max_cells=max_cells)
    locs: List[Tuple[float, float]] = []
    weights: List[float] = []
    for pred in predictions:
        loc = prediction_centroid(pred)
        if loc is None:
            continue
        locs.append(loc)
        weights.append(max(0.001, prediction_confidence(pred)))
    lat = lon = None
    if locs:
        total = sum(weights) or len(weights)
        lat = sum(a * w for (a, _), w in zip(locs, weights)) / total
        lon = sum(b * w for (_, b), w in zip(locs, weights)) / total
    distances: List[float] = []
    if lat is not None and lon is not None:
        for loc in locs:
            distances.append(haversine_km(float(lat), float(lon), loc[0], loc[1]))
    return {
        "centroid": {"latitude": lat, "longitude": lon},
        "cells": cells,
        "num_cells": len(cells),
        "spread_km": {
            "max": round(max(distances), 6) if distances else 0.0,
            "mean": round(sum(distances) / len(distances), 6) if distances else 0.0,
        },
    }


def summarize_temporal(predictions: Sequence[Any]) -> Dict[str, Any]:
    starts = [prediction_start_dt(p) for p in predictions]
    starts = sorted([dt for dt in starts if dt is not None])
    gaps_days = [round((b - a).total_seconds() / 86400.0, 6) for a, b in zip(starts, starts[1:])]
    return {
        "active_interval": group_interval(predictions),
        "num_children_with_start": len(starts),
        "gap_days": gaps_days,
        "gap_days_summary": {
            "min": min(gaps_days) if gaps_days else None,
            "max": max(gaps_days) if gaps_days else None,
            "mean": round(sum(gaps_days) / len(gaps_days), 6) if gaps_days else None,
        },
    }


def summarize_evidence(predictions: Sequence[Any]) -> Dict[str, Any]:
    type_counts: Dict[str, int] = {}
    effects: Set[str] = set()
    sensors: Set[str] = set()
    states: Dict[str, int] = {}
    confidences: List[float] = []
    for p in predictions:
        typ = prediction_type(p)
        type_counts[typ] = type_counts.get(typ, 0) + 1
        state = prediction_state(p)
        states[state] = states.get(state, 0) + 1
        effects |= extract_evidence_terms(p, "effects")
        sensors |= extract_evidence_terms(p, "sensor_types")
        confidences.append(prediction_confidence(p))
    return {
        "incident_type_counts": type_counts,
        "states": states,
        "effects": sorted(effects),
        "sensor_types": sorted(sensors),
        "confidence_summary": {
            "min": round(min(confidences), 6) if confidences else 0.0,
            "max": round(max(confidences), 6) if confidences else 0.0,
            "mean": round(sum(confidences) / len(confidences), 6) if confidences else 0.0,
        },
    }


def group_symbolic_score(predictions: Sequence[Any], pair_feature_map: Dict[Tuple[str, str], Dict[str, Any]]) -> float:
    ids = [prediction_id(p) for p in predictions]
    pair_scores: List[float] = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            key = tuple(sorted([a, b]))
            if key in pair_feature_map:
                pair_scores.append(safe_float(pair_feature_map[key].get("symbolic_pair_score"), 0.0))
    pair_avg = sum(pair_scores) / len(pair_scores) if pair_scores else 0.0
    conf_avg = sum(prediction_confidence(p) for p in predictions) / max(1, len(predictions))
    size_bonus = clamp01((len(predictions) - 1) / 4.0) * 0.08
    return clamp01(0.72 * pair_avg + 0.20 * conf_avg + size_bonus)


def composition_prompt(candidate_groups: Sequence[Dict[str, Any]]) -> str:
    schema = {
        "composite_decisions": [
            {
                "group_id": "group id from input",
                "is_composite": True,
                "relationship": OPERATIONAL_RELATIONSHIP,
                "composite_type": "short descriptive type; no real names or places",
                "confidence": 0.0,
                "rationale": "reason using only anonymized relative features",
            }
        ]
    }
    return (
        "You are the composition stage of an incident detection system. Low-level incidents are already detected. "
        "Your task is to decide whether each candidate set of incidents forms a larger operational complex. "
        "Use only relative local coordinates, relative times/gaps, incident types, evidence/effect categories, "
        "coverage overlap, and symbolic compatibility scores. Do not infer or output real places, absolute dates, "
        "landmarks, incident names, agencies, report IDs, URLs, or sensor IDs.\n\n"
        "Use the FEMA/ICS-style meaning of an incident complex: two or more distinct individual incidents in the "
        "same general operating area may be grouped under one operational complex when doing so would improve "
        "coordination, consolidate resources, or simplify management. Do NOT require coverage-cell overlap. For "
        "distributed events such as same-type protests, demonstrations, wildfire starts, road disruptions, or related "
        "public-safety incidents, separate local clusters can still form one operational complex when they are close in "
        "relative time and within a city/metro-scale distance. Treat lack of coverage overlap as evidence of distinct "
        "child incidents, not by itself evidence against a high-level complex. Reject only when the children are too "
        "far apart in relative space/time, have unrelated types/effects, or appear to be duplicate detections of one "
        "local incident rather than distinct incidents worth managing together.\n\n"
        "Each candidate group may include operational_complex_features. If fema_style_complex_prior is true, strongly "
        "prefer accepting the group unless another feature clearly contradicts operational relatedness. "
        "Return only valid JSON with this schema:\n"
        + json.dumps(schema, ensure_ascii=False, indent=2)
        + "\n\nCandidate groups:\n"
        + json.dumps(list(candidate_groups), ensure_ascii=False, indent=2)
    )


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
# Tracker
# ---------------------------------------------------------------------------


class IncidentCompositionTracker:
    """Maintains operational-complex composites over incident predictions."""

    def __init__(
        self,
        *,
        grid_config: Optional[Any] = None,
        llm: Optional[Any] = None,
        model_backend: str = "heuristic",
        model_name: str = "heuristic",
        min_prediction_confidence: float = 0.18,
        min_pair_score: float = 0.42,
        min_composite_score: float = 0.56,
        heuristic_auto_score: float = 0.72,
        spatial_scale_km: float = 25.0,
        operational_area_scale_km: float = 50.0,
        max_candidate_groups: int = 8,
        max_group_size: int = 12,
        max_composites: int = 20,
        max_cells_per_composite: int = 180,
    ) -> None:
        self.grid_config = grid_config
        self.llm = llm
        self.model_backend = model_backend
        self.model_name = model_name
        self.min_prediction_confidence = float(min_prediction_confidence)
        self.min_pair_score = float(min_pair_score)
        self.min_composite_score = float(min_composite_score)
        self.heuristic_auto_score = float(heuristic_auto_score)
        self.spatial_scale_km = float(spatial_scale_km)
        self.operational_area_scale_km = float(operational_area_scale_km)
        self.max_candidate_groups = int(max_candidate_groups)
        self.max_group_size = int(max_group_size)
        self.max_composites = int(max_composites)
        self.max_cells_per_composite = int(max_cells_per_composite)
        self.atomic_predictions: Dict[str, Dict[str, Any]] = {}
        self.composites: Dict[str, CompositeIncident] = {}
        self.edges: Dict[str, CompositionEdge] = {}
        self.last_candidate_groups: List[Dict[str, Any]] = []
        self.last_llm_payload: Dict[str, Any] = {}
        self.last_update_summary: Dict[str, Any] = {}
        self.update_index = 0

    def reset(self) -> None:
        self.atomic_predictions.clear()
        self.composites.clear()
        self.edges.clear()
        self.last_candidate_groups = []
        self.last_llm_payload = {}
        self.last_update_summary = {}
        self.update_index = 0

    def _eligible_predictions(self, predictions: Sequence[Any]) -> List[Any]:
        result: List[Any] = []
        seen: Set[str] = set()
        for p in predictions:
            pid = prediction_id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if prediction_state(p) in {"rejected"}:
                continue
            if prediction_confidence(p) < self.min_prediction_confidence:
                continue
            if prediction_level(p) == "composite":
                continue
            result.append(p)
        return result

    def _build_pair_map(self, predictions: Sequence[Any]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        pair_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for idx, a in enumerate(predictions):
            for b in predictions[idx + 1 :]:
                feat = pair_features(a, b, spatial_scale_km=self.spatial_scale_km)
                key = tuple(sorted([prediction_id(a), prediction_id(b)]))
                pair_map[key] = feat
        return pair_map

    def _candidate_components(
        self,
        predictions: Sequence[Any],
        pair_map: Dict[Tuple[str, str], Dict[str, Any]],
    ) -> List[List[Any]]:
        by_id = {prediction_id(p): p for p in predictions}
        adjacency: Dict[str, Set[str]] = {pid: set() for pid in by_id}
        for (a, b), feat in pair_map.items():
            if safe_float(feat.get("symbolic_pair_score"), 0.0) >= self.min_pair_score:
                adjacency.setdefault(a, set()).add(b)
                adjacency.setdefault(b, set()).add(a)

        components: List[List[Any]] = []
        visited: Set[str] = set()
        for pid in sorted(by_id):
            if pid in visited:
                continue
            stack = [pid]
            comp: List[str] = []
            visited.add(pid)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in sorted(adjacency.get(cur, set())):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            if len(comp) >= 2:
                members = [by_id[x] for x in comp if x in by_id]
                members.sort(key=lambda p: prediction_confidence(p), reverse=True)
                components.append(members[: self.max_group_size])

        # Add a broad all-same-type candidate group when many predictions are present
        # but the graph fragments. This lets the LLM identify loose operational
        # complexes without exposing absolute place/time data.
        by_type: Dict[str, List[Any]] = {}
        for p in predictions:
            by_type.setdefault(prediction_type(p).lower(), []).append(p)
        for group in by_type.values():
            if len(group) >= 3:
                group = sorted(group, key=lambda p: prediction_confidence(p), reverse=True)[: self.max_group_size]
                ids = {prediction_id(p) for p in group}
                if not any(ids == {prediction_id(x) for x in c} for c in components):
                    components.append(group)

        components.sort(key=lambda group: group_symbolic_score(group, pair_map), reverse=True)
        return components[: self.max_candidate_groups]

    @staticmethod
    def _number_values_from_pairs(pair_summaries: Sequence[Dict[str, Any]], key: str) -> List[float]:
        values: List[float] = []
        for item in pair_summaries:
            if not isinstance(item, dict) or item.get(key) is None:
                continue
            try:
                values.append(float(item.get(key)))
            except (TypeError, ValueError):
                continue
        return values

    def _operational_complex_features(
        self,
        group: Sequence[Any],
        *,
        pair_summaries: Sequence[Dict[str, Any]],
        evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return FEMA/ICS-style operational-complex features for one group.

        These features intentionally use only relative distances, relative times,
        incident types, and states.  They tell the LLM that a high-level complex
        may connect distinct child incidents across a metro/city operating area,
        even when their propagated coverage cells do not overlap.
        """
        type_counts = evidence.get("incident_type_counts") if isinstance(evidence.get("incident_type_counts"), dict) else {}
        state_counts = evidence.get("states") if isinstance(evidence.get("states"), dict) else {}
        child_count = len(group)
        active_or_later = bool(state_counts) and not any(
            str(state).lower() == "hypothesized"
            for state, count in state_counts.items()
            if safe_float(count, 0.0) > 0
        )
        same_type = len([k for k, v in type_counts.items() if safe_float(v, 0.0) > 0]) == 1

        distances = self._number_values_from_pairs(pair_summaries, "centroid_distance_km")
        gaps_h = self._number_values_from_pairs(pair_summaries, "temporal_gap_hours")
        overlaps = self._number_values_from_pairs(pair_summaries, "coverage_cell_jaccard")
        pair_scores = self._number_values_from_pairs(pair_summaries, "symbolic_pair_score")
        temporal_scores = self._number_values_from_pairs(pair_summaries, "temporal_compatibility")
        type_scores = self._number_values_from_pairs(pair_summaries, "type_compatibility")

        max_distance_km = max(distances) if distances else None
        min_distance_km = min(distances) if distances else None
        mean_distance_km = sum(distances) / len(distances) if distances else None
        max_gap_h = max(gaps_h) if gaps_h else None
        min_gap_h = min(gaps_h) if gaps_h else None
        max_overlap = max(overlaps) if overlaps else None
        min_overlap = min(overlaps) if overlaps else None
        max_pair_score = max(pair_scores) if pair_scores else None
        min_pair_score = min(pair_scores) if pair_scores else None
        min_temporal_score = min(temporal_scores) if temporal_scores else None
        min_type_score = min(type_scores) if type_scores else (1.0 if same_type else 0.0)

        city_scale_compatible = (
            max_distance_km is None
            or max_distance_km <= self.operational_area_scale_km
        )
        tightly_local_duplicate_like = (
            max_distance_km is not None
            and max_distance_km <= 1.0
            and max_overlap is not None
            and max_overlap >= 0.35
        )
        distributed_multi_site = (
            max_distance_km is not None
            and max_distance_km >= 1.0
            and (max_overlap is None or max_overlap < 0.25)
        )
        temporally_close = (
            max_gap_h is None
            or max_gap_h <= 24.0
            or (min_temporal_score is not None and min_temporal_score >= 0.78)
        )
        recurring_or_campaign_like = (
            max_gap_h is not None
            and 21.0 <= (max_gap_h / 24.0) <= 45.0
        )
        fema_style_complex_prior = (
            child_count >= 2
            and active_or_later
            and city_scale_compatible
            and (temporally_close or recurring_or_campaign_like)
            and (same_type or min_type_score >= 0.6)
            and not tightly_local_duplicate_like
        )

        rationale_parts = []
        if fema_style_complex_prior:
            rationale_parts.append(
                "active-or-later children are type-compatible, time-compatible, and within a city/metro operating radius"
            )
            if distributed_multi_site:
                rationale_parts.append(
                    "low coverage overlap appears to mean distinct local incidents, not evidence against a parent complex"
                )
        else:
            if tightly_local_duplicate_like:
                rationale_parts.append("children look like duplicate detections of one local incident")
            if not city_scale_compatible:
                rationale_parts.append("children exceed the configured operational area radius")
            if not (temporally_close or recurring_or_campaign_like):
                rationale_parts.append("children are not close enough in relative time or recurring cadence")
            if not (same_type or min_type_score >= 0.6):
                rationale_parts.append("children are not type-compatible")

        return {
            "definition": "FEMA/ICS-style incident complex: distinct child incidents in the same general operating area that could be managed together for efficiency/resource coordination.",
            "child_count": child_count,
            "same_type": same_type,
            "active_or_later": active_or_later,
            "city_scale_compatible": city_scale_compatible,
            "operational_area_scale_km": round(self.operational_area_scale_km, 6),
            "temporally_close": temporally_close,
            "recurring_or_campaign_like": recurring_or_campaign_like,
            "distributed_multi_site": distributed_multi_site,
            "tightly_local_duplicate_like": tightly_local_duplicate_like,
            "fema_style_complex_prior": fema_style_complex_prior,
            "distance_km": {
                "min": round(min_distance_km, 6) if min_distance_km is not None else None,
                "max": round(max_distance_km, 6) if max_distance_km is not None else None,
                "mean": round(mean_distance_km, 6) if mean_distance_km is not None else None,
            },
            "temporal_gap_hours": {
                "min": round(min_gap_h, 6) if min_gap_h is not None else None,
                "max": round(max_gap_h, 6) if max_gap_h is not None else None,
            },
            "coverage_overlap_jaccard": {
                "min": round(min_overlap, 6) if min_overlap is not None else None,
                "max": round(max_overlap, 6) if max_overlap is not None else None,
            },
            "pair_score": {
                "min": round(min_pair_score, 6) if min_pair_score is not None else None,
                "max": round(max_pair_score, 6) if max_pair_score is not None else None,
            },
            "min_type_compatibility": round(min_type_score, 6) if min_type_score is not None else None,
            "reasoning_hint": "; ".join(rationale_parts) or "no strong symbolic prior either way",
        }

    def _anonymized_group_summary(self, group: Sequence[Any], pair_map: Dict[Tuple[str, str], Dict[str, Any]], group_id: str) -> Dict[str, Any]:
        origin = _weighted_origin(group)
        t0 = _time_origin(group)
        child_summaries = [anonymized_prediction_summary(p, origin=origin, t0=t0) for p in group]
        pair_summaries = []
        ids = [prediction_id(p) for p in group]
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                key = tuple(sorted([a, b]))
                if key in pair_map:
                    feat = dict(pair_map[key])
                    pair_summaries.append(feat)
        pair_summaries.sort(key=lambda x: safe_float(x.get("symbolic_pair_score"), 0.0), reverse=True)
        temporal = summarize_temporal(group)
        evidence = summarize_evidence(group)
        operational_features = self._operational_complex_features(
            group,
            pair_summaries=pair_summaries,
            evidence=evidence,
        )
        return {
            "group_id": group_id,
            "symbolic_group_score": round(group_symbolic_score(group, pair_map), 6),
            "child_count": len(group),
            "children": child_summaries,
            "pair_features_top": pair_summaries[: min(20, len(pair_summaries))],
            "temporal_summary_relative": {
                "gap_days": temporal.get("gap_days"),
                "gap_days_summary": temporal.get("gap_days_summary"),
            },
            "evidence_summary": evidence,
            "operational_complex_features": operational_features,
        }

    def _call_llm(self, candidate_groups: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        if self.model_backend != "langchain" or self.llm is None or not candidate_groups:
            self.last_llm_payload = {}
            return {}
        try:
            payload = invoke_llm_json(self.llm, composition_prompt(candidate_groups))
        except Exception as exc:
            log(f"Incident composition LLM call failed; falling back to heuristic: {exc}")
            self.last_llm_payload = {}
            return {}
        self.last_llm_payload = payload
        decisions = payload.get("composite_decisions", [])
        if not isinstance(decisions, list):
            return {}
        return {
            str(item.get("group_id")): item
            for item in decisions
            if isinstance(item, dict) and item.get("group_id")
        }

    def _policy_operational_complex_decision(
        self,
        group_summary: Dict[str, Any],
        *,
        base_decision: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        features = group_summary.get("operational_complex_features")
        if not isinstance(features, dict) or not features.get("fema_style_complex_prior"):
            return None
        score = safe_float(group_summary.get("symbolic_group_score"), 0.0)
        pair_score = features.get("pair_score") if isinstance(features.get("pair_score"), dict) else {}
        best_pair_score = safe_float(pair_score.get("max"), 0.0)
        confidence = clamp01(max(score, best_pair_score, self.min_composite_score + 0.10))
        decision = {
            "group_id": group_summary.get("group_id"),
            "is_composite": True,
            "relationship": OPERATIONAL_RELATIONSHIP,
            "composite_type": "same-area operational incident complex",
            "confidence": confidence,
            "rationale": (
                "Accepted by FEMA/ICS-style operational-complex policy: the children are distinct active-or-later "
                "low-level incidents that are type/time compatible and within a city/metro operating radius. "
                "Coverage overlap is not required; low overlap is interpreted as separate local child incidents that "
                "may still be managed together. "
                f"features={features}"
            ),
            "operational_complex_features": features,
        }
        if base_decision:
            decision["overrode_decision"] = base_decision
        return decision

    def _default_decision(self, group_summary: Dict[str, Any]) -> Dict[str, Any]:
        policy_decision = self._policy_operational_complex_decision(group_summary)
        if policy_decision is not None:
            return policy_decision

        score = safe_float(group_summary.get("symbolic_group_score"), 0.0)
        features = group_summary.get("operational_complex_features") if isinstance(group_summary.get("operational_complex_features"), dict) else {}
        return {
            "group_id": group_summary.get("group_id"),
            "is_composite": score >= self.heuristic_auto_score,
            "relationship": OPERATIONAL_RELATIONSHIP,
            "composite_type": "operational incident complex",
            "confidence": score,
            "rationale": (
                "Heuristic fallback based on symbolic compatibility and operational-complex features; enable "
                "INCIDENT_COMPOSITION_BACKEND='langchain' for LLM composition decisions. "
                f"score={score:.3f}, required_auto_score={self.heuristic_auto_score:.3f}, "
                f"operational_features={features}"
            ),
        }

    def _build_composite(
        self,
        group: Sequence[Any],
        *,
        decision: Dict[str, Any],
        pair_map: Dict[Tuple[str, str], Dict[str, Any]],
        group_summary: Dict[str, Any],
    ) -> CompositeIncident:
        ids = sorted(prediction_id(p) for p in group)
        composite_id = stable_id("composite", ids)
        confidence = clamp01(safe_float(decision.get("confidence"), group_symbolic_score(group, pair_map)))
        state = "active" if any(prediction_state(p) == "active" for p in group) else "hypothesized"
        if state not in COMPOSITE_STATES:
            state = "hypothesized"
        interval = group_interval(group)
        spatial = summarize_spatial(group, max_cells=self.max_cells_per_composite)
        temporal = summarize_temporal(group)
        evidence = summarize_evidence(group)
        composite_type = str(decision.get("composite_type") or "operational incident complex").strip() or "operational incident complex"
        return CompositeIncident(
            composite_id=composite_id,
            composite_type=composite_type,
            state=state,
            confidence=confidence,
            child_prediction_ids=ids,
            active_interval=interval,
            spatial_summary=spatial,
            temporal_summary=temporal,
            evidence_summary=evidence,
            composition={
                "mode": OPERATIONAL_RELATIONSHIP,
                "relationship": str(decision.get("relationship") or OPERATIONAL_RELATIONSHIP),
                "symbolic_group_score": group_summary.get("symbolic_group_score"),
                "group_id": group_summary.get("group_id"),
                "child_count": len(ids),
                "operational_complex_features": group_summary.get("operational_complex_features"),
            },
            rationale=str(decision.get("rationale") or "Composite accepted."),
            llm_assessment=decision,
            updated_at=iso_z(now_utc()),
        )

    def _build_edges(
        self,
        composite: CompositeIncident,
        group: Sequence[Any],
        *,
        decision: Dict[str, Any],
        pair_map: Dict[Tuple[str, str], Dict[str, Any]],
    ) -> List[CompositionEdge]:
        edges: List[CompositionEdge] = []
        child_ids = [prediction_id(p) for p in group]
        for child_id in child_ids:
            related_pair_features = []
            for other_id in child_ids:
                if other_id == child_id:
                    continue
                feat = pair_map.get(tuple(sorted([child_id, other_id])))
                if feat is not None:
                    related_pair_features.append(feat)
            edge_id = stable_id("composition_edge", [composite.composite_id, child_id])
            edges.append(
                CompositionEdge(
                    edge_id=edge_id,
                    parent_composite_id=composite.composite_id,
                    child_prediction_id=child_id,
                    relationship=str(decision.get("relationship") or OPERATIONAL_RELATIONSHIP),
                    confidence=composite.confidence,
                    features={"pair_features_with_siblings": related_pair_features},
                    rationale=str(decision.get("rationale") or composite.rationale),
                    llm_assessment=decision,
                    updated_at=composite.updated_at,
                )
            )
        return edges

    def update(
        self,
        predictions: Sequence[Any],
        *,
        observation_output: Optional[Dict[str, Any]] = None,
    ) -> List[CompositeIncident]:
        self.update_index += 1
        eligible = self._eligible_predictions(predictions)
        self.atomic_predictions = {prediction_id(p): prediction_to_dict(p) for p in eligible}
        pair_map = self._build_pair_map(eligible)
        groups = self._candidate_components(eligible, pair_map)

        group_summaries: List[Dict[str, Any]] = []
        group_by_id: Dict[str, List[Any]] = {}
        for idx, group in enumerate(groups):
            group_id = f"group_{idx:03d}"
            group_by_id[group_id] = list(group)
            group_summaries.append(self._anonymized_group_summary(group, pair_map, group_id))
        self.last_candidate_groups = group_summaries

        llm_decisions = self._call_llm(group_summaries)
        accepted: Dict[str, CompositeIncident] = {}
        accepted_edges: Dict[str, CompositionEdge] = {}
        rejected_groups: List[Dict[str, Any]] = []

        for summary in group_summaries:
            group_id = str(summary.get("group_id"))
            group = group_by_id.get(group_id, [])
            if not group:
                continue
            decision = dict(llm_decisions.get(group_id, {}))
            if not decision:
                decision = self._default_decision(summary)
            else:
                # If the LLM rejects solely because separated child incidents do
                # not overlap, allow the symbolic FEMA/ICS-style policy to
                # override when the anonymized features strongly indicate a
                # same-area operational complex.
                is_llm_composite = decision.get("is_composite", False)
                if is_llm_composite is False or str(is_llm_composite).strip().lower() in {"false", "no", "0", "reject", "not_composite"}:
                    policy_decision = self._policy_operational_complex_decision(summary, base_decision=decision)
                    if policy_decision is not None:
                        decision = policy_decision
            is_composite = decision.get("is_composite", False)
            if is_composite is False or str(is_composite).strip().lower() in {"false", "no", "0", "reject", "not_composite"}:
                rejected_groups.append({
                    "group_id": group_id,
                    "decision": decision,
                    "symbolic_group_score": summary.get("symbolic_group_score"),
                    "operational_complex_features": summary.get("operational_complex_features"),
                })
                continue
            confidence = clamp01(safe_float(decision.get("confidence"), summary.get("symbolic_group_score", 0.0)))
            if confidence < self.min_composite_score:
                rejected_groups.append({"group_id": group_id, "decision": decision, "reason": "below_min_composite_score"})
                continue
            composite = self._build_composite(group, decision=decision, pair_map=pair_map, group_summary=summary)
            accepted[composite.composite_id] = composite
            for edge in self._build_edges(composite, group, decision=decision, pair_map=pair_map):
                accepted_edges[edge.edge_id] = edge

        composites = sorted(accepted.values(), key=lambda c: (c.confidence, len(c.child_prediction_ids)), reverse=True)[: self.max_composites]
        keep_ids = {c.composite_id for c in composites}
        self.composites = {c.composite_id: c for c in composites}
        self.edges = {eid: edge for eid, edge in accepted_edges.items() if edge.parent_composite_id in keep_ids}
        self.last_update_summary = {
            "schema_version": COMPOSITION_SCHEMA_VERSION,
            "update_index": self.update_index,
            "num_input_predictions": len(predictions),
            "num_eligible_predictions": len(eligible),
            "num_candidate_groups": len(group_summaries),
            "num_composites": len(self.composites),
            "num_edges": len(self.edges),
            "rejected_groups": rejected_groups,
            "last_observation_report_id": (observation_output or {}).get("report_id") if isinstance(observation_output, dict) else None,
            "last_observation_time": (observation_output or {}).get("report_date") if isinstance(observation_output, dict) else None,
        }
        return list(self.composites.values())

    def visible_composites(self) -> List[CompositeIncident]:
        return [
            c
            for c in sorted(self.composites.values(), key=lambda x: (x.confidence, len(x.child_prediction_ids)), reverse=True)
            if c.state in {"hypothesized", "active"} and c.confidence >= self.min_composite_score
        ]

    def save_state(self, path: str | Path) -> Path:
        payload = {
            "schema_version": COMPOSITION_SCHEMA_VERSION,
            "update_index": self.update_index,
            "num_atomic_predictions": len(self.atomic_predictions),
            "num_composites": len(self.composites),
            "num_edges": len(self.edges),
            "atomic_predictions": list(self.atomic_predictions.values()),
            "composite_incidents": [c.to_dict() for c in sorted(self.composites.values(), key=lambda c: c.confidence, reverse=True)],
            "composition_edges": [e.to_dict() for e in sorted(self.edges.values(), key=lambda e: (e.parent_composite_id, e.child_prediction_id))],
            "last_candidate_groups": self.last_candidate_groups,
            "last_llm_payload": self.last_llm_payload,
            "last_update_summary": self.last_update_summary,
            "model": {"backend": self.model_backend, "name": self.model_name},
        }
        return write_json(path, payload, overwrite=True)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _palette_color(composite_id: str) -> str:
    try:
        value = uuid.UUID(str(composite_id)).int
    except Exception:
        value = sum(ord(ch) for ch in str(composite_id))
    return COMPOSITE_PALETTE[value % len(COMPOSITE_PALETTE)]


def composite_display_intensity(composite: CompositeIncident) -> int:
    base = 75 if composite.state == "active" else 58
    child_bonus = min(16, 3 * max(0, len(composite.child_prediction_ids) - 2))
    return max(15, min(100, int(round(base + 18 * clamp01(composite.confidence) + child_bonus))))


def composite_grid_points(
    composites: Sequence[CompositeIncident],
    *,
    max_cells_per_composite: int = 120,
) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []
    for composite in composites:
        cells = (composite.spatial_summary or {}).get("cells", [])
        if not isinstance(cells, list):
            cells = []
        cells = [c for c in cells if isinstance(c, dict)][:max_cells_per_composite]
        color = _palette_color(composite.composite_id)
        child_ids = composite.child_prediction_ids
        for idx, cell in enumerate(cells):
            try:
                i = int(cell.get("i"))
                j = int(cell.get("j"))
            except (TypeError, ValueError):
                continue
            coverage = clamp01(safe_float(cell.get("coverage_normalized", cell.get("coverage")), 1.0 if idx == 0 else 0.5))
            intensity = int(round(composite_display_intensity(composite) * max(0.3, coverage)))
            text = (
                f"incident composite: {composite.composite_type}\n"
                f"state={composite.state}\n"
                f"confidence={composite.confidence:.3f}\n"
                f"children={len(child_ids)}\n"
                f"child_ids={', '.join(cid[:8] for cid in child_ids)}\n"
                f"start={(composite.active_interval or {}).get('start')}\n"
                f"composite={composite.composite_id[:8]}"
            )
            points.append(
                {
                    "i": i,
                    "j": j,
                    "color_intensity": max(1, min(100, intensity)),
                    "color": color,
                    "text": text,
                    "data": composite.to_dict(),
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


def highlight_incident_compositions(
    grid_server: Optional[Any],
    composites: Sequence[CompositeIncident],
    *,
    layer_name: str = DEFAULT_COMPOSITION_LAYER,
    cell_km: float = 0.25,
    visible: bool = False,
    max_cells_per_composite: int = 120,
) -> Optional[Dict[str, Any]]:
    if grid_server is None:
        return None
    points = composite_grid_points(composites, max_cells_per_composite=max_cells_per_composite)
    payload = {
        "layer_name": layer_name,
        "cell_km": float(cell_km),
        "data": points,
        "visible": bool(visible),
    }
    if hasattr(grid_server, "replace_layer_points"):
        return grid_server.replace_layer_points(payload)  # type: ignore[attr-defined]
    try:
        return _post_grid_json(grid_server, "POST", "/highlight_batch_replace", payload)
    except Exception as replace_exc:
        try:
            _post_grid_json(grid_server, "POST", "/grid/clear_layer", {"layer_name": layer_name, "visible": bool(visible)})
            if not points:
                return {"status": "ok", "mode": "clear_fallback", "layer_name": layer_name, "num_cells": 0}
            return _post_grid_json(grid_server, "POST", "/highlight_batch_direct", payload)
        except Exception:
            raise replace_exc


# ---------------------------------------------------------------------------
# Batch entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    predictions_path = Path("detection/incidents/incident_predictions.json")
    output_path = Path("detection/incidents/incident_compositions.json")
    payload = read_json(predictions_path)
    predictions = payload.get("predictions", []) if isinstance(payload.get("predictions"), list) else []
    tracker = IncidentCompositionTracker(model_backend="heuristic")
    composites = tracker.update(predictions)
    tracker.save_state(output_path)
    log(f"Composed {len(composites)} operational complex(es).")
    log(f"Saved incident compositions to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
