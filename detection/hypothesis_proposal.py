#!/usr/bin/env python3
"""Propose source-hypothesis particles from observation-model outputs.

This module consumes one output object from `observation_model.py` and proposes
many source hypotheses / particles for a particle-filter-style incident detector.

A particle represents

    h_j = (c_j, s_j, tau_j, theta_j, M_j, w_j)

where:
  - c_j is the incident type.
  - s_j is a source grid cell represented by its center lat/lon.
  - tau_j is a start time rounded to the hour.
  - theta_j are propagation parameters bound to that source cell/time.
  - M_j is the set of effect-specific propagation models for c_j.
  - w_j is the proposal weight.

The module also ensures a reusable incident-type propagation template exists
under `detection/prop_models/`. For example, all future wildfire hypotheses reuse

    detection/prop_models/wildfire_propagation_model.json

rather than regenerating a new propagation model for every observation.

For easier development, edit settings directly inside main().
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import sys
import uuid
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

Level = str

LEVEL_TO_SCORE: Dict[str, float] = {
    "low": 0.2,
    "medium": 0.6,
    "high": 1.0,
}

EARTH_KM_PER_DEG_LAT = 111.0
RUNTIME_BINDING_KEYS = {"source_latitude", "source_longitude", "start_time"}

EFFECT_IMPLIED_INCIDENT_PROPOSAL_PRIORS: Dict[str, List[Tuple[str, float, str]]] = {
    "possible_smoke_or_haze": [
        ("wildfire", 0.60, "effect-only smoke/haze prior"),
        ("urban fire", 0.55, "effect-only smoke/haze prior"),
        ("fire", 0.55, "effect-only smoke/haze prior"),
        ("hazardous material release", 0.35, "effect-only airborne hazard prior"),
    ],
    "visible_flames_or_fire": [
        ("urban fire", 0.85, "effect-only flame/fire prior"),
        ("fire", 0.85, "effect-only flame/fire prior"),
        ("wildfire", 0.65, "effect-only flame/fire prior"),
    ],
    "standing_or_flowing_water": [("flood", 0.85, "effect-only water/flood prior")],
    "stopped_or_slow_traffic": [
        ("road closure", 0.60, "effect-only traffic disruption prior"),
        ("road vehicle accident", 0.55, "effect-only traffic disruption prior"),
        ("severe storm damage", 0.35, "effect-only traffic disruption prior"),
    ],
    "high_vehicle_density": [
        ("road closure", 0.55, "effect-only vehicle-density prior"),
        ("road vehicle accident", 0.45, "effect-only vehicle-density prior"),
    ],
    "road_blockage_or_barricade": [
        ("road closure", 0.80, "effect-only blockage/barricade prior"),
        ("road vehicle accident", 0.55, "effect-only blockage/barricade prior"),
        ("civil protest", 0.35, "effect-only blockage/barricade prior"),
        ("demonstration", 0.35, "effect-only blockage/barricade prior"),
    ],
    "high_pedestrian_density": [
        ("civil protest", 0.55, "effect-only pedestrian-density prior"),
        ("demonstration", 0.55, "effect-only pedestrian-density prior"),
    ],
    "visible_damage_or_debris": [
        ("road vehicle accident", 0.55, "effect-only damage/debris prior"),
        ("earthquake damage", 0.55, "effect-only damage/debris prior"),
        ("severe storm damage", 0.55, "effect-only damage/debris prior"),
        ("terrorist attack", 0.35, "effect-only damage/debris prior"),
    ],
    "emergency_vehicle_presence": [
        ("urban fire", 0.30, "weak effect-only emergency-response prior"),
        ("road vehicle accident", 0.30, "weak effect-only emergency-response prior"),
        ("active shooter situation", 0.30, "weak effect-only emergency-response prior"),
    ],
}


def effect_implied_possible_incidents(
    observation_output: Dict[str, Any],
    allowed_incidents: Sequence[str],
) -> List[Dict[str, Any]]:
    """Infer weak incident candidates when a sensor emits effects only.

    This lets non-weather physical sensors such as air-quality and traffic birth
    source hypotheses even when they do not contain an explicit incident label.
    Weather remains support-only because proposal checks support-only sources
    before this function is used.
    """
    allowed = set(allowed_incidents)
    by_name: Dict[str, Dict[str, Any]] = {}
    for effect_item in observation_output.get("observed_effects") or []:
        if not isinstance(effect_item, dict):
            continue
        effect_name = str(effect_item.get("name") or "")
        effect_score = item_score(effect_item, default=0.6)
        for incident_name, prior_score, reason in EFFECT_IMPLIED_INCIDENT_PROPOSAL_PRIORS.get(effect_name, []):
            if incident_name not in allowed:
                continue
            score = max(0.05, min(0.75, float(prior_score) * max(0.2, effect_score)))
            level = "high" if score >= 0.85 else "medium" if score >= 0.4 else "low"
            candidate = {
                "name": incident_name,
                "score": score,
                "level": level,
                "evidence": f"{reason}; derived from observed effect {effect_name}",
                "proposal_source": "effect_implied_incident_prior",
                "source_effect": effect_name,
                "source_effect_score": effect_score,
            }
            old = by_name.get(incident_name)
            if old is None or float(candidate["score"]) > float(old.get("score", 0.0)):
                by_name[incident_name] = candidate
    result = list(by_name.values())
    result.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return result

_DETECTION_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE_CONSTRAINT_MODEL_DIR = _DETECTION_DIR / "source_constraint_models"
DEFAULT_SOURCE_CONSTRAINT_LAYER_SCHEMA_PATH = _DETECTION_DIR / "layer_schema.json"

# Some sources are useful evidence for evaluating/maintaining existing
# hypotheses but should not create new source hypotheses on their own. Weather
# is the canonical example: dry/windy conditions can support a wildfire
# hypothesis, but they are not an incident observation by themselves.
DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES = ("weather",)
DEFAULT_STATIC_CONTEXT_LAYERS = ("population", "elevation_meters", "buildings", "roads")

# Static map context is expensive to fetch and scan.  Treat these layers as
# immutable during one full_pipeline run and cache both the raw server snapshot
# and a cell_id -> layer-data index.
_STATIC_CONTEXT_INDEX_CACHE: Dict[int, Tuple[Dict[str, Dict[str, Any]], set[str]]] = {}



# ---------------------------------------------------------------------------
# Logging / IO helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)



def slugify(value: Any, *, max_len: int = 90) -> str:
    text = str(value or "unknown").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return (text or "unknown")[:max_len]



def load_vocabulary(path: str | Path) -> List[str]:
    path = Path(path)
    labels: List[str] = []
    with path.open("r", encoding="utf-8") as infile:
        for line in infile:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                labels.append(stripped)
    return labels



def read_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as infile:
        value = json.load(infile)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value



def write_json(path: str | Path, value: Dict[str, Any], *, overwrite: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    with path.open("w", encoding="utf-8") as outfile:
        json.dump(value, outfile, ensure_ascii=False, indent=2, sort_keys=True)
        outfile.write("\n")
    return path



def iter_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as infile:
        for line_number, line in enumerate(infile, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object in {path} line {line_number}")
            yield value



def append_jsonl(path: str | Path, values: Iterable[Dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as outfile:
        for value in values:
            outfile.write(json.dumps(value, ensure_ascii=False) + "\n")
            count += 1
    return count


# ---------------------------------------------------------------------------
# Time / score helpers
# ---------------------------------------------------------------------------


def parse_datetime(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)



def floor_to_hour(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)



def iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")



def level_to_score(level: Any, *, default: float = 0.6) -> float:
    return LEVEL_TO_SCORE.get(str(level or "").strip().lower(), default)



def item_score(item: Dict[str, Any], *, default: float = 0.6) -> float:
    if not isinstance(item, dict):
        return default
    raw_score = item.get("score")
    try:
        if raw_score is not None:
            return max(0.0, min(1.0, float(raw_score)))
    except (TypeError, ValueError):
        pass
    return level_to_score(item.get("level"), default=default)


def normalized_sensor_type(value: Any) -> str:
    """Normalize report sensor/source names for policy checks."""
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def is_support_only_proposal_source(
    observation_output: Dict[str, Any],
    support_only_sensor_types: Sequence[str] = DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES,
) -> bool:
    """Return True when this observation should only update existing particles.

    Support-only sources can influence hypothesis_evaluation, but they cannot
    seed new particles in hypothesis_proposal. This prevents contextual signals
    like weather from creating incidents without a concrete observed effect/source.
    """
    configured = {normalized_sensor_type(v) for v in support_only_sensor_types}
    sensor_type = normalized_sensor_type(observation_output.get("sensor_type"))
    modality = normalized_sensor_type((observation_output.get("metadata") or {}).get("modality"))
    return sensor_type in configured or modality in configured


# ---------------------------------------------------------------------------
# Grid representation and source-cell proposal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridConfig:
    """Grid geometry compatible with the existing FastAPI visualization server."""

    lat_min: float
    lon_min: float
    lat_max: float
    lon_max: float
    cell_km: float

    @property
    def lat_mid(self) -> float:
        return (self.lat_min + self.lat_max) / 2.0

    @property
    def lat_deg(self) -> float:
        return self.cell_km / EARTH_KM_PER_DEG_LAT

    @property
    def lon_deg(self) -> float:
        return self.cell_km / (EARTH_KM_PER_DEG_LAT * math.cos(math.radians(self.lat_mid)))

    @property
    def shape(self) -> Tuple[int, int]:
        n_i = max(1, math.ceil((self.lat_max - self.lat_min) / self.lat_deg))
        n_j = max(1, math.ceil((self.lon_max - self.lon_min) / self.lon_deg))
        return n_i, n_j

    @classmethod
    def from_json(cls, path: str | Path) -> "GridConfig":
        config = read_json(path)
        return cls(
            lat_min=float(config["lat_min"]),
            lon_min=float(config["lon_min"]),
            lat_max=float(config["lat_max"]),
            lon_max=float(config["lon_max"]),
            cell_km=float(config["cell_km"]),
        )

    @classmethod
    def around_point(
        cls,
        lat: float,
        lon: float,
        *,
        radius_km: float = 30.0,
        cell_km: float = 1.0,
    ) -> "GridConfig":
        lat_delta = radius_km / EARTH_KM_PER_DEG_LAT
        lon_delta = radius_km / (EARTH_KM_PER_DEG_LAT * math.cos(math.radians(lat)))
        return cls(
            lat_min=lat - lat_delta,
            lat_max=lat + lat_delta,
            lon_min=lon - lon_delta,
            lon_max=lon + lon_delta,
            cell_km=cell_km,
        )

    def contains(self, lat: float, lon: float) -> bool:
        return self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max

    def latlon_to_index(self, lat: float, lon: float, *, clamp: bool = True) -> Tuple[int, int]:
        i = int((lat - self.lat_min) / self.lat_deg)
        j = int((lon - self.lon_min) / self.lon_deg)
        if clamp:
            n_i, n_j = self.shape
            i = max(0, min(n_i - 1, i))
            j = max(0, min(n_j - 1, j))
        return i, j

    def cell_center_latlon(self, i: int, j: int) -> Tuple[float, float]:
        center_lat = self.lat_min + (i + 0.5) * self.lat_deg
        center_lon = self.lon_min + (j + 0.5) * self.lon_deg
        return center_lat, center_lon

    def cells_within_radius(
        self,
        lat: float,
        lon: float,
        radius_km: float,
        *,
        max_cells: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Return grid cells whose centers fall within radius_km of lat/lon.

        Important: this intentionally does *not* clamp an out-of-bounds
        observation to the nearest grid edge. Instead it computes the raw
        reverse-support bounding box and intersects that box with the grid.
        This prevents many out-of-grid observations from collapsing into an
        artificial vertical/horizontal stripe at a map boundary.

        When max_cells is set, cells are sampled across the full support region
        rather than simply taking the nearest cells first. This gives proposal
        particles better spatial coverage before the final top-K pruning step.
        """
        radius_km = max(0.0, float(radius_km))
        lat_delta = radius_km / EARTH_KM_PER_DEG_LAT
        lon_delta = radius_km / (EARTH_KM_PER_DEG_LAT * max(1e-9, math.cos(math.radians(lat))))

        def raw_index(raw_lat: float, raw_lon: float) -> Tuple[int, int]:
            return (
                math.floor((raw_lat - self.lat_min) / self.lat_deg),
                math.floor((raw_lon - self.lon_min) / self.lon_deg),
            )

        raw_i_min, raw_j_min = raw_index(lat - lat_delta, lon - lon_delta)
        raw_i_max, raw_j_max = raw_index(lat + lat_delta, lon + lon_delta)
        if raw_i_min > raw_i_max:
            raw_i_min, raw_i_max = raw_i_max, raw_i_min
        if raw_j_min > raw_j_max:
            raw_j_min, raw_j_max = raw_j_max, raw_j_min

        n_i, n_j = self.shape
        i_min = max(0, raw_i_min)
        i_max = min(n_i - 1, raw_i_max)
        j_min = max(0, raw_j_min)
        j_max = min(n_j - 1, raw_j_max)

        # No overlap with the grid. Returning no cells is much safer than
        # clamping everything to an edge column/row.
        if i_min > i_max or j_min > j_max:
            return []

        # Fast bounded pre-sampling path.  The previous implementation always
        # enumerated every cell in the reverse-support disk and only sampled at
        # the end.  With 0.25 km cells and a 25 km radius, that can mean ~30k
        # distance checks per effect/time/incident.  When max_cells is provided,
        # sample representative cells from the bounding box first and avoid the
        # exhaustive scan.
        if max_cells is not None and int(max_cells) > 0:
            max_cells_int = int(max_cells)
            bbox_count = (i_max - i_min + 1) * (j_max - j_min + 1)
            exhaustive_threshold = max(1000, max_cells_int * 12)
            if bbox_count > exhaustive_threshold:
                center_i, center_j = self.latlon_to_index(lat, lon, clamp=True)
                sampled: Dict[Tuple[int, int], Dict[str, Any]] = {}

                def add_cell(i: int, j: int) -> None:
                    if len(sampled) >= max_cells_int * 3:
                        return
                    i = max(i_min, min(i_max, int(i)))
                    j = max(j_min, min(j_max, int(j)))
                    key = (i, j)
                    if key in sampled:
                        return
                    cell_lat, cell_lon = self.cell_center_latlon(i, j)
                    distance_km = haversine_km(lat, lon, cell_lat, cell_lon)
                    if distance_km <= radius_km + 1e-9:
                        sampled[key] = {
                            "i": i,
                            "j": j,
                            "cell_id": f"{i}_{j}",
                            "latitude": cell_lat,
                            "longitude": cell_lon,
                            "distance_km": distance_km,
                            "cell_km": self.cell_km,
                        }

                add_cell(center_i, center_j)

                span_i = max(1, i_max - i_min + 1)
                span_j = max(1, j_max - j_min + 1)
                # Oversample slightly so the final spatial sampler has enough
                # choices after the circular radius check removes corner cells.
                bins = max(2, int(math.ceil(math.sqrt(max_cells_int * 3))))
                for bi in range(bins):
                    for bj in range(bins):
                        i = i_min + int(round((bi + 0.5) * span_i / bins - 0.5))
                        j = j_min + int(round((bj + 0.5) * span_j / bins - 0.5))
                        add_cell(i, j)

                # Add a compact local neighborhood around the observation so
                # near-source explanations are always represented.
                local_r = max(1, int(math.ceil(math.sqrt(max_cells_int) / 2)))
                for di in range(-local_r, local_r + 1):
                    for dj in range(-local_r, local_r + 1):
                        add_cell(center_i + di, center_j + dj)

                sampled_cells = sorted(sampled.values(), key=lambda item: item["distance_km"])
                if len(sampled_cells) > max_cells_int:
                    sampled_cells = spatially_sample_cells(sampled_cells, max_cells=max_cells_int)
                return sampled_cells

        candidates: List[Dict[str, Any]] = []
        for i in range(i_min, i_max + 1):
            for j in range(j_min, j_max + 1):
                cell_lat, cell_lon = self.cell_center_latlon(i, j)
                distance_km = haversine_km(lat, lon, cell_lat, cell_lon)
                if distance_km <= radius_km + 1e-9:
                    candidates.append(
                        {
                            "i": i,
                            "j": j,
                            "cell_id": f"{i}_{j}",
                            "latitude": cell_lat,
                            "longitude": cell_lon,
                            "distance_km": distance_km,
                            "cell_km": self.cell_km,
                        }
                    )

        candidates.sort(key=lambda item: item["distance_km"])
        if max_cells is not None and len(candidates) > int(max_cells):
            candidates = spatially_sample_cells(candidates, max_cells=int(max_cells))
        return candidates



def spatially_sample_cells(cells: Sequence[Dict[str, Any]], *, max_cells: int) -> List[Dict[str, Any]]:
    """Select up to max_cells while spreading choices over source grid space."""
    max_cells = int(max_cells)
    if max_cells <= 0:
        return []
    cells_list = list(cells)
    if len(cells_list) <= max_cells:
        return cells_list

    coords: List[Tuple[Dict[str, Any], int, int]] = []
    for cell in cells_list:
        try:
            coords.append((cell, int(cell["i"]), int(cell["j"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not coords:
        return cells_list[:max_cells]

    i_min = min(i for _, i, _ in coords)
    i_max = max(i for _, i, _ in coords)
    j_min = min(j for _, _, j in coords)
    j_max = max(j for _, _, j in coords)
    span_i = max(1, i_max - i_min + 1)
    span_j = max(1, j_max - j_min + 1)
    bins = max(1, int(math.ceil(math.sqrt(max_cells))))

    bucketed: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for cell, i, j in coords:
        bi = min(bins - 1, int(((i - i_min) / span_i) * bins))
        bj = min(bins - 1, int(((j - j_min) / span_j) * bins))
        bucketed.setdefault((bi, bj), []).append(cell)

    for bucket_cells in bucketed.values():
        bucket_cells.sort(key=lambda item: float(item.get("distance_km", 0.0)))

    selected: List[Dict[str, Any]] = []
    selected_ids: set[Tuple[int, int]] = set()
    buckets = sorted(bucketed.keys(), key=lambda key: bucketed[key][0].get("distance_km", 0.0))

    # First pass: one good representative per occupied bucket.
    for key in buckets:
        if len(selected) >= max_cells:
            break
        cell = bucketed[key][0]
        selected.append(cell)
        selected_ids.add((int(cell["i"]), int(cell["j"])))

    # Fill remaining budget by distance while avoiding duplicate cells.
    for cell in sorted(cells_list, key=lambda item: float(item.get("distance_km", 0.0))):
        if len(selected) >= max_cells:
            break
        try:
            key = (int(cell["i"]), int(cell["j"]))
        except (KeyError, TypeError, ValueError):
            continue
        if key in selected_ids:
            continue
        selected.append(cell)
        selected_ids.add(key)

    return selected

def load_grid_config_or_none(path: str | Path) -> Optional[GridConfig]:
    path = Path(path)
    if not path.exists():
        return None
    return GridConfig.from_json(path)


class GridServerClient:
    """Small stdlib-only client for the FastAPI grid server in server.py."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", *, timeout_seconds: float = 2.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    def _request_json(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = self.base_url + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, method=method.upper(), headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            raw = response.read().decode("utf-8")
        if not raw:
            return {}
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object from {url}, got {type(value).__name__}")
        return value

    def get_config(self) -> Dict[str, Any]:
        return self._request_json("GET", "/config")

    def get_all_layer_cells(self) -> Dict[str, Any]:
        """Return all server-side layer cells, including hidden static context layers."""
        return self._request_json("GET", "/grid/get_cells")

    def clear_layer(self, layer_name: str, *, visible: Optional[bool] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"layer_name": layer_name}
        if visible is not None:
            payload["visible"] = bool(visible)
        return self._request_json("POST", "/grid/clear_layer", payload)

    def clear_visualization(
        self,
        *,
        preserve_static_layers: bool = True,
        static_layer_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Clear dynamic visualization layers on the running grid server.

        Static layers such as population/elevation/buildings/roads are preserved
        by default so hypothesis proposal can still read map context from
        /grid/get_cells after a full_pipeline.py restart.
        """
        payload: Dict[str, Any] = {"preserve_static_layers": bool(preserve_static_layers)}
        if static_layer_names is not None:
            payload["static_layer_names"] = list(static_layer_names)
        return self._request_json("POST", "/grid/clear_visualization", payload)

    def replace_layer_points(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Replace a dynamic display layer, never append stale cells.

        Newer server.py exposes /highlight_batch_replace, which atomically
        clears the layer and inserts the new cells. If that endpoint is not
        available, fall back to /grid/clear_layer followed by the older additive
        /highlight_batch_direct endpoint. This keeps dead/pruned particles from
        remaining on the map when running mixed versions of the server/client.
        """
        layer_name = str(payload.get("layer_name") or "")
        visible = payload.get("visible")

        try:
            return self._request_json("POST", "/highlight_batch_replace", payload)
        except Exception as replace_exc:
            try:
                self.clear_layer(layer_name, visible=bool(visible) if visible is not None else None)
                if not payload.get("data"):
                    return {"status": "ok", "mode": "clear_fallback", "layer_name": layer_name, "num_cells": 0}
                return self._request_json("POST", "/highlight_batch_direct", payload)
            except Exception:
                # Raise the original error because it points to the preferred
                # endpoint that should exist in the current server.py.
                raise replace_exc

    def highlight_particles(
        self,
        particles: Sequence["SourceHypothesisParticle"],
        *,
        layer_name: str = "source_hypotheses",
        cell_km: float,
        visible: bool = True,
        max_particles: Optional[int] = None,
        color: str = "red",
    ) -> Dict[str, Any]:
        selected = list(particles)
        if max_particles is not None:
            selected = selected[: int(max_particles)]

        max_weight = max((float(p.weight) for p in selected), default=0.0)
        points: List[Dict[str, Any]] = []
        for particle in selected:
            source = particle.source_region or {}
            try:
                i = int(source["i"])
                j = int(source["j"])
            except (KeyError, TypeError, ValueError):
                continue

            if max_weight > 0:
                intensity = int(round(10 + 90 * max(0.0, float(particle.weight)) / max_weight))
            else:
                intensity = 50
            intensity = max(1, min(100, intensity))

            points.append(
                {
                    "i": i,
                    "j": j,
                    "color_intensity": intensity,
                    "color": color,
                    "text": (
                        f"{particle.incident_type}\n"
                        f"w={particle.weight:.4f}\n"
                        f"start={particle.start_time}\n"
                        f"cell={source.get('cell_id', f'{i}_{j}')}"
                    ),
                    "data": particle.to_dict(),
                }
            )

        payload = {
            "layer_name": layer_name,
            "cell_km": float(cell_km),
            "data": points,
            "visible": bool(visible),
        }
        return self.replace_layer_points(payload)


def grid_config_from_mapping(config: Dict[str, Any]) -> GridConfig:
    return GridConfig(
        lat_min=float(config["lat_min"]),
        lon_min=float(config["lon_min"]),
        lat_max=float(config["lat_max"]),
        lon_max=float(config["lon_max"]),
        cell_km=float(config["cell_km"]),
    )


def load_grid_config_from_server_or_file(
    *,
    use_grid_server: bool = True,
    grid_server_url: str = "http://127.0.0.1:8000",
    grid_server_timeout_seconds: float = 2.0,
    fallback_config_path: str | Path = "detection/config.json",
) -> Tuple[Optional[GridConfig], Optional[GridServerClient]]:
    """Load grid geometry from the running visualization server when possible."""
    if use_grid_server:
        client = GridServerClient(grid_server_url, timeout_seconds=grid_server_timeout_seconds)
        try:
            config = client.get_config()
            grid_config = grid_config_from_mapping(config)
            log(f"Loaded grid config from server: {grid_server_url}/config")
            return grid_config, client
        except Exception as exc:
            log(f"Could not load grid config from server {grid_server_url}: {exc}")

    grid_config = load_grid_config_or_none(fallback_config_path)
    if grid_config is not None:
        log(f"Loaded fallback grid config from file: {fallback_config_path}")
    return grid_config, None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ---------------------------------------------------------------------------
# Particle representation
# ---------------------------------------------------------------------------


@dataclass
class SourceHypothesisParticle:
    """A particle/source hypothesis h_j for the hypothesis manager."""

    particle_id: str
    incident_type: str  # c_j
    source_region: Dict[str, Any]  # s_j: grid cell + center lat/lon
    start_time: str  # tau_j: ISO datetime rounded to hour
    propagation_parameters: Dict[str, Any]  # theta_j
    effect_models: List[Dict[str, Any]]  # M_j
    weight: float  # w_j
    created_from_report_id: Optional[str] = None
    observation_time: Optional[str] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Propagation model template persistence
# ---------------------------------------------------------------------------


# Minimal fallback defaults. The preferred path is to call
# propagation_model_construction.py, but these make this file usable even if that
# module is not on PYTHONPATH during early development.
FALLBACK_EFFECTS_BY_INCIDENT: Dict[str, List[str]] = {
    "wildfire": ["possible_smoke_or_haze", "visible_flames_or_fire", "road_blockage_or_barricade"],
    "fire": ["visible_flames_or_fire", "possible_smoke_or_haze", "emergency_vehicle_presence"],
    "flood": ["standing_or_flowing_water", "road_blockage_or_barricade", "stopped_or_slow_traffic"],
    "road vehicle accident": ["stopped_or_slow_traffic", "visible_damage_or_debris", "emergency_vehicle_presence"],
    "road closure": ["road_blockage_or_barricade", "stopped_or_slow_traffic", "high_vehicle_density"],
    "civil protest": ["high_pedestrian_density", "road_blockage_or_barricade", "stopped_or_slow_traffic"],
    "demonstration": ["high_pedestrian_density", "road_blockage_or_barricade", "stopped_or_slow_traffic"],
}

FALLBACK_MODEL_BY_EFFECT: Dict[str, str] = {
    "possible_smoke_or_haze": "field_anisotropic_kernel",
    "visible_flames_or_fire": "field_radial_decay",
    "standing_or_flowing_water": "field_radial_decay",
    "stopped_or_slow_traffic": "network_road_diffusion",
    "high_vehicle_density": "network_road_diffusion",
    "road_blockage_or_barricade": "network_road_diffusion",
    "high_pedestrian_density": "network_pedestrian_diffusion",
    "emergency_vehicle_presence": "local_static_presence",
    "visible_damage_or_debris": "local_static_presence",
}

MODEL_FAMILY_BY_NAME: Dict[str, str] = {
    "field_anisotropic_kernel": "field",
    "field_radial_decay": "field",
    "network_road_diffusion": "network",
    "network_pedestrian_diffusion": "network",
    "local_static_presence": "local",
}


def incident_model_path(output_dir: str | Path, incident_type: str) -> Path:
    return Path(output_dir) / f"{slugify(incident_type)}_propagation_model.json"



def template_from_propagation_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a source-specific construction plan into an incident-type template."""
    template = copy.deepcopy(plan)
    incident_type = str(template.get("incident_type") or "").strip()
    template["schema_version"] = "incident_propagation_template.v1"
    template["incident_type"] = incident_type
    template.pop("incident_id", None)
    template.pop("source_hypothesis", None)
    template.pop("input_hypothesis", None)
    template["template_scope"] = "incident_type"
    template["runtime_bindings"] = sorted(RUNTIME_BINDING_KEYS)

    for model in template.get("effect_models", []):
        if not isinstance(model, dict):
            continue
        # propagation_model_construction.py v2 stores reusable values under
        # "template_parameters". Older hypothesis_proposal.py expected
        # "parameters". Accept both schemas so template construction does not
        # silently drop all model parameters.
        params = model.get("parameters")
        if not isinstance(params, dict):
            params = model.get("template_parameters")
        if not isinstance(params, dict):
            params = {}
        model["parameters"] = {key: value for key, value in params.items() if key not in RUNTIME_BINDING_KEYS}
        model.pop("template_parameters", None)
        model["runtime_bindings"] = sorted(RUNTIME_BINDING_KEYS)
    return template



def fallback_incident_template(
    incident_type: str,
    *,
    observed_effects: Sequence[Dict[str, Any]],
    allowed_effects: Sequence[str],
    max_effect_models: int,
) -> Dict[str, Any]:
    allowed = set(allowed_effects)
    observed_names = [str(item.get("name")) for item in observed_effects if isinstance(item, dict)]
    default_names = FALLBACK_EFFECTS_BY_INCIDENT.get(incident_type, ["emergency_vehicle_presence"])
    effect_names: List[str] = []
    for name in observed_names + default_names:
        if name in allowed and name not in effect_names:
            effect_names.append(name)
    effect_names = effect_names[:max_effect_models]

    effect_models: List[Dict[str, Any]] = []
    for effect in effect_names:
        model_name = FALLBACK_MODEL_BY_EFFECT.get(effect, "local_static_presence")
        params: Dict[str, Any]
        if model_name == "field_anisotropic_kernel":
            params = {
                "initial_radius_km": 0.5,
                "spread_speed_kmph": 6.0,
                "decay_length_km": 8.0,
                "time_decay_hours": 6.0,
                "direction_degrees": None,
                "anisotropy_ratio": 2.0,
                "peak_intensity": 0.9,
            }
        elif model_name == "field_radial_decay":
            params = {
                "initial_radius_km": 0.25,
                "spread_speed_kmph": 0.75,
                "decay_length_km": 2.0,
                "time_decay_hours": 4.0,
                "peak_intensity": 0.85,
            }
        elif model_name == "network_road_diffusion":
            params = {
                "network_type": "road",
                "directionality": "bidirectional",
                "diffusion_speed_kmph": 15.0,
                "hop_decay": 0.65,
                "max_hops": 8,
                "time_decay_hours": 4.0,
                "peak_intensity": 0.85,
            }
        elif model_name == "network_pedestrian_diffusion":
            params = {
                "network_type": "pedestrian",
                "directionality": "bidirectional",
                "diffusion_speed_kmph": 4.5,
                "hop_decay": 0.7,
                "max_hops": 8,
                "time_decay_hours": 2.5,
                "peak_intensity": 0.8,
            }
        else:
            params = {"radius_km": 0.5, "time_decay_hours": 6.0, "peak_intensity": 0.8}

        effect_models.append(
            {
                "effect": effect,
                "model_family": MODEL_FAMILY_BY_NAME.get(model_name, "local"),
                "model_name": model_name,
                "output_semantics": f"C_{effect}(g,t|h_j) in [0,1]",
                "parameters": params,
                "runtime_bindings": sorted(RUNTIME_BINDING_KEYS),
                "confidence_level": "medium",
                "confidence_score": LEVEL_TO_SCORE["medium"],
                "rationale": "Fallback incident-type propagation template.",
            }
        )

    return {
        "schema_version": "incident_propagation_template.v1",
        "template_scope": "incident_type",
        "incident_type": incident_type,
        "max_effect_models": max_effect_models,
        "runtime_bindings": sorted(RUNTIME_BINDING_KEYS),
        "effect_models": effect_models,
        "constructor": {"backend": "fallback_heuristic", "model_name": "fallback_heuristic"},
    }



def seed_hypothesis_from_observation_output(
    observation_output: Dict[str, Any],
    *,
    incident_type: str,
) -> Dict[str, Any]:
    loc = observation_output.get("location") if isinstance(observation_output.get("location"), dict) else {}
    return {
        "incident_id": f"{slugify(incident_type)}_template_seed",
        "incident_type": incident_type,
        "source": {
            "latitude": loc.get("latitude"),
            "longitude": loc.get("longitude"),
            "start_time": observation_output.get("report_date"),
        },
        "observed_effects": observation_output.get("observed_effects") or [],
        "context": {
            "created_from_report_id": observation_output.get("report_id"),
            "note": "This source is only a seed for choosing reusable incident-type propagation models; runtime source cells are bound later per particle.",
        },
    }



def get_or_create_incident_propagation_model(
    incident_type: str,
    *,
    observation_output: Dict[str, Any],
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    output_dir: str | Path,
    max_effect_models: int,
    reuse_existing: bool = True,
    force_regenerate: bool = False,
    model_backend: str = "heuristic",
    llm: Optional[Any] = None,
    model_name: str = "heuristic",
    generic_template_incident_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Load or create the reusable propagation template for one incident type.

    ``generic_template_incident_type`` enables the generic-propagation ablation:
    particles keep their real ``incident_type`` for clustering/prediction, but
    their propagation model is loaded from a shared generic template.
    """
    if incident_type not in set(allowed_incidents):
        raise ValueError(f"Incident type {incident_type!r} is not in the allowed incident vocabulary")

    template_incident_type = str(generic_template_incident_type or incident_type).strip()
    allowed_incidents_for_template = list(allowed_incidents)
    if template_incident_type and template_incident_type not in set(allowed_incidents_for_template):
        allowed_incidents_for_template.append(template_incident_type)

    path = incident_model_path(output_dir, template_incident_type)
    if path.exists() and reuse_existing and not force_regenerate:
        model = read_json(path)
        model["_loaded_from"] = str(path)
        model["_created_now"] = False
        model["_template_incident_type"] = template_incident_type
        model["_used_for_incident_type"] = incident_type
        model["_generic_template"] = bool(generic_template_incident_type)
        return model

    hypothesis = seed_hypothesis_from_observation_output(observation_output, incident_type=template_incident_type)

    try:
        try:
            from detection import propagation_model_construction as propagation_construction  # type: ignore
        except Exception:
            import propagation_model_construction as propagation_construction  # type: ignore

        if hasattr(propagation_construction, "construct_propagation_plan"):
            # Backward-compatible API used by older hypothesis_proposal.py.
            plan = propagation_construction.construct_propagation_plan(
                hypothesis,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents_for_template,
                max_effect_models=max_effect_models,
                model_backend=model_backend,
                llm=llm,
                model_name=model_name,
            )
        elif hasattr(propagation_construction, "construct_incident_propagation_model"):
            # Newer propagation_model_construction.py API: construct a reusable
            # incident-type template directly, using the current observation only
            # as weak evidence for effect/model choice.
            plan = propagation_construction.construct_incident_propagation_model(
                incident_type,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents_for_template,
                max_effect_models=max_effect_models,
                model_backend=model_backend,
                llm=llm,
                model_name=model_name,
                evidence_hypothesis=hypothesis,
            )
        else:
            raise ImportError(
                "propagation_model_construction.py exposes neither "
                "construct_propagation_plan nor construct_incident_propagation_model"
            )

        template = template_from_propagation_plan(plan)
    except Exception as exc:
        log(f"Could not construct propagation model via propagation_model_construction.py ({exc}); using fallback template.")
        template = fallback_incident_template(
            template_incident_type,
            observed_effects=observation_output.get("observed_effects") or [],
            allowed_effects=allowed_effects,
            max_effect_models=max_effect_models,
        )

    write_json(path, template, overwrite=True)
    template["_loaded_from"] = str(path)
    template["_created_now"] = True
    template["_template_incident_type"] = template_incident_type
    template["_used_for_incident_type"] = incident_type
    template["_generic_template"] = bool(generic_template_incident_type)
    log(f"Saved incident propagation template: {path}")
    return template



def ensure_generic_template_covers_observed_effects(
    template: Dict[str, Any],
    *,
    observed_effect_names: Sequence[str],
    allowed_effects: Sequence[str],
    max_effect_models: int,
) -> Dict[str, Any]:
    """Add generic fallback effect models for observed effects missing from template.

    A single shared generic template may have been first created from a different
    observation.  Without this repair, later observations whose effects are not
    in the template would either use an unrelated effect model or fail to score
    the observed effect.  The appended models use the same generic fallback
    families, but preserve the actual observed effect names.
    """
    if not isinstance(template, dict):
        return template
    allowed = set(str(x) for x in allowed_effects)
    models = [m for m in template.get("effect_models", []) if isinstance(m, dict)]
    existing = {str(m.get("effect") or "") for m in models}
    template_incident_type = str(template.get("_template_incident_type") or template.get("incident_type") or "generic incident")

    changed = False
    for effect in observed_effect_names:
        effect = str(effect or "")
        if not effect or effect in existing or effect not in allowed:
            continue
        fallback = fallback_incident_template(
            template_incident_type,
            observed_effects=[{"name": effect, "level": "medium", "score": 0.6}],
            allowed_effects=allowed_effects,
            max_effect_models=max(1, int(max_effect_models or 1)),
        )
        for model in fallback.get("effect_models", []) or []:
            if isinstance(model, dict) and str(model.get("effect") or "") == effect:
                models.append(model)
                existing.add(effect)
                changed = True
                break

    if changed:
        template = copy.deepcopy(template)
        template["effect_models"] = models
        template["_generic_template_effects_extended"] = True
    return template


def bind_effect_model_runtime(
    effect_model: Dict[str, Any],
    *,
    source_latitude: float,
    source_longitude: float,
    start_time: str,
) -> Dict[str, Any]:
    bound = copy.deepcopy(effect_model)
    params = bound.get("parameters")
    if not isinstance(params, dict):
        params = {}
    params.update(
        {
            "source_latitude": source_latitude,
            "source_longitude": source_longitude,
            "start_time": start_time,
        }
    )
    bound["parameters"] = params
    return bound


# ---------------------------------------------------------------------------
# Incident-specific source-cell constraint model
# ---------------------------------------------------------------------------

# These defaults are deliberately conservative. They are used when the LLM-based
# constructor is disabled or unavailable. LLM-generated files use the same schema
# and are saved in DEFAULT_SOURCE_CONSTRAINT_MODEL_DIR.
DEFAULT_SOURCE_CONSTRAINTS_BY_INCIDENT: Dict[str, Dict[str, Any]] = {
    "wildfire": {
        "absolute_constraints": [],
        "weighted_preferences": [
            {"feature_path": "buildings.buildings", "direction": "lower", "weight": 0.45, "rationale": "Wildfire ignition is more plausible in undeveloped/vegetated cells than dense building cells."},
            {"feature_path": "population.population", "direction": "lower", "weight": 0.25, "rationale": "Wildfire source cells are less likely in dense populated urban cells."},
            {"feature_path": "elevation_meters.elevation_meters", "direction": "higher", "weight": 0.20, "rationale": "Wildfire-prone wildland cells can occur in elevated terrain."},
            {"feature_path": "roads.roads", "direction": "lower", "weight": 0.10, "rationale": "Road cells can be affected, but the source need not be on a road."},
        ],
    },
    "fire": {
        "absolute_constraints": [],
        "weighted_preferences": [
            {"feature_path": "buildings.buildings", "direction": "higher", "weight": 0.40, "rationale": "Urban structure fires often originate near buildings."},
            {"feature_path": "population.population", "direction": "higher", "weight": 0.20, "rationale": "Reported fires in cities are often near populated cells."},
        ],
    },
    "road vehicle accident": {
        "absolute_constraints": [
            {"feature_path": "roads.roads", "operator": ">", "value": 0, "rationale": "Vehicle accidents should originate on or very near road cells."}
        ],
        "weighted_preferences": [
            {"feature_path": "roads.Primary Roads", "direction": "higher", "weight": 0.35, "rationale": "Primary roads carry more traffic and are more plausible accident sources."},
            {"feature_path": "roads.roads", "direction": "higher", "weight": 0.65, "rationale": "More road overlap increases accident-source plausibility."},
        ],
    },
    "road closure": {
        "absolute_constraints": [
            {"feature_path": "roads.roads", "operator": ">", "value": 0, "rationale": "Road closures should originate on road cells."}
        ],
        "weighted_preferences": [
            {"feature_path": "roads.Primary Roads", "direction": "higher", "weight": 0.45, "rationale": "Closures on major roads are more likely to be observed by traffic sensors."},
            {"feature_path": "roads.roads", "direction": "higher", "weight": 0.55, "rationale": "Cells with more road overlap are more plausible closure sources."},
        ],
    },
    "flood": {
        "absolute_constraints": [],
        "weighted_preferences": [
            {"feature_path": "elevation_meters.elevation_meters", "direction": "lower", "weight": 0.45, "rationale": "Flooding is more plausible in lower-elevation cells."},
            {"feature_path": "roads.roads", "direction": "higher", "weight": 0.15, "rationale": "Road flooding is often observed/reported on road cells."},
            {"feature_path": "population.population", "direction": "higher", "weight": 0.10, "rationale": "Reports are more likely where people are present."},
        ],
    },
    "civil protest": {
        "absolute_constraints": [],
        "weighted_preferences": [
            {"feature_path": "roads.roads", "direction": "higher", "weight": 0.30, "rationale": "Protests often occur on streets or near intersections."},
            {"feature_path": "buildings.buildings", "direction": "higher", "weight": 0.25, "rationale": "Civic/building-adjacent areas are common protest sites."},
            {"feature_path": "population.population", "direction": "higher", "weight": 0.25, "rationale": "Crowd events are more plausible in populated cells."},
        ],
    },
    "demonstration": {
        "absolute_constraints": [],
        "weighted_preferences": [
            {"feature_path": "roads.roads", "direction": "higher", "weight": 0.30, "rationale": "Demonstrations often occur on streets or near intersections."},
            {"feature_path": "buildings.buildings", "direction": "higher", "weight": 0.25, "rationale": "Civic/building-adjacent areas are common demonstration sites."},
            {"feature_path": "population.population", "direction": "higher", "weight": 0.25, "rationale": "Crowd events are more plausible in populated cells."},
        ],
    },
    "school closing": {
        "absolute_constraints": [],
        "weighted_preferences": [
            {"feature_path": "buildings.Private Schools", "direction": "higher", "weight": 0.55, "rationale": "School-closing incidents should be biased toward school-like CIKR cells when available."},
            {"feature_path": "buildings.buildings", "direction": "higher", "weight": 0.25, "rationale": "Schools are represented as built/facility cells."},
        ],
    },
    "industrial crime": {
        "absolute_constraints": [],
        "weighted_preferences": [
            {"feature_path": "buildings.Power_Plants", "direction": "higher", "weight": 0.30, "rationale": "Industrial/security events may occur near critical industrial facilities."},
            {"feature_path": "buildings.Integrated Compliance Information System (ICIS) Wastewater Treatment Plants", "direction": "higher", "weight": 0.30, "rationale": "Industrial incidents may occur near wastewater/industrial facilities."},
            {"feature_path": "buildings.buildings", "direction": "higher", "weight": 0.20, "rationale": "Industrial incidents usually need built/facility context."},
        ],
    },
}


def source_constraint_model_path(output_dir: str | Path, incident_type: str) -> Path:
    return Path(output_dir) / f"{slugify(incident_type)}_source_constraints.json"


def load_layer_schema(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        value = read_json(path)
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def default_source_constraint_model(incident_type: str, *, layer_schema: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    template = copy.deepcopy(DEFAULT_SOURCE_CONSTRAINTS_BY_INCIDENT.get(incident_type, {}))
    absolute_constraints = template.get("absolute_constraints") if isinstance(template.get("absolute_constraints"), list) else []
    weighted_preferences = template.get("weighted_preferences") if isinstance(template.get("weighted_preferences"), list) else []
    return {
        "schema_version": "source_constraint_model.v1",
        "template_scope": "incident_type",
        "incident_type": incident_type,
        "absolute_constraints": absolute_constraints,
        "weighted_preferences": weighted_preferences,
        "available_static_layers": sorted((layer_schema or {}).keys()),
        "constructor": {"backend": "heuristic", "model_name": "heuristic"},
        "semantics": {
            "absolute_constraints": "Hard filters over possible source cells when the corresponding static layer is available.",
            "weighted_preferences": "Soft preferences in [0,1] used to bias sampling and proposal weight.",
        },
    }


def source_constraint_prompt(incident_type: str, *, layer_schema: Dict[str, Any]) -> str:
    feature_catalog = {
        layer: sorted(fields.keys()) if isinstance(fields, dict) else []
        for layer, fields in (layer_schema or {}).items()
    }
    heuristic_seed = default_source_constraint_model(incident_type, layer_schema=layer_schema)
    return f"""
You are constructing an incident-specific source-cell constraint model for a streaming incident inference system.
The model is used after a reverse propagation envelope proposes possible source grid cells. Static map context for each grid cell may include these layers and fields:
{json.dumps(feature_catalog, ensure_ascii=False, indent=2, sort_keys=True)}

Incident type:
{json.dumps(incident_type, ensure_ascii=False)}

Heuristic seed you may refine:
{json.dumps(heuristic_seed, ensure_ascii=False, indent=2, sort_keys=True)}

Return constraints for source-cell sampling using two mechanisms:
1. absolute_constraints: hard filters. Use sparingly, only when the source cell must/must not satisfy a static condition. Example: road vehicle accidents should require roads.roads > 0 when roads data exists.
2. weighted_preferences: soft preferences. These change sampling likelihood but do not forbid a source. Example: wildfire may prefer lower buildings.buildings and lower population.population.

Rules:
- feature_path must be exactly "layer.field" using the feature catalog above.
- absolute operator must be one of: exists, not_exists, ==, !=, >, >=, <, <=.
- weighted direction must be one of: higher, lower, present, absent.
- weight must be in [0,1].
- Prefer weighted_preferences over absolute_constraints unless the incident logically requires the feature.
- Do not refer to dynamic observations, report IDs, or specific coordinates.

Return only valid JSON with this exact shape:
{{
  "absolute_constraints": [
    {{"feature_path": "layer.field", "operator": ">", "value": 0, "rationale": "short reason"}}
  ],
  "weighted_preferences": [
    {{"feature_path": "layer.field", "direction": "higher|lower|present|absent", "weight": 0.5, "rationale": "short reason"}}
  ]
}}
""".strip()


def invoke_langchain_json(llm: Any, prompt: str) -> Dict[str, Any]:
    try:
        from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

        response = llm.invoke([
            SystemMessage(content="Return only valid JSON."),
            HumanMessage(content=prompt),
        ])
    except ImportError:
        response = llm.invoke([
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": prompt},
        ])
    content = getattr(response, "content", response)
    if isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, dict):
                pieces.append(str(item.get("text") or item.get("content") or ""))
            else:
                pieces.append(str(item))
        content = "\n".join(pieces)
    text = str(content or "{}").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM did not return a JSON object")
    return value


def _valid_feature_paths(layer_schema: Dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for layer, fields in (layer_schema or {}).items():
        if isinstance(fields, dict):
            for field in fields:
                paths.add(f"{layer}.{field}")
    # Allow fallback defaults even before layer_schema.json is populated.
    for layer in DEFAULT_STATIC_CONTEXT_LAYERS:
        paths.add(f"{layer}.{layer}")
    paths.update({
        "buildings.buildings",
        "roads.roads",
        "roads.Primary Roads",
        "roads.Local Roads",
        "population.population",
        "elevation_meters.elevation_meters",
    })
    return paths


def validate_source_constraint_payload(
    payload: Dict[str, Any],
    *,
    incident_type: str,
    layer_schema: Dict[str, Any],
    constructor: Dict[str, Any],
) -> Dict[str, Any]:
    valid_paths = _valid_feature_paths(layer_schema)
    absolute_constraints: List[Dict[str, Any]] = []
    weighted_preferences: List[Dict[str, Any]] = []

    for item in payload.get("absolute_constraints") or []:
        if not isinstance(item, dict):
            continue
        path = str(item.get("feature_path") or "").strip()
        op = str(item.get("operator") or "").strip()
        if path not in valid_paths or op not in {"exists", "not_exists", "==", "!=", ">", ">=", "<", "<="}:
            continue
        absolute_constraints.append({
            "feature_path": path,
            "operator": op,
            "value": item.get("value", 0),
            "rationale": str(item.get("rationale") or ""),
        })

    for item in payload.get("weighted_preferences") or []:
        if not isinstance(item, dict):
            continue
        path = str(item.get("feature_path") or "").strip()
        direction = str(item.get("direction") or "").strip().lower()
        if path not in valid_paths or direction not in {"higher", "lower", "present", "absent"}:
            continue
        try:
            weight = max(0.0, min(1.0, float(item.get("weight", 0.5))))
        except (TypeError, ValueError):
            weight = 0.5
        weighted_preferences.append({
            "feature_path": path,
            "direction": direction,
            "weight": weight,
            "rationale": str(item.get("rationale") or ""),
        })

    return {
        "schema_version": "source_constraint_model.v1",
        "template_scope": "incident_type",
        "incident_type": incident_type,
        "absolute_constraints": absolute_constraints,
        "weighted_preferences": weighted_preferences,
        "available_static_layers": sorted((layer_schema or {}).keys()),
        "constructor": constructor,
        "semantics": {
            "absolute_constraints": "Hard filters over possible source cells when the corresponding static layer is available.",
            "weighted_preferences": "Soft preferences in [0,1] used to bias sampling and proposal weight.",
        },
    }


def get_or_create_source_constraint_model(
    incident_type: str,
    *,
    output_dir: str | Path = DEFAULT_SOURCE_CONSTRAINT_MODEL_DIR,
    layer_schema_path: str | Path = DEFAULT_SOURCE_CONSTRAINT_LAYER_SCHEMA_PATH,
    reuse_existing: bool = True,
    force_regenerate: bool = False,
    model_backend: str = "heuristic",
    llm: Optional[Any] = None,
    model_name: str = "heuristic",
) -> Dict[str, Any]:
    path = source_constraint_model_path(output_dir, incident_type)
    if path.exists() and reuse_existing and not force_regenerate:
        model = read_json(path)
        model["_loaded_from"] = str(path)
        model["_created_now"] = False
        return model

    layer_schema = load_layer_schema(layer_schema_path)
    if model_backend == "langchain" and llm is not None:
        try:
            raw = invoke_langchain_json(llm, source_constraint_prompt(incident_type, layer_schema=layer_schema))
            model = validate_source_constraint_payload(
                raw,
                incident_type=incident_type,
                layer_schema=layer_schema,
                constructor={"backend": "langchain", "model_name": model_name},
            )
        except Exception as exc:
            log(f"Could not construct source constraints with LLM for {incident_type!r} ({exc}); using heuristic constraints.")
            model = default_source_constraint_model(incident_type, layer_schema=layer_schema)
    else:
        model = default_source_constraint_model(incident_type, layer_schema=layer_schema)

    write_json(path, model, overwrite=True)
    model["_loaded_from"] = str(path)
    model["_created_now"] = True
    log(f"Saved source constraint template: {path}")
    return model


def feature_layer(feature_path: str) -> str:
    return str(feature_path).split(".", 1)[0]


def get_feature_value(context: Dict[str, Any], feature_path: str) -> Any:
    layer, _, field = str(feature_path).partition(".")
    if not layer or not field:
        return None
    layer_data = context.get(layer)
    if isinstance(layer_data, dict):
        return layer_data.get(field)
    return None


def numeric_feature_value(context: Dict[str, Any], feature_path: str) -> Optional[float]:
    value = get_feature_value(context, feature_path)
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def get_available_static_layers(snapshot: Optional[Dict[str, Any]]) -> set[str]:
    if not isinstance(snapshot, dict):
        return set()
    return {str(layer) for layer in snapshot.keys() if str(layer) in set(DEFAULT_STATIC_CONTEXT_LAYERS)}


def fetch_static_context_snapshot(grid_server: Optional[GridServerClient]) -> Optional[Dict[str, Any]]:
    """Return static grid context, cached per grid-server client.

    The source-birth step can be called once per observation. Fetching all
    server-side layer cells for every observation is expensive and the static
    context layers (population/elevation/buildings/roads) normally do not change
    during a run, so cache the snapshot on the GridServerClient object.
    """
    if grid_server is None or not hasattr(grid_server, "get_all_layer_cells"):
        return None

    cached = getattr(grid_server, "_static_context_snapshot_cache", None)
    if isinstance(cached, dict):
        return cached

    try:
        snapshot = grid_server.get_all_layer_cells()
    except Exception as exc:
        log(f"Could not fetch static map context from grid server: {exc}")
        return None
    if not isinstance(snapshot, dict):
        return None
    try:
        setattr(grid_server, "_static_context_snapshot_cache", snapshot)
    except Exception:
        pass
    return snapshot


def static_context_index(
    static_context_snapshot: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], set[str]]:
    """Build/reuse a direct cell_id -> static-layer-data index.

    The old attach_static_context_to_cells implementation scanned every static
    layer cell for every proposal call.  This index turns context attachment into
    O(number_of_candidate_cells) after a one-time O(number_of_static_cells) build.
    """
    if not isinstance(static_context_snapshot, dict):
        return {}, set()

    cache_key = id(static_context_snapshot)
    cached = _STATIC_CONTEXT_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    available_layers = get_available_static_layers(static_context_snapshot)
    by_cell: Dict[str, Dict[str, Any]] = {}
    for layer_name, layer_cells in static_context_snapshot.items():
        if layer_name not in available_layers or not isinstance(layer_cells, dict):
            continue
        for cell_id, cell_info in layer_cells.items():
            if not isinstance(cell_info, dict):
                continue
            data = cell_info.get("data")
            if isinstance(data, dict):
                by_cell.setdefault(str(cell_id), {})[str(layer_name)] = data

    # Keep the cache bounded in case tests create many snapshots.
    if len(_STATIC_CONTEXT_INDEX_CACHE) > 8:
        _STATIC_CONTEXT_INDEX_CACHE.clear()
    _STATIC_CONTEXT_INDEX_CACHE[cache_key] = (by_cell, available_layers)
    return by_cell, available_layers


def attach_static_context_to_cells(
    cells: Sequence[Dict[str, Any]],
    *,
    static_context_snapshot: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Attach server-stored static layer data to candidate source cells."""
    result = [dict(cell) for cell in cells]
    by_cell, available_layers = static_context_index(static_context_snapshot)

    for cell in result:
        cell_id = str(cell.get("cell_id") or f"{cell.get('i')}_{cell.get('j')}")
        cell["source_static_context"] = dict(by_cell.get(cell_id, {}))
        cell["available_static_layers"] = sorted(available_layers)
    return result

def absolute_constraint_passes(cell: Dict[str, Any], constraint: Dict[str, Any]) -> bool:
    context = cell.get("source_static_context") if isinstance(cell.get("source_static_context"), dict) else {}
    feature_path = str(constraint.get("feature_path") or "")
    layer = feature_layer(feature_path)
    available_layers = set(cell.get("available_static_layers") or [])
    value = get_feature_value(context, feature_path)
    op = str(constraint.get("operator") or "").strip()

    # If the whole static layer is unavailable, do not use this as a hard filter.
    # If the layer exists but this cell lacks an entry, treat the feature as zero.
    if value is None:
        if layer not in available_layers:
            return True
        value = 0

    if op == "exists":
        return value is not None and value != 0 and value != ""
    if op == "not_exists":
        return value is None or value == 0 or value == ""

    target = constraint.get("value", 0)
    try:
        value_num = float(value)
        target_num = float(target)
        if op == "==":
            return value_num == target_num
        if op == "!=":
            return value_num != target_num
        if op == ">":
            return value_num > target_num
        if op == ">=":
            return value_num >= target_num
        if op == "<":
            return value_num < target_num
        if op == "<=":
            return value_num <= target_num
    except (TypeError, ValueError):
        value_text = str(value)
        target_text = str(target)
        if op == "==":
            return value_text == target_text
        if op == "!=":
            return value_text != target_text
    return True


def cells_after_absolute_constraints(cells: Sequence[Dict[str, Any]], model: Dict[str, Any]) -> List[Dict[str, Any]]:
    constraints = [c for c in model.get("absolute_constraints") or [] if isinstance(c, dict)]
    if not constraints:
        return list(cells)
    filtered = [cell for cell in cells if all(absolute_constraint_passes(cell, c) for c in constraints)]
    # Avoid catastrophic empty proposals when static context is sparse or stale.
    return filtered if filtered else list(cells)


def normalized_preference_values(cells: Sequence[Dict[str, Any]], feature_path: str) -> Dict[str, float]:
    values: Dict[str, float] = {}
    numeric_values: List[float] = []
    for cell in cells:
        cell_id = str(cell.get("cell_id") or f"{cell.get('i')}_{cell.get('j')}")
        layer = feature_layer(feature_path)
        available_layers = set(cell.get("available_static_layers") or [])
        value = numeric_feature_value(cell.get("source_static_context") or {}, feature_path)
        if value is None and layer in available_layers:
            value = 0.0
        if value is not None:
            values[cell_id] = float(value)
            numeric_values.append(float(value))

    if not numeric_values:
        return {}
    lo = min(numeric_values)
    hi = max(numeric_values)
    if abs(hi - lo) < 1e-9:
        return {cell_id: 0.5 for cell_id in values}
    return {cell_id: (value - lo) / (hi - lo) for cell_id, value in values.items()}


def score_cells_by_weighted_preferences(cells: Sequence[Dict[str, Any]], model: Dict[str, Any]) -> List[Dict[str, Any]]:
    preferences = [p for p in model.get("weighted_preferences") or [] if isinstance(p, dict)]
    if not preferences:
        return [{**cell, "source_context_score": 1.0} for cell in cells]

    normalized_by_feature = {
        str(pref.get("feature_path")): normalized_preference_values(cells, str(pref.get("feature_path")))
        for pref in preferences
    }

    scored: List[Dict[str, Any]] = []
    for cell in cells:
        cell_id = str(cell.get("cell_id") or f"{cell.get('i')}_{cell.get('j')}")
        weighted_sum = 0.0
        weight_sum = 0.0
        evidence: List[Dict[str, Any]] = []
        for pref in preferences:
            feature_path = str(pref.get("feature_path") or "")
            direction = str(pref.get("direction") or "").strip().lower()
            try:
                weight = max(0.0, min(1.0, float(pref.get("weight", 0.5))))
            except (TypeError, ValueError):
                weight = 0.5
            if weight <= 0:
                continue

            raw_value = numeric_feature_value(cell.get("source_static_context") or {}, feature_path)
            norm = normalized_by_feature.get(feature_path, {}).get(cell_id)
            if direction == "higher":
                pref_score = 0.5 if norm is None else norm
            elif direction == "lower":
                pref_score = 0.5 if norm is None else 1.0 - norm
            elif direction == "present":
                pref_score = 1.0 if raw_value is not None and raw_value > 0 else 0.0
            elif direction == "absent":
                pref_score = 1.0 if raw_value is None or raw_value <= 0 else 0.0
            else:
                pref_score = 0.5

            weighted_sum += weight * max(0.0, min(1.0, pref_score))
            weight_sum += weight
            evidence.append({
                "feature_path": feature_path,
                "direction": direction,
                "weight": weight,
                "raw_value": raw_value,
                "preference_score": max(0.0, min(1.0, pref_score)),
            })

        average = weighted_sum / weight_sum if weight_sum > 0 else 1.0
        context_score = max(0.05, min(1.0, 0.10 + 0.90 * average))
        scored.append({
            **cell,
            "source_context_score": context_score,
            "source_context_evidence": evidence,
        })
    return scored


def weighted_spatial_sample_cells(
    cells: Sequence[Dict[str, Any]],
    *,
    max_cells: int,
    seed: Any,
) -> List[Dict[str, Any]]:
    max_cells = int(max_cells)
    cells_list = list(cells)
    if max_cells <= 0:
        return []
    if len(cells_list) <= max_cells:
        return sorted(cells_list, key=lambda c: (-float(c.get("source_context_score", 1.0)), float(c.get("distance_km", 0.0))))

    rng = random.Random(str(seed))

    def weighted_choice(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        weights = [max(1e-6, float(item.get("source_context_score", 1.0))) for item in items]
        total = sum(weights)
        threshold = rng.random() * total
        cumulative = 0.0
        for item, weight in zip(items, weights):
            cumulative += weight
            if cumulative >= threshold:
                return item
        return items[-1]

    coords: List[Tuple[Dict[str, Any], int, int]] = []
    for cell in cells_list:
        try:
            coords.append((cell, int(cell["i"]), int(cell["j"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not coords:
        return cells_list[:max_cells]

    i_min = min(i for _, i, _ in coords)
    i_max = max(i for _, i, _ in coords)
    j_min = min(j for _, _, j in coords)
    j_max = max(j for _, _, j in coords)
    span_i = max(1, i_max - i_min + 1)
    span_j = max(1, j_max - j_min + 1)
    bins = max(1, int(math.ceil(math.sqrt(max_cells))))

    bucketed: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    for cell, i, j in coords:
        bi = min(bins - 1, int(((i - i_min) / span_i) * bins))
        bj = min(bins - 1, int(((j - j_min) / span_j) * bins))
        bucketed.setdefault((bi, bj), []).append(cell)

    selected: List[Dict[str, Any]] = []
    selected_ids: set[Tuple[int, int]] = set()
    for key in sorted(bucketed.keys()):
        if len(selected) >= max_cells:
            break
        cell = weighted_choice(bucketed[key])
        cell_key = (int(cell["i"]), int(cell["j"]))
        selected.append(cell)
        selected_ids.add(cell_key)

    remaining = [
        cell for cell in cells_list
        if (int(cell.get("i", -1)), int(cell.get("j", -1))) not in selected_ids
    ]
    # Efraimidis-Spirakis weighted random priority, deterministic from seed.
    prioritized = []
    for cell in remaining:
        w = max(1e-6, float(cell.get("source_context_score", 1.0)))
        priority = rng.random() ** (1.0 / w)
        prioritized.append((priority, cell))
    prioritized.sort(key=lambda item: item[0], reverse=True)
    for _, cell in prioritized:
        if len(selected) >= max_cells:
            break
        selected.append(cell)
    return selected


def constrain_and_sample_source_cells(
    cells: Sequence[Dict[str, Any]],
    *,
    source_constraint_model: Dict[str, Any],
    static_context_snapshot: Optional[Dict[str, Any]],
    max_cells: int,
    random_seed: Any,
) -> List[Dict[str, Any]]:
    with_context = attach_static_context_to_cells(cells, static_context_snapshot=static_context_snapshot)
    filtered = cells_after_absolute_constraints(with_context, source_constraint_model)
    scored = score_cells_by_weighted_preferences(filtered, source_constraint_model)
    return weighted_spatial_sample_cells(scored, max_cells=max_cells, seed=random_seed)


# ---------------------------------------------------------------------------
# Reverse proposal model
# ---------------------------------------------------------------------------



def observation_location(observation_output: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    loc = observation_output.get("location")
    if not isinstance(loc, dict):
        return None
    lat = loc.get("latitude", loc.get("lat"))
    lon = loc.get("longitude", loc.get("lon"))
    try:
        if lat is None or lon is None:
            return None
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None



def observed_effect_score_by_name(observation_output: Dict[str, Any]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for item in observation_output.get("observed_effects") or []:
        if isinstance(item, dict) and item.get("name"):
            scores[str(item["name"])] = item_score(item, default=0.6)
    return scores



def possible_incidents(observation_output: Dict[str, Any], allowed_incidents: Sequence[str]) -> List[Dict[str, Any]]:
    allowed = set(allowed_incidents)
    result: List[Dict[str, Any]] = []
    for item in observation_output.get("possible_incidents") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("incident") or item.get("incident_type") or "").strip()
        if name in allowed:
            result.append({**item, "name": name, "score": item_score(item, default=0.6)})

    if not result:
        result = effect_implied_possible_incidents(observation_output, allowed_incidents)
        if result:
            observation_output.setdefault("hypothesis_proposal", {})["incident_source"] = "effect_implied_incident_prior"

    result.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return result



def get_report_time(observation_output: Dict[str, Any]) -> datetime:
    dt = parse_datetime(observation_output.get("report_date") or observation_output.get("time"))
    if dt is None:
        dt = datetime.now(timezone.utc)
    return floor_to_hour(dt)



def reverse_radius_km(effect_model: Dict[str, Any], *, lookback_hours: float, cell_km: float, max_radius_km: float) -> float:
    """Approximate reverse-support radius for one observed effect.

    This is intentionally conservative and grid-based. Network models are treated
    as Euclidean envelopes until a road/pedestrian graph implementation is plugged
    in downstream.
    """
    model_name = str(effect_model.get("model_name") or "")
    params = effect_model.get("parameters") if isinstance(effect_model.get("parameters"), dict) else {}

    def f(key: str, default: float) -> float:
        try:
            return float(params.get(key, default))
        except (TypeError, ValueError):
            return default

    if model_name == "field_anisotropic_kernel":
        radius = f("initial_radius_km", 0.5) + f("spread_speed_kmph", 3.0) * lookback_hours + 0.75 * f("decay_length_km", 8.0)
    elif model_name == "field_radial_decay":
        radius = f("initial_radius_km", 0.25) + f("spread_speed_kmph", 0.75) * lookback_hours + 0.75 * f("decay_length_km", 2.0)
    elif model_name in {"network_road_diffusion", "network_pedestrian_diffusion"}:
        speed = f("diffusion_speed_kmph", 10.0)
        max_hops = f("max_hops", 6.0)
        radius = max(2.0 * cell_km, speed * lookback_hours, cell_km * min(max_hops, 6.0))
    elif model_name == "local_static_presence":
        radius = f("radius_km", 0.5) + cell_km
    else:
        radius = 2.0 * cell_km

    return max(cell_km, min(float(max_radius_km), float(radius)))



def instantiate_particle_effect_models(
    template_models: Sequence[Dict[str, Any]],
    *,
    source_latitude: float,
    source_longitude: float,
    start_time: str,
    observed_effect_names: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    models: List[Dict[str, Any]] = []
    for model in template_models:
        if not isinstance(model, dict):
            continue
        effect = str(model.get("effect") or "")
        if observed_effect_names and effect not in observed_effect_names:
            continue
        models.append(
            bind_effect_model_runtime(
                model,
                source_latitude=source_latitude,
                source_longitude=source_longitude,
                start_time=start_time,
            )
        )
    return models



def proposal_weight(
    *,
    incident_score: float,
    effect_score: float,
    model_score: float,
    distance_km: float,
    radius_km: float,
    lookback_hours: float,
) -> float:
    radius_km = max(radius_km, 1e-6)
    distance_score = math.exp(-distance_km / radius_km)
    time_score = 1.0 / (1.0 + max(0.0, lookback_hours) / 6.0)
    return max(0.0, incident_score * effect_score * model_score * distance_score * time_score)



def normalize_particle_weights(particles: List[SourceHypothesisParticle]) -> List[SourceHypothesisParticle]:
    total = sum(p.weight for p in particles)
    if total <= 0:
        if not particles:
            return particles
        uniform = 1.0 / len(particles)
        for particle in particles:
            particle.weight = uniform
        return particles
    for particle in particles:
        particle.weight = particle.weight / total
    return particles




def select_top_spatially_uniform_particles(
    particles: Sequence[SourceHypothesisParticle],
    *,
    max_particles: int = 100,
    num_spatial_bins_per_axis: Optional[int] = None,
    normalize_weights_for_selected: bool = True,
) -> List[SourceHypothesisParticle]:
    """Keep high-weight particles while preserving spatial diversity."""
    max_particles = int(max_particles)
    if max_particles <= 0:
        return []

    best_by_cell: Dict[Tuple[int, int], SourceHypothesisParticle] = {}
    for particle in sorted(particles, key=lambda p: p.weight, reverse=True):
        region = particle.source_region or {}
        try:
            key = (int(region["i"]), int(region["j"]))
        except (KeyError, TypeError, ValueError):
            key = (hash(particle.particle_id), hash(particle.particle_id))
        if key not in best_by_cell:
            best_by_cell[key] = particle

    candidates = list(best_by_cell.values())
    if len(candidates) <= max_particles:
        selected = sorted(candidates, key=lambda p: p.weight, reverse=True)
        if normalize_weights_for_selected:
            normalize_particle_weights(selected)
        return selected

    coords: List[Tuple[SourceHypothesisParticle, int, int]] = []
    for particle in candidates:
        region = particle.source_region or {}
        try:
            coords.append((particle, int(region["i"]), int(region["j"])))
        except (KeyError, TypeError, ValueError):
            pass
    if not coords:
        selected = sorted(candidates, key=lambda p: p.weight, reverse=True)[:max_particles]
        if normalize_weights_for_selected:
            normalize_particle_weights(selected)
        return selected

    i_min = min(i for _, i, _ in coords)
    i_max = max(i for _, i, _ in coords)
    j_min = min(j for _, _, j in coords)
    j_max = max(j for _, _, j in coords)
    span_i = max(1, i_max - i_min + 1)
    span_j = max(1, j_max - j_min + 1)
    bins = num_spatial_bins_per_axis or max(1, int(math.ceil(math.sqrt(max_particles))))

    bucketed: Dict[Tuple[int, int], List[SourceHypothesisParticle]] = {}
    for particle, i, j in coords:
        bi = min(bins - 1, int(((i - i_min) / span_i) * bins))
        bj = min(bins - 1, int(((j - j_min) / span_j) * bins))
        bucketed.setdefault((bi, bj), []).append(particle)

    for bucket_particles in bucketed.values():
        bucket_particles.sort(key=lambda p: p.weight, reverse=True)

    selected: List[SourceHypothesisParticle] = []
    selected_ids: set[str] = set()
    buckets = sorted(bucketed.keys(), key=lambda key: bucketed[key][0].weight, reverse=True)

    # One representative per occupied bucket first.
    for key in buckets:
        if len(selected) >= max_particles:
            break
        p = bucketed[key][0]
        selected.append(p)
        selected_ids.add(p.particle_id)

    # Fill by global weight.
    for p in sorted(candidates, key=lambda p: p.weight, reverse=True):
        if len(selected) >= max_particles:
            break
        if p.particle_id not in selected_ids:
            selected.append(p)
            selected_ids.add(p.particle_id)

    selected.sort(key=lambda p: p.weight, reverse=True)
    if normalize_weights_for_selected:
        normalize_particle_weights(selected)
    return selected


def propose_particles_for_observation_model_output(
    observation_output: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    grid_config: Optional[GridConfig],
    prop_model_dir: str | Path,
    max_effect_models: int = 3,
    start_time_offsets_hours: Sequence[int] = (0, 1, 2, 4, 6),
    max_source_cells_per_effect: int = 12,
    max_particles_per_incident: int = 40,
    max_reverse_radius_km: float = 25.0,
    reuse_existing_prop_models: bool = True,
    force_regenerate_prop_models: bool = False,
    prop_model_backend: str = "heuristic",
    llm: Optional[Any] = None,
    prop_model_name: str = "heuristic",
    generic_propagation_template_type: Optional[str] = None,
    grid_server: Optional[GridServerClient] = None,
    source_constraint_model_dir: str | Path = DEFAULT_SOURCE_CONSTRAINT_MODEL_DIR,
    source_constraint_layer_schema_path: str | Path = DEFAULT_SOURCE_CONSTRAINT_LAYER_SCHEMA_PATH,
    source_constraint_backend: str = "heuristic",
    reuse_existing_source_constraint_models: bool = True,
    force_regenerate_source_constraint_models: bool = False,
    support_only_sensor_types: Sequence[str] = DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES,
    normalize_weights: bool = True,
    max_particles_total: Optional[int] = 100,
    spatially_distribute_particles: bool = True,
    max_raw_source_cells_per_effect: Optional[int] = 150,
    min_birth_incident_score: float = 0.20,
    max_birth_incident_types_per_observation: Optional[int] = 3,
    incident_model_cache: Optional[Dict[Any, Dict[str, Any]]] = None,
    source_constraint_model_cache: Optional[Dict[Any, Dict[str, Any]]] = None,
) -> List[SourceHypothesisParticle]:
    """Create many particles from one observation-model output."""
    if is_support_only_proposal_source(observation_output, support_only_sensor_types):
        log(
            f"Skipping particle proposal for support-only source "
            f"{observation_output.get('sensor_type')!r} in report "
            f"{observation_output.get('report_id')!r}."
        )
        return []

    obs_loc = observation_location(observation_output)
    if obs_loc is None:
        location_inference = observation_output.get("location_inference")
        if isinstance(location_inference, dict):
            log(
                f"Skipping particle proposal for report {observation_output.get('report_id')}: "
                f"no lat/lon location. location_inference={location_inference}"
            )
        else:
            log(
                f"Skipping particle proposal for report {observation_output.get('report_id')}: "
                "no lat/lon location. No text-location inference metadata was present, "
                "so the report likely had no coordinates and was not a text source, "
                "or location inference was disabled before observation-model output."
            )
        return []
    obs_lat, obs_lon = obs_loc

    if grid_config is None:
        grid_config = GridConfig.around_point(obs_lat, obs_lon)

    report_time = get_report_time(observation_output)
    effect_scores = observed_effect_score_by_name(observation_output)
    observed_effect_names = set(effect_scores)
    incident_items = possible_incidents(observation_output, allowed_incidents)
    if not incident_items:
        if observed_effect_names:
            log(
                f"Skipping particle proposal for report {observation_output.get('report_id')}: "
                f"observed effects {sorted(observed_effect_names)} did not imply any allowed incident labels."
            )
        else:
            model_diag = (observation_output.get("model") or {}).get("diagnostic") if isinstance(observation_output.get("model"), dict) else None
            if model_diag:
                log(
                    f"Skipping particle proposal for report {observation_output.get('report_id')}: "
                    f"no observed effects or incident labels. model_diagnostic={model_diag}"
                )
            else:
                log(
                    f"Skipping particle proposal for report {observation_output.get('report_id')}: "
                    "no observed effects or possible incidents."
                )
        observation_output.setdefault("hypothesis_proposal", {})["skipped_reason"] = "no_incident_candidates"
        return []

    # Limit weak multi-label expansion.  Keep labels above the configured
    # threshold, but fall back to the best labels when all scores are low so a
    # sparse observation can still birth hypotheses.
    try:
        min_score = float(min_birth_incident_score)
    except (TypeError, ValueError):
        min_score = 0.0
    filtered_incident_items = [item for item in incident_items if float(item.get("score", 0.0)) >= min_score]
    if not filtered_incident_items:
        filtered_incident_items = list(incident_items)
    if max_birth_incident_types_per_observation is not None and int(max_birth_incident_types_per_observation) > 0:
        filtered_incident_items = filtered_incident_items[: int(max_birth_incident_types_per_observation)]
    incident_items = filtered_incident_items

    proposal_diag = observation_output.setdefault("hypothesis_proposal", {})
    proposal_diag["birth_incident_types"] = [str(item.get("name")) for item in incident_items]
    proposal_diag["birth_incident_scores"] = {str(item.get("name")): float(item.get("score", 0.0)) for item in incident_items}
    proposal_diag["max_raw_source_cells_per_effect"] = max_raw_source_cells_per_effect
    proposal_diag["max_source_cells_per_effect"] = max_source_cells_per_effect

    static_context_snapshot = fetch_static_context_snapshot(grid_server)

    particle_by_key: Dict[Tuple[str, int, int, str], SourceHypothesisParticle] = {}

    for incident_item in incident_items:
        incident_type = str(incident_item["name"])
        incident_score = float(incident_item.get("score", 0.6))
        template_incident_type = str(generic_propagation_template_type or incident_type)
        incident_cache_key = (
            str(template_incident_type),
            str(Path(prop_model_dir)),
            str(prop_model_backend),
            int(max_effect_models),
            "generic" if generic_propagation_template_type else "specific",
        )
        if (
            incident_model_cache is not None
            and not force_regenerate_prop_models
            and incident_cache_key in incident_model_cache
        ):
            incident_model = incident_model_cache[incident_cache_key]
        else:
            incident_model = get_or_create_incident_propagation_model(
                incident_type,
                observation_output=observation_output,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
                output_dir=prop_model_dir,
                max_effect_models=max_effect_models,
                reuse_existing=reuse_existing_prop_models,
                force_regenerate=force_regenerate_prop_models,
                model_backend=prop_model_backend,
                llm=llm,
                model_name=prop_model_name,
                generic_template_incident_type=generic_propagation_template_type,
            )
            if incident_model_cache is not None and not force_regenerate_prop_models:
                incident_model_cache[incident_cache_key] = incident_model

        if generic_propagation_template_type:
            incident_model = ensure_generic_template_covers_observed_effects(
                incident_model,
                observed_effect_names=sorted(observed_effect_names),
                allowed_effects=allowed_effects,
                max_effect_models=max_effect_models,
            )
            proposal_diag["generic_propagation_template_type"] = str(generic_propagation_template_type)

        constraint_cache_key = (
            str(incident_type),
            str(Path(source_constraint_model_dir)),
            str(source_constraint_layer_schema_path),
            str(source_constraint_backend),
        )
        if (
            source_constraint_model_cache is not None
            and not force_regenerate_source_constraint_models
            and constraint_cache_key in source_constraint_model_cache
        ):
            source_constraint_model = source_constraint_model_cache[constraint_cache_key]
        else:
            source_constraint_model = get_or_create_source_constraint_model(
                incident_type,
                output_dir=source_constraint_model_dir,
                layer_schema_path=source_constraint_layer_schema_path,
                reuse_existing=reuse_existing_source_constraint_models,
                force_regenerate=force_regenerate_source_constraint_models,
                model_backend=source_constraint_backend,
                llm=llm,
                model_name=prop_model_name,
            )
            if source_constraint_model_cache is not None and not force_regenerate_source_constraint_models:
                source_constraint_model_cache[constraint_cache_key] = source_constraint_model

        template_models = [m for m in incident_model.get("effect_models", []) if isinstance(m, dict)]
        matching_models = [m for m in template_models if str(m.get("effect")) in observed_effect_names]
        if not matching_models:
            # If the incident was proposed by text/context but no emitted effect maps
            # to the template, still create a weak local proposal around the report.
            matching_models = template_models[:1]

        for lookback_hours in start_time_offsets_hours:
            start_time = iso_z(report_time - timedelta(hours=int(lookback_hours)))

            for model in matching_models:
                effect = str(model.get("effect") or "")
                effect_score = effect_scores.get(effect, 0.5)
                model_score = item_score(model, default=0.6)
                radius_km = reverse_radius_km(
                    model,
                    lookback_hours=float(lookback_hours),
                    cell_km=grid_config.cell_km,
                    max_radius_km=max_reverse_radius_km,
                )
                raw_source_cells = grid_config.cells_within_radius(
                    obs_lat,
                    obs_lon,
                    radius_km,
                    max_cells=max_raw_source_cells_per_effect,
                )
                proposal_diag["raw_source_cells_checked"] = int(proposal_diag.get("raw_source_cells_checked", 0)) + len(raw_source_cells)
                source_cells = constrain_and_sample_source_cells(
                    raw_source_cells,
                    source_constraint_model=source_constraint_model,
                    static_context_snapshot=static_context_snapshot,
                    max_cells=max_source_cells_per_effect,
                    random_seed=f"{observation_output.get('report_id')}|{incident_type}|{effect}|{lookback_hours}",
                )

                for cell in source_cells:
                    key = (incident_type, int(cell["i"]), int(cell["j"]), start_time)
                    source_context_score = max(0.05, min(1.0, float(cell.get("source_context_score", 1.0))))
                    raw_weight = source_context_score * proposal_weight(
                        incident_score=incident_score,
                        effect_score=effect_score,
                        model_score=model_score,
                        distance_km=float(cell["distance_km"]),
                        radius_km=radius_km,
                        lookback_hours=float(lookback_hours),
                    )

                    bound_models = instantiate_particle_effect_models(
                        template_models,
                        source_latitude=float(cell["latitude"]),
                        source_longitude=float(cell["longitude"]),
                        start_time=start_time,
                        observed_effect_names=observed_effect_names if observed_effect_names else None,
                    )
                    if not bound_models:
                        bound_models = instantiate_particle_effect_models(
                            template_models[:1],
                            source_latitude=float(cell["latitude"]),
                            source_longitude=float(cell["longitude"]),
                            start_time=start_time,
                            observed_effect_names=None,
                        )

                    theta = {
                        "template_path": incident_model.get("_loaded_from"),
                        "created_template_now": incident_model.get("_created_now", False),
                        "template_incident_type": incident_model.get("_template_incident_type", incident_type),
                        "used_for_incident_type": incident_type,
                        "generic_template": bool(incident_model.get("_generic_template")),
                        "effect_parameters": {
                            str(m.get("effect")): m.get("parameters", {}) for m in bound_models
                        },
                    }
                    particle_id = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"{observation_output.get('report_id')}|{incident_type}|{cell['i']}|{cell['j']}|{start_time}",
                        )
                    )
                    evidence = {
                        "report_id": observation_output.get("report_id"),
                        "sensor_id": observation_output.get("sensor_id"),
                        "sensor_type": observation_output.get("sensor_type"),
                        "observation_location": {"latitude": obs_lat, "longitude": obs_lon},
                        "incident_evidence": incident_item.get("evidence"),
                        "incident_score": incident_score,
                        "matched_effect": effect,
                        "effect_score": effect_score,
                        "reverse_radius_km": radius_km,
                        "distance_from_observation_km": float(cell["distance_km"]),
                        "lookback_hours": int(lookback_hours),
                        "source_context_score": source_context_score,
                        "source_static_context": cell.get("source_static_context", {}),
                        "source_context_evidence": cell.get("source_context_evidence", []),
                        "source_constraint_model": source_constraint_model.get("_loaded_from"),
                        "source_constraint_absolute_constraints": source_constraint_model.get("absolute_constraints", []),
                        "source_constraint_weighted_preferences": source_constraint_model.get("weighted_preferences", []),
                        "proposal_method": "grid_reverse_envelope_static_context",
                    }

                    if key in particle_by_key:
                        # Merge evidence from multiple matching effect models into the same particle.
                        existing = particle_by_key[key]
                        existing.weight += raw_weight
                        existing.evidence.setdefault("matched_effects", [])
                        existing.evidence["matched_effects"].append(evidence)
                    else:
                        particle_by_key[key] = SourceHypothesisParticle(
                            particle_id=particle_id,
                            incident_type=incident_type,
                            source_region={
                                "cell_id": cell["cell_id"],
                                "i": int(cell["i"]),
                                "j": int(cell["j"]),
                                "latitude": float(cell["latitude"]),
                                "longitude": float(cell["longitude"]),
                                "cell_km": float(cell["cell_km"]),
                                "source_context_score": source_context_score,
                                "static_context": cell.get("source_static_context", {}),
                            },
                            start_time=start_time,
                            propagation_parameters=theta,
                            effect_models=bound_models,
                            weight=raw_weight,
                            created_from_report_id=observation_output.get("report_id"),
                            observation_time=iso_z(report_time),
                            evidence={**evidence, "matched_effects": [evidence]},
                        )

        # Keep the top particles for each incident before moving on, so one
        # broad effect such as smoke does not explode the active set.
        incident_particles = [p for p in particle_by_key.values() if p.incident_type == incident_type]
        if len(incident_particles) > max_particles_per_incident:
            keep_ids = {
                p.particle_id
                for p in sorted(incident_particles, key=lambda p: p.weight, reverse=True)[:max_particles_per_incident]
            }
            particle_by_key = {
                key: p
                for key, p in particle_by_key.items()
                if p.incident_type != incident_type or p.particle_id in keep_ids
            }

    particles = sorted(particle_by_key.values(), key=lambda p: p.weight, reverse=True)

    if max_particles_total is not None and max_particles_total > 0:
        if spatially_distribute_particles:
            particles = select_top_spatially_uniform_particles(
                particles,
                max_particles=int(max_particles_total),
                normalize_weights_for_selected=False,
            )
        else:
            particles = particles[: int(max_particles_total)]

    if normalize_weights:
        normalize_particle_weights(particles)
    return particles


# ---------------------------------------------------------------------------
# Hypothesis manager
# ---------------------------------------------------------------------------


class HypothesisManager:
    """Maintains the active hypothesis set H_t."""

    def __init__(
        self,
        *,
        allowed_effects: Sequence[str],
        allowed_incidents: Sequence[str],
        grid_config: Optional[GridConfig],
        prop_model_dir: str | Path,
        max_active_particles: int = 500,
        max_effect_models: int = 3,
        prop_model_backend: str = "heuristic",
        llm: Optional[Any] = None,
        prop_model_name: str = "heuristic",
    ) -> None:
        self.allowed_effects = list(allowed_effects)
        self.allowed_incidents = list(allowed_incidents)
        self.grid_config = grid_config
        self.prop_model_dir = Path(prop_model_dir)
        self.max_active_particles = int(max_active_particles)
        self.max_effect_models = int(max_effect_models)
        self.prop_model_backend = prop_model_backend
        self.llm = llm
        self.prop_model_name = prop_model_name
        self.active_particles: Dict[str, SourceHypothesisParticle] = {}
        self._incident_model_cache: Dict[Any, Dict[str, Any]] = {}
        self._source_constraint_model_cache: Dict[Any, Dict[str, Any]] = {}

    def propose(self, observation_output: Dict[str, Any], **kwargs: Any) -> List[SourceHypothesisParticle]:
        kwargs.setdefault("incident_model_cache", self._incident_model_cache)
        kwargs.setdefault("source_constraint_model_cache", self._source_constraint_model_cache)
        return propose_particles_for_observation_model_output(
            observation_output,
            allowed_effects=self.allowed_effects,
            allowed_incidents=self.allowed_incidents,
            grid_config=self.grid_config,
            prop_model_dir=self.prop_model_dir,
            max_effect_models=self.max_effect_models,
            prop_model_backend=self.prop_model_backend,
            llm=self.llm,
            prop_model_name=self.prop_model_name,
            **kwargs,
        )

    def update(self, observation_output: Dict[str, Any], **kwargs: Any) -> List[SourceHypothesisParticle]:
        new_particles = self.propose(observation_output, **kwargs)
        for particle in new_particles:
            old = self.active_particles.get(particle.particle_id)
            if old is None or particle.weight > old.weight:
                self.active_particles[particle.particle_id] = particle

        # Prune to a spatially diverse active set. This prevents many
        # time-offset particles in the same cell from dominating the map.
        if len(self.active_particles) > self.max_active_particles:
            keep = select_top_spatially_uniform_particles(
                list(self.active_particles.values()),
                max_particles=self.max_active_particles,
                normalize_weights_for_selected=False,
            )
            normalize_particle_weights(keep)
            self.active_particles = {p.particle_id: p for p in keep}
        return new_particles

    def active_set(self) -> List[SourceHypothesisParticle]:
        return sorted(self.active_particles.values(), key=lambda p: p.weight, reverse=True)

    def save_active_set(self, path: str | Path) -> Path:
        payload = {
            "schema_version": "hypothesis_manager_state.v1",
            "num_particles": len(self.active_particles),
            "particles": [p.to_dict() for p in self.active_set()],
        }
        return write_json(path, payload, overwrite=True)


# ---------------------------------------------------------------------------
# Optional LangChain setup for propagation-model creation
# ---------------------------------------------------------------------------



def build_langchain_chatopenai_if_requested(
    *,
    backend: str,
    config_path: str | Path,
    model: str,
    temperature: float,
    fallback_to_heuristic: bool,
) -> Tuple[str, Optional[Any], str]:
    if backend != "langchain":
        return backend, None, "heuristic"
    try:
        from propagation_model_construction import build_langchain_chatopenai  # type: ignore

        llm = build_langchain_chatopenai(
            config_path=config_path,
            model=model,
            temperature=temperature,
        )
        return "langchain", llm, model
    except Exception as exc:
        if not fallback_to_heuristic:
            raise
        log(f"LLM unavailable for propagation-model creation ({exc}); falling back to heuristic.")
        return "heuristic", None, "heuristic"


# ---------------------------------------------------------------------------
# Main for batch development/testing
# ---------------------------------------------------------------------------



def main() -> int:
    # ------------------------------------------------------------------
    # Development settings: edit these values directly.
    # ------------------------------------------------------------------
    SCRIPT_DIR = Path(__file__).resolve().parent

    # Input: JSONL emitted by observation_model.py / full_pipeline.py.
    OBSERVATION_MODEL_OUTPUTS_PATH = Path("observation_model_outputs_stream.jsonl")
    if not OBSERVATION_MODEL_OUTPUTS_PATH.exists():
        # Useful when running this downloaded file in the sandbox or from the
        # same folder as the sample data.
        fallback = SCRIPT_DIR / "sample_observation_model_outputs.jsonl"
        if fallback.exists():
            OBSERVATION_MODEL_OUTPUTS_PATH = fallback

    EFFECTS_PATH = SCRIPT_DIR / "observation_effects.txt"
    INCIDENTS_PATH = SCRIPT_DIR / "filtered_incidents.txt"

    # Grid config should match server.py / visualization config.
    GRID_CONFIG_PATH = Path("detection/config.json")

    # Reusable incident propagation templates are stored here.
    PROP_MODEL_DIR = Path("detection/prop_models")

    # Output particles and active hypothesis state.
    PARTICLES_OUTPUT_PATH = Path("detection/hypotheses/proposed_particles.jsonl")
    ACTIVE_SET_OUTPUT_PATH = Path("detection/hypotheses/active_hypotheses.json")

    # Particle proposal controls.
    MAX_EFFECT_MODELS = 3
    MAX_ACTIVE_PARTICLES = 500
    MAX_SOURCE_CELLS_PER_EFFECT = 10
    MAX_PARTICLES_PER_INCIDENT = 30
    START_TIME_OFFSETS_HOURS = (0, 1, 2, 4, 6)
    MAX_REVERSE_RADIUS_KM = 25.0
    SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES = DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES

    # Propagation-model creation settings.
    # Existing incident-type templates are reused by default.
    PROP_MODEL_BACKEND = "heuristic"  # "heuristic" or "langchain"
    REUSE_EXISTING_PROP_MODELS = True
    FORCE_REGENERATE_PROP_MODELS = False

    # Same LLM config style as the rest of the pipeline, only used when
    # PROP_MODEL_BACKEND == "langchain" and an incident template is missing.
    CONFIG_PATH = Path("./config.json")
    LANGCHAIN_MODEL = "gpt-5.4"
    LANGCHAIN_TEMPERATURE = 0.0
    FALLBACK_TO_HEURISTIC_IF_LLM_UNAVAILABLE = True

    allowed_effects = load_vocabulary(EFFECTS_PATH)
    allowed_incidents = load_vocabulary(INCIDENTS_PATH)

    grid_config = load_grid_config_or_none(GRID_CONFIG_PATH)
    if grid_config is None:
        log(f"Grid config not found at {GRID_CONFIG_PATH}; using a local fallback grid around each observation.")

    effective_backend, llm, prop_model_name = build_langchain_chatopenai_if_requested(
        backend=PROP_MODEL_BACKEND,
        config_path=CONFIG_PATH,
        model=LANGCHAIN_MODEL,
        temperature=LANGCHAIN_TEMPERATURE,
        fallback_to_heuristic=FALLBACK_TO_HEURISTIC_IF_LLM_UNAVAILABLE,
    )

    manager = HypothesisManager(
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        grid_config=grid_config,
        prop_model_dir=PROP_MODEL_DIR,
        max_active_particles=MAX_ACTIVE_PARTICLES,
        max_effect_models=MAX_EFFECT_MODELS,
        prop_model_backend=effective_backend,
        llm=llm,
        prop_model_name=prop_model_name,
    )

    if PARTICLES_OUTPUT_PATH.exists():
        PARTICLES_OUTPUT_PATH.unlink()

    total_particles = 0
    total_outputs = 0
    for observation_output in iter_jsonl(OBSERVATION_MODEL_OUTPUTS_PATH):
        total_outputs += 1
        particles = manager.update(
            observation_output,
            start_time_offsets_hours=START_TIME_OFFSETS_HOURS,
            max_source_cells_per_effect=MAX_SOURCE_CELLS_PER_EFFECT,
            max_particles_per_incident=MAX_PARTICLES_PER_INCIDENT,
            max_reverse_radius_km=MAX_REVERSE_RADIUS_KM,
            reuse_existing_prop_models=REUSE_EXISTING_PROP_MODELS,
            force_regenerate_prop_models=FORCE_REGENERATE_PROP_MODELS,
        )
        append_jsonl(PARTICLES_OUTPUT_PATH, (p.to_dict() for p in particles))
        total_particles += len(particles)

    manager.save_active_set(ACTIVE_SET_OUTPUT_PATH)
    log(f"Processed {total_outputs} observation-model output(s).")
    log(f"Proposed {total_particles} particle(s).")
    log(f"Saved proposed particles to {PARTICLES_OUTPUT_PATH}")
    log(f"Saved active hypothesis set to {ACTIVE_SET_OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
