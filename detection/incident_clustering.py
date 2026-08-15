#!/usr/bin/env python3
"""Cluster weighted source-hypothesis particles into candidate incidents.

This module consumes the active hypothesis set maintained by
`hypothesis_proposal.py` and converts weighted particles into candidate
real-world incidents:

    Z_t = C_cluster(H_t)

Each candidate incident summarizes a mutually consistent group of particles:

    R_k = (c_hat, S_hat, tau_hat, A_hat(t), M_k, U_k)

where c_hat is the incident type, S_hat is the source-region summary, tau_hat is
an estimated start time, A_hat(t) is a lightweight aggregate affectedness/source
map, M_k is cluster mass, and U_k is the supporting evidence.

The implementation is intentionally dependency-light: it uses a small built-in
DBSCAN-style density clustering method for larger per-incident hypothesis sets
and pairwise compatibility merging for smaller sets. Incident-specific clustering
configuration is persisted under `detection/cluster_models/` and reused, similar
to incident-specific propagation templates.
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
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:  # package execution
    from detection.hypothesis_proposal import (  # type: ignore
        GridConfig,
        GridServerClient,
        SourceHypothesisParticle,
        haversine_km,
        iso_z,
        parse_datetime,
        write_json,
    )
except Exception:  # script/local execution
    from hypothesis_proposal import (  # type: ignore
        GridConfig,
        GridServerClient,
        SourceHypothesisParticle,
        haversine_km,
        iso_z,
        parse_datetime,
        write_json,
    )


DEFAULT_CLUSTER_MODEL_DIR = Path(__file__).resolve().parent / "cluster_models"
DEFAULT_INCIDENT_CLUSTER_LAYER = "candidate_incidents"


# ---------------------------------------------------------------------------
# Generic helpers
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


def particle_from_dict(value: Dict[str, Any]) -> SourceHypothesisParticle:
    """Rehydrate a SourceHypothesisParticle from saved JSON."""
    return SourceHypothesisParticle(
        particle_id=str(value.get("particle_id") or uuid.uuid4()),
        incident_type=str(value.get("incident_type") or "unknown"),
        source_region=value.get("source_region") if isinstance(value.get("source_region"), dict) else {},
        start_time=str(value.get("start_time") or ""),
        propagation_parameters=value.get("propagation_parameters") if isinstance(value.get("propagation_parameters"), dict) else {},
        effect_models=value.get("effect_models") if isinstance(value.get("effect_models"), list) else [],
        weight=float(value.get("weight") or 0.0),
        created_from_report_id=value.get("created_from_report_id"),
        observation_time=value.get("observation_time"),
        evidence=value.get("evidence") if isinstance(value.get("evidence"), dict) else {},
    )


def iter_active_particles(path: str | Path) -> Iterator[SourceHypothesisParticle]:
    payload = read_json(path)
    for item in payload.get("particles") or []:
        if isinstance(item, dict):
            yield particle_from_dict(item)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def particle_lat_lon(particle: SourceHypothesisParticle) -> Optional[Tuple[float, float]]:
    region = particle.source_region if isinstance(particle.source_region, dict) else {}
    lat = region.get("latitude", region.get("lat"))
    lon = region.get("longitude", region.get("lon"))
    try:
        if lat is None or lon is None:
            return None
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def particle_cell(particle: SourceHypothesisParticle) -> Optional[Tuple[int, int]]:
    region = particle.source_region if isinstance(particle.source_region, dict) else {}
    try:
        return int(region["i"]), int(region["j"])
    except (KeyError, TypeError, ValueError):
        return None


def particle_start_time(particle: SourceHypothesisParticle) -> Optional[datetime]:
    return parse_datetime(particle.start_time)


def effect_names(particle: SourceHypothesisParticle) -> set[str]:
    names: set[str] = set()
    for model in particle.effect_models or []:
        if isinstance(model, dict) and model.get("effect"):
            names.add(str(model["effect"]))
    ev = particle.evidence if isinstance(particle.evidence, dict) else {}
    if ev.get("matched_effect"):
        names.add(str(ev["matched_effect"]))
    for item in ev.get("matched_effects") or []:
        if isinstance(item, dict) and item.get("matched_effect"):
            names.add(str(item["matched_effect"]))
    return names


def supporting_report_ids(particle: SourceHypothesisParticle) -> set[str]:
    ev = particle.evidence if isinstance(particle.evidence, dict) else {}
    ids = set()
    for key in ("report_id", "created_from_report_id"):
        value = ev.get(key) or getattr(particle, key, None)
        if value:
            ids.add(str(value))
    for item in ev.get("matched_effects") or []:
        if isinstance(item, dict) and item.get("report_id"):
            ids.add(str(item["report_id"]))
    return ids


def supporting_sensor_types(particle: SourceHypothesisParticle) -> set[str]:
    ev = particle.evidence if isinstance(particle.evidence, dict) else {}
    values = set()
    if ev.get("sensor_type"):
        values.add(str(ev["sensor_type"]))
    for item in ev.get("matched_effects") or []:
        if isinstance(item, dict) and item.get("sensor_type"):
            values.add(str(item["sensor_type"]))
    return values


def weighted_mean(values: Sequence[float], weights: Sequence[float], *, default: float = 0.0) -> float:
    denom = sum(max(0.0, float(w)) for w in weights)
    if denom <= 0:
        return default
    return sum(float(v) * max(0.0, float(w)) for v, w in zip(values, weights)) / denom


def weighted_datetime_mean(datetimes: Sequence[datetime], weights: Sequence[float]) -> Optional[datetime]:
    if not datetimes:
        return None
    timestamps = [dt.astimezone(timezone.utc).timestamp() for dt in datetimes]
    mean_ts = weighted_mean(timestamps, weights, default=timestamps[0])
    return datetime.fromtimestamp(mean_ts, tz=timezone.utc)


def hours_between(a: datetime, b: datetime) -> float:
    return abs((a.astimezone(timezone.utc) - b.astimezone(timezone.utc)).total_seconds()) / 3600.0


# ---------------------------------------------------------------------------
# Incident-specific clustering model construction/persistence
# ---------------------------------------------------------------------------


def clustering_model_path(output_dir: str | Path, incident_type: str) -> Path:
    return Path(output_dir) / f"{slugify(incident_type)}_clustering_model.json"


def default_clustering_model(incident_type: str) -> Dict[str, Any]:
    """Return a reusable incident-specific clustering configuration."""
    normalized = str(incident_type or "").strip().lower()

    # Field-like incidents tolerate larger source uncertainty and emphasize
    # spatial affectedness/effect overlap. Network/crowd incidents use tighter
    # spatial thresholds because the source is usually localized to roads/places.
    if normalized in {"wildfire", "fire"}:
        spatial_scale_km = 8.0
        spatial_eps_km = 10.0
        time_scale_hours = 6.0
        dbscan_eps = 1.05
        mass_active = 0.18
        affectedness_radius_km = 5.0
        weights = {"space": 0.45, "time": 0.25, "effects": 0.25, "evidence": 0.05}
        rationale = "Wildfire/fire clusters emphasize spatial field overlap and shared smoke/fire effects."
    elif normalized in {"road vehicle accident", "road closure"}:
        spatial_scale_km = 3.0
        spatial_eps_km = 4.0
        time_scale_hours = 3.0
        dbscan_eps = 0.95
        mass_active = 0.14
        affectedness_radius_km = 2.0
        weights = {"space": 0.55, "time": 0.25, "effects": 0.10, "evidence": 0.10}
        rationale = "Road incidents emphasize source proximity; this is a Euclidean proxy for road-network distance."
    elif normalized in {"civil protest", "demonstration", "active shooter situation", "dangerous person threat", "terrorist incident", "bomb threat"}:
        spatial_scale_km = 2.5
        spatial_eps_km = 3.5
        time_scale_hours = 2.0
        dbscan_eps = 0.95
        mass_active = 0.16
        affectedness_radius_km = 1.5
        weights = {"space": 0.50, "time": 0.30, "effects": 0.15, "evidence": 0.05}
        rationale = "Localized public-safety/social incidents emphasize tight source and time consistency."
    elif normalized == "flood":
        spatial_scale_km = 6.0
        spatial_eps_km = 8.0
        time_scale_hours = 5.0
        dbscan_eps = 1.05
        mass_active = 0.17
        affectedness_radius_km = 4.0
        weights = {"space": 0.45, "time": 0.25, "effects": 0.25, "evidence": 0.05}
        rationale = "Flooding can produce broader fields but still benefits from spatial coherence."
    else:
        spatial_scale_km = 4.0
        spatial_eps_km = 5.0
        time_scale_hours = 4.0
        dbscan_eps = 1.0
        mass_active = 0.18
        affectedness_radius_km = 2.5
        weights = {"space": 0.50, "time": 0.25, "effects": 0.20, "evidence": 0.05}
        rationale = "Generic incident clustering uses balanced space/time/effect compatibility."

    return {
        "schema_version": "incident_clustering_model.v1",
        "incident_type": incident_type,
        "template_scope": "incident_type",
        "distance_function": {
            "name": "weighted_incident_distance",
            "weights": weights,
            "spatial_scale_km": spatial_scale_km,
            "spatial_eps_km": spatial_eps_km,
            "time_scale_hours": time_scale_hours,
            "effect_overlap": "jaccard",
            "evidence_overlap": "supporting_report_jaccard",
            "network_distance_status": "euclidean_proxy_until_network_adapter_is_available",
        },
        "large_set_threshold": 25,
        "dbscan": {
            "eps": dbscan_eps,
            "min_samples": 3,
        },
        "pairwise_merging": {
            "compatibility_threshold": dbscan_eps,
            "min_cluster_mass": 0.015,
        },
        "summary": {
            "affectedness_radius_km": affectedness_radius_km,
            "max_affectedness_cells": 60,
        },
        "stability": {
            "hypothesized_mass_threshold": max(0.02, mass_active * 0.35),
            "active_mass_threshold": mass_active,
            "active_min_updates": 3,
            "active_min_recent_support": 2,
            "decay_ratio": 0.55,
            "reject_mass_threshold": 0.005,
            "max_unmatched_updates_before_ended": 3,
        },
        "constructor": {
            "backend": "heuristic",
            "rationale": rationale,
        },
    }


def get_or_create_incident_clustering_model(
    incident_type: str,
    *,
    output_dir: str | Path = DEFAULT_CLUSTER_MODEL_DIR,
    reuse_existing: bool = True,
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    path = clustering_model_path(output_dir, incident_type)
    if path.exists() and reuse_existing and not force_regenerate:
        model = read_json(path)
        model["_loaded_from"] = str(path)
        model["_created_now"] = False
        return model

    model = default_clustering_model(incident_type)
    write_json(path, model, overwrite=True)
    model["_loaded_from"] = str(path)
    model["_created_now"] = True
    log(f"Saved incident clustering model: {path}")
    return model


# ---------------------------------------------------------------------------
# Particle distance and clustering algorithms
# ---------------------------------------------------------------------------


def jaccard_distance(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.5
    union = a | b
    if not union:
        return 0.0
    return 1.0 - (len(a & b) / len(union))


def particle_distance(p1: SourceHypothesisParticle, p2: SourceHypothesisParticle, model: Dict[str, Any]) -> float:
    if p1.incident_type != p2.incident_type:
        return float("inf")

    distance_cfg = model.get("distance_function") if isinstance(model.get("distance_function"), dict) else {}
    weights = distance_cfg.get("weights") if isinstance(distance_cfg.get("weights"), dict) else {}

    w_space = safe_float(weights.get("space"), 0.5)
    w_time = safe_float(weights.get("time"), 0.25)
    w_effects = safe_float(weights.get("effects"), 0.2)
    w_evidence = safe_float(weights.get("evidence"), 0.05)

    loc1 = particle_lat_lon(p1)
    loc2 = particle_lat_lon(p2)
    if loc1 is None or loc2 is None:
        spatial = 1.0
    else:
        d_km = haversine_km(loc1[0], loc1[1], loc2[0], loc2[1])
        spatial_scale = max(0.1, safe_float(distance_cfg.get("spatial_scale_km"), 5.0))
        spatial = min(3.0, d_km / spatial_scale)

    t1 = particle_start_time(p1)
    t2 = particle_start_time(p2)
    if t1 is None or t2 is None:
        temporal = 1.0
    else:
        time_scale = max(0.1, safe_float(distance_cfg.get("time_scale_hours"), 4.0))
        temporal = min(3.0, hours_between(t1, t2) / time_scale)

    effect_dist = jaccard_distance(effect_names(p1), effect_names(p2))
    evidence_dist = jaccard_distance(supporting_report_ids(p1), supporting_report_ids(p2))

    denom = max(1e-9, w_space + w_time + w_effects + w_evidence)
    return (w_space * spatial + w_time * temporal + w_effects * effect_dist + w_evidence * evidence_dist) / denom


def pairwise_compatibility_clusters(particles: Sequence[SourceHypothesisParticle], model: Dict[str, Any]) -> List[List[SourceHypothesisParticle]]:
    n = len(particles)
    if n == 0:
        return []
    threshold = safe_float(
        ((model.get("pairwise_merging") or {}).get("compatibility_threshold") if isinstance(model.get("pairwise_merging"), dict) else None),
        safe_float((model.get("dbscan") or {}).get("eps") if isinstance(model.get("dbscan"), dict) else None, 1.0),
    )
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if particle_distance(particles[i], particles[j], model) <= threshold:
                union(i, j)

    groups: Dict[int, List[SourceHypothesisParticle]] = {}
    for idx, particle in enumerate(particles):
        groups.setdefault(find(idx), []).append(particle)
    return list(groups.values())


def dbscan_clusters(particles: Sequence[SourceHypothesisParticle], model: Dict[str, Any]) -> List[List[SourceHypothesisParticle]]:
    """Small DBSCAN implementation over the incident-specific particle distance."""
    n = len(particles)
    if n == 0:
        return []
    dbscan_cfg = model.get("dbscan") if isinstance(model.get("dbscan"), dict) else {}
    eps = safe_float(dbscan_cfg.get("eps"), 1.0)
    min_samples = max(1, int(safe_float(dbscan_cfg.get("min_samples"), 3)))

    neighbors: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            if i == j:
                d = 0.0
            else:
                d = particle_distance(particles[i], particles[j], model)
            if d <= eps:
                neighbors[i].append(j)
                if i != j:
                    neighbors[j].append(i)

    UNVISITED = -99
    NOISE = -1
    labels = [UNVISITED] * n
    cluster_id = 0

    for i in range(n):
        if labels[i] != UNVISITED:
            continue
        if len(neighbors[i]) < min_samples:
            labels[i] = NOISE
            continue

        labels[i] = cluster_id
        seeds = list(neighbors[i])
        seed_pos = 0
        while seed_pos < len(seeds):
            j = seeds[seed_pos]
            seed_pos += 1
            if labels[j] == NOISE:
                labels[j] = cluster_id
            if labels[j] != UNVISITED:
                continue
            labels[j] = cluster_id
            if len(neighbors[j]) >= min_samples:
                for nb in neighbors[j]:
                    if nb not in seeds:
                        seeds.append(nb)
        cluster_id += 1

    groups: Dict[int, List[SourceHypothesisParticle]] = {}
    noise: List[SourceHypothesisParticle] = []
    for idx, label in enumerate(labels):
        if label == NOISE:
            noise.append(particles[idx])
        else:
            groups.setdefault(label, []).append(particles[idx])

    clusters = list(groups.values())
    # Treat high-weight DBSCAN noise points as singletons rather than silently
    # losing them; stability rules can reject them later if they do not persist.
    for particle in noise:
        if particle.weight > 0:
            clusters.append([particle])
    return clusters


def cluster_particles_by_incident(
    particles: Sequence[SourceHypothesisParticle],
    *,
    cluster_model_dir: str | Path = DEFAULT_CLUSTER_MODEL_DIR,
    reuse_existing_models: bool = True,
    force_regenerate_models: bool = False,
) -> List[Tuple[List[SourceHypothesisParticle], Dict[str, Any]]]:
    by_incident: Dict[str, List[SourceHypothesisParticle]] = {}
    for particle in particles:
        if particle.weight <= 0:
            continue
        by_incident.setdefault(particle.incident_type, []).append(particle)

    all_clusters: List[Tuple[List[SourceHypothesisParticle], Dict[str, Any]]] = []
    for incident_type, incident_particles in by_incident.items():
        model = get_or_create_incident_clustering_model(
            incident_type,
            output_dir=cluster_model_dir,
            reuse_existing=reuse_existing_models,
            force_regenerate=force_regenerate_models,
        )
        large_threshold = int(safe_float(model.get("large_set_threshold"), 25))
        if len(incident_particles) >= large_threshold:
            clusters = dbscan_clusters(incident_particles, model)
            algorithm = "density_dbscan"
        else:
            clusters = pairwise_compatibility_clusters(incident_particles, model)
            algorithm = "pairwise_compatibility_merging"

        for cluster in clusters:
            if not cluster:
                continue
            cluster_model = dict(model)
            cluster_model["_algorithm_used"] = algorithm
            all_clusters.append((cluster, cluster_model))
    return all_clusters


# ---------------------------------------------------------------------------
# Candidate incident summaries and temporal stability tracking
# ---------------------------------------------------------------------------


@dataclass
class CandidateIncident:
    candidate_id: str
    incident_type: str
    state: str
    source_region_summary: Dict[str, Any]
    estimated_start_time: str
    affectedness_map: List[Dict[str, Any]]
    cluster_mass: float
    supporting_evidence: Dict[str, Any]
    member_particle_ids: List[str]
    stability: Dict[str, Any]
    clustering_model: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def summarize_source_region(particles: Sequence[SourceHypothesisParticle], grid_config: Optional[GridConfig]) -> Dict[str, Any]:
    locs = [(p, particle_lat_lon(p)) for p in particles]
    locs = [(p, loc) for p, loc in locs if loc is not None]
    weights = [max(0.0, float(p.weight)) for p, _ in locs]
    if not locs:
        return {"latitude": None, "longitude": None, "cells": []}

    lats = [float(loc[0]) for _, loc in locs]
    lons = [float(loc[1]) for _, loc in locs]
    centroid_lat = weighted_mean(lats, weights, default=sum(lats) / len(lats))
    centroid_lon = weighted_mean(lons, weights, default=sum(lons) / len(lons))

    cells: Dict[str, Dict[str, Any]] = {}
    for p, loc in locs:
        region = p.source_region if isinstance(p.source_region, dict) else {}
        key = str(region.get("cell_id") or f"{region.get('i')}_{region.get('j')}")
        if key not in cells:
            cells[key] = {
                "cell_id": key,
                "i": region.get("i"),
                "j": region.get("j"),
                "latitude": loc[0],
                "longitude": loc[1],
                "mass": 0.0,
                "num_particles": 0,
            }
        cells[key]["mass"] += max(0.0, float(p.weight))
        cells[key]["num_particles"] += 1

    top_cells = sorted(cells.values(), key=lambda item: float(item.get("mass", 0.0)), reverse=True)[:50]
    centroid_index = None
    if grid_config is not None and centroid_lat is not None and centroid_lon is not None:
        try:
            i, j = grid_config.latlon_to_index(centroid_lat, centroid_lon, clamp=True)
            centroid_index = {"i": i, "j": j, "cell_id": f"{i}_{j}"}
        except Exception:
            centroid_index = None

    return {
        "latitude": centroid_lat,
        "longitude": centroid_lon,
        "centroid_cell": centroid_index,
        "bbox": {
            "lat_min": min(lats),
            "lat_max": max(lats),
            "lon_min": min(lons),
            "lon_max": max(lons),
        },
        "cells": top_cells,
    }


def summarize_start_time(particles: Sequence[SourceHypothesisParticle]) -> str:
    dts: List[datetime] = []
    weights: List[float] = []
    for p in particles:
        dt = particle_start_time(p)
        if dt is not None:
            dts.append(dt)
            weights.append(max(0.0, float(p.weight)))
    mean_dt = weighted_datetime_mean(dts, weights)
    if mean_dt is None:
        return ""
    # Round to the hour for consistency with hypothesis start times.
    mean_dt = mean_dt.replace(minute=0, second=0, microsecond=0)
    return iso_z(mean_dt)


def aggregate_affectedness_map(
    particles: Sequence[SourceHypothesisParticle],
    *,
    model: Dict[str, Any],
    grid_config: Optional[GridConfig],
) -> List[Dict[str, Any]]:
    """Create a compact aggregate affectedness/source map for display/output.

    For now, this aggregates the weighted source cells from member hypotheses.
    The model carries an affectedness radius for future expansion into propagated
    fields, but using source cells keeps the visualization readable.
    """
    summary_cfg = model.get("summary") if isinstance(model.get("summary"), dict) else {}
    max_cells = int(max(1, safe_float(summary_cfg.get("max_affectedness_cells"), 60)))

    by_cell: Dict[str, Dict[str, Any]] = {}
    for p in particles:
        region = p.source_region if isinstance(p.source_region, dict) else {}
        cell = particle_cell(p)
        loc = particle_lat_lon(p)
        if cell is None or loc is None:
            continue
        i, j = cell
        key = f"{i}_{j}"
        if key not in by_cell:
            by_cell[key] = {
                "cell_id": key,
                "i": i,
                "j": j,
                "latitude": loc[0],
                "longitude": loc[1],
                "coverage": 0.0,
                "num_particles": 0,
            }
        by_cell[key]["coverage"] += max(0.0, float(p.weight))
        by_cell[key]["num_particles"] += 1

    cells = sorted(by_cell.values(), key=lambda item: float(item.get("coverage", 0.0)), reverse=True)[:max_cells]
    max_cov = max((float(c.get("coverage", 0.0)) for c in cells), default=0.0)
    if max_cov > 0:
        for cell in cells:
            cell["coverage_normalized"] = clamp01(float(cell.get("coverage", 0.0)) / max_cov)
    return cells


def summarize_supporting_evidence(particles: Sequence[SourceHypothesisParticle]) -> Dict[str, Any]:
    report_ids: set[str] = set()
    sensor_ids: set[str] = set()
    sensor_types: set[str] = set()
    effects: set[str] = set()
    observation_locations: List[Dict[str, float]] = []
    observation_times: set[str] = set()

    for p in particles:
        ev = p.evidence if isinstance(p.evidence, dict) else {}
        report_ids |= supporting_report_ids(p)
        for value in [getattr(p, "observation_time", None), ev.get("observation_time"), ev.get("report_date"), ev.get("timestamp")]:
            dt = parse_datetime(value)
            if dt is not None:
                observation_times.add(iso_z(dt))
        for item in ev.get("matched_effects") or []:
            if isinstance(item, dict):
                for value in [item.get("observation_time"), item.get("report_date"), item.get("timestamp")]:
                    dt = parse_datetime(value)
                    if dt is not None:
                        observation_times.add(iso_z(dt))
        if ev.get("sensor_id"):
            sensor_ids.add(str(ev["sensor_id"]))
        sensor_types |= supporting_sensor_types(p)
        effects |= effect_names(p)
        loc = ev.get("observation_location")
        if isinstance(loc, dict):
            try:
                observation_locations.append({"latitude": float(loc["latitude"]), "longitude": float(loc["longitude"])})
            except (KeyError, TypeError, ValueError):
                pass

    return {
        "report_ids": sorted(report_ids),
        "num_reports": len(report_ids),
        "sensor_ids": sorted(sensor_ids),
        "sensor_types": sorted(sensor_types),
        "effects": sorted(effects),
        "observation_locations": observation_locations[:25],
        "observation_times": sorted(observation_times),
        "earliest_observation_time": min(observation_times) if observation_times else None,
        "latest_observation_time": max(observation_times) if observation_times else None,
    }


def stable_candidate_seed(incident_type: str, source_summary: Dict[str, Any], start_time: str) -> str:
    centroid = source_summary.get("centroid_cell") if isinstance(source_summary.get("centroid_cell"), dict) else None
    if centroid:
        loc_key = centroid.get("cell_id") or f"{centroid.get('i')}_{centroid.get('j')}"
    else:
        lat = safe_float(source_summary.get("latitude"), 0.0)
        lon = safe_float(source_summary.get("longitude"), 0.0)
        loc_key = f"{round(lat, 3)}_{round(lon, 3)}"
    return f"{incident_type}|{loc_key}|{start_time}"


def make_candidate_from_cluster(
    particles: Sequence[SourceHypothesisParticle],
    *,
    model: Dict[str, Any],
    grid_config: Optional[GridConfig],
    current_time: Optional[datetime] = None,
) -> CandidateIncident:
    incident_type = particles[0].incident_type if particles else "unknown"
    mass = sum(max(0.0, float(p.weight)) for p in particles)
    source_summary = summarize_source_region(particles, grid_config)
    start_time = summarize_start_time(particles)
    affectedness = aggregate_affectedness_map(particles, model=model, grid_config=grid_config)
    support = summarize_supporting_evidence(particles)
    candidate_id = str(uuid.uuid5(uuid.NAMESPACE_URL, stable_candidate_seed(incident_type, source_summary, start_time)))
    now = current_time or datetime.now(timezone.utc)

    return CandidateIncident(
        candidate_id=candidate_id,
        incident_type=incident_type,
        state="hypothesized",
        source_region_summary=source_summary,
        estimated_start_time=start_time,
        affectedness_map=affectedness,
        cluster_mass=mass,
        supporting_evidence=support,
        member_particle_ids=[p.particle_id for p in particles],
        stability={
            "age_updates": 1,
            "last_seen_update": 0,
            "recent_support_count": support.get("num_reports", 0),
            "mass_history": [mass],
            "state_reason": "new_cluster",
        },
        clustering_model={
            "path": model.get("_loaded_from"),
            "algorithm": model.get("_algorithm_used"),
            "distance_function": (model.get("distance_function") or {}).get("name"),
        },
        updated_at=iso_z(now),
    )


def candidate_distance(a: CandidateIncident, b: CandidateIncident, model: Dict[str, Any]) -> float:
    if a.incident_type != b.incident_type:
        return float("inf")
    cfg = model.get("distance_function") if isinstance(model.get("distance_function"), dict) else {}
    spatial_scale = max(0.1, safe_float(cfg.get("spatial_scale_km"), 5.0))
    time_scale = max(0.1, safe_float(cfg.get("time_scale_hours"), 4.0))

    alat = a.source_region_summary.get("latitude")
    alon = a.source_region_summary.get("longitude")
    blat = b.source_region_summary.get("latitude")
    blon = b.source_region_summary.get("longitude")
    if alat is None or alon is None or blat is None or blon is None:
        spatial = 1.0
    else:
        spatial = haversine_km(float(alat), float(alon), float(blat), float(blon)) / spatial_scale

    at = parse_datetime(a.estimated_start_time)
    bt = parse_datetime(b.estimated_start_time)
    if at is None or bt is None:
        temporal = 1.0
    else:
        temporal = hours_between(at, bt) / time_scale

    return 0.7 * spatial + 0.3 * temporal


class IncidentClusterTracker:
    """Tracks candidate incidents over time and assigns stability states."""

    def __init__(
        self,
        *,
        grid_config: Optional[GridConfig],
        cluster_model_dir: str | Path = DEFAULT_CLUSTER_MODEL_DIR,
        max_candidates: int = 25,
        reuse_existing_models: bool = True,
        force_regenerate_models: bool = False,
    ) -> None:
        self.grid_config = grid_config
        self.cluster_model_dir = Path(cluster_model_dir)
        self.max_candidates = int(max_candidates)
        self.reuse_existing_models = bool(reuse_existing_models)
        self.force_regenerate_models = bool(force_regenerate_models)
        self.candidates: Dict[str, CandidateIncident] = {}
        self.update_index = 0

    def cluster_active_particles(
        self,
        particles: Sequence[SourceHypothesisParticle],
        *,
        current_time: Optional[datetime] = None,
    ) -> List[CandidateIncident]:
        clusters_with_models = cluster_particles_by_incident(
            particles,
            cluster_model_dir=self.cluster_model_dir,
            reuse_existing_models=self.reuse_existing_models,
            force_regenerate_models=self.force_regenerate_models,
        )
        candidates = [
            make_candidate_from_cluster(cluster, model=model, grid_config=self.grid_config, current_time=current_time)
            for cluster, model in clusters_with_models
        ]
        candidates.sort(key=lambda c: c.cluster_mass, reverse=True)
        return candidates

    def _match_previous(self, candidate: CandidateIncident) -> Optional[CandidateIncident]:
        model = get_or_create_incident_clustering_model(
            candidate.incident_type,
            output_dir=self.cluster_model_dir,
            reuse_existing=True,
            force_regenerate=False,
        )
        threshold = safe_float((model.get("dbscan") or {}).get("eps") if isinstance(model.get("dbscan"), dict) else None, 1.0)
        best: Optional[CandidateIncident] = None
        best_dist = float("inf")
        for previous in self.candidates.values():
            if previous.incident_type != candidate.incident_type:
                continue
            dist = candidate_distance(candidate, previous, model)
            if dist < best_dist:
                best_dist = dist
                best = previous
        if best is not None and best_dist <= threshold:
            return best
        return None

    def _candidate_match_threshold(self, incident_type: str) -> float:
        """Return the candidate-level merge/match threshold for an incident type."""
        model = get_or_create_incident_clustering_model(
            incident_type,
            output_dir=self.cluster_model_dir,
            reuse_existing=True,
            force_regenerate=False,
        )
        dbscan_cfg = model.get("dbscan") if isinstance(model.get("dbscan"), dict) else {}
        pairwise_cfg = model.get("pairwise_merging") if isinstance(model.get("pairwise_merging"), dict) else {}
        return safe_float(pairwise_cfg.get("compatibility_threshold"), safe_float(dbscan_cfg.get("eps"), 1.0))

    def _match_current_candidate(
        self,
        candidate: CandidateIncident,
        current_candidates: Dict[str, CandidateIncident],
    ) -> Optional[CandidateIncident]:
        """Find a compatible candidate already formed in this update.

        This is a second-pass guard against duplicate clusters in the same area.
        It lets newly generated particle groups be absorbed into an existing
        candidate incident instead of appearing as a parallel incident overlay.
        """
        if not current_candidates:
            return None
        model = get_or_create_incident_clustering_model(
            candidate.incident_type,
            output_dir=self.cluster_model_dir,
            reuse_existing=True,
            force_regenerate=False,
        )
        threshold = self._candidate_match_threshold(candidate.incident_type)
        best: Optional[CandidateIncident] = None
        best_dist = float("inf")
        for existing in current_candidates.values():
            if existing.incident_type != candidate.incident_type:
                continue
            dist = candidate_distance(candidate, existing, model)
            if dist < best_dist:
                best_dist = dist
                best = existing
        if best is not None and best_dist <= threshold:
            return best
        return None

    def _merge_cell_maps(
        self,
        cell_lists: Sequence[Sequence[Dict[str, Any]]],
        *,
        value_key: str,
        max_cells: int,
    ) -> List[Dict[str, Any]]:
        """Merge candidate cell summaries by cell id and renormalize."""
        by_cell: Dict[str, Dict[str, Any]] = {}
        for cells in cell_lists:
            for cell in cells or []:
                if not isinstance(cell, dict):
                    continue
                key = str(cell.get("cell_id") or f"{cell.get('i')}_{cell.get('j')}")
                if key in {"None_None", "_"}:
                    continue
                if key not in by_cell:
                    by_cell[key] = {
                        "cell_id": key,
                        "i": cell.get("i"),
                        "j": cell.get("j"),
                        "latitude": cell.get("latitude"),
                        "longitude": cell.get("longitude"),
                        value_key: 0.0,
                        "num_particles": 0,
                    }
                value = safe_float(
                    cell.get(value_key),
                    safe_float(cell.get("coverage"), safe_float(cell.get("mass"), safe_float(cell.get("coverage_normalized"), 1.0))),
                )
                by_cell[key][value_key] = safe_float(by_cell[key].get(value_key), 0.0) + max(0.0, value)
                by_cell[key]["num_particles"] = int(safe_float(by_cell[key].get("num_particles"), 0.0)) + int(max(1, safe_float(cell.get("num_particles"), 1.0)))
        merged = sorted(by_cell.values(), key=lambda item: safe_float(item.get(value_key)), reverse=True)[: max(1, int(max_cells))]
        max_value = max((safe_float(c.get(value_key), 0.0) for c in merged), default=0.0)
        if max_value > 0:
            for cell in merged:
                cell["coverage_normalized"] = clamp01(safe_float(cell.get(value_key), 0.0) / max_value)
        return merged

    def _merge_source_summaries(self, candidates: Sequence[CandidateIncident]) -> Dict[str, Any]:
        masses = [max(0.0, safe_float(c.cluster_mass, 0.0)) for c in candidates]
        lats: List[float] = []
        lons: List[float] = []
        weights: List[float] = []
        bboxes: List[Dict[str, Any]] = []
        cell_lists: List[Sequence[Dict[str, Any]]] = []
        for candidate, mass in zip(candidates, masses):
            summary = candidate.source_region_summary if isinstance(candidate.source_region_summary, dict) else {}
            lat = summary.get("latitude")
            lon = summary.get("longitude")
            try:
                if lat is not None and lon is not None:
                    lats.append(float(lat))
                    lons.append(float(lon))
                    weights.append(max(0.001, mass))
            except (TypeError, ValueError):
                pass
            bbox = summary.get("bbox")
            if isinstance(bbox, dict):
                bboxes.append(bbox)
            cells = summary.get("cells")
            if isinstance(cells, list):
                cell_lists.append(cells)

        if lats and lons:
            centroid_lat = weighted_mean(lats, weights, default=sum(lats) / len(lats))
            centroid_lon = weighted_mean(lons, weights, default=sum(lons) / len(lons))
        else:
            centroid_lat = centroid_lon = None

        centroid_index = None
        if self.grid_config is not None and centroid_lat is not None and centroid_lon is not None:
            try:
                i, j = self.grid_config.latlon_to_index(float(centroid_lat), float(centroid_lon), clamp=True)
                centroid_index = {"i": i, "j": j, "cell_id": f"{i}_{j}"}
            except Exception:
                centroid_index = None

        out: Dict[str, Any] = {
            "latitude": centroid_lat,
            "longitude": centroid_lon,
            "centroid_cell": centroid_index,
            "cells": self._merge_cell_maps(cell_lists, value_key="mass", max_cells=50),
        }
        if bboxes:
            lat_mins = [safe_float(b.get("lat_min"), float("nan")) for b in bboxes if b.get("lat_min") is not None]
            lat_maxs = [safe_float(b.get("lat_max"), float("nan")) for b in bboxes if b.get("lat_max") is not None]
            lon_mins = [safe_float(b.get("lon_min"), float("nan")) for b in bboxes if b.get("lon_min") is not None]
            lon_maxs = [safe_float(b.get("lon_max"), float("nan")) for b in bboxes if b.get("lon_max") is not None]
            if lat_mins and lat_maxs and lon_mins and lon_maxs:
                out["bbox"] = {
                    "lat_min": min(lat_mins),
                    "lat_max": max(lat_maxs),
                    "lon_min": min(lon_mins),
                    "lon_max": max(lon_maxs),
                }
        return out

    def _merge_supporting_evidence(self, candidates: Sequence[CandidateIncident]) -> Dict[str, Any]:
        report_ids: set[str] = set()
        sensor_ids: set[str] = set()
        sensor_types: set[str] = set()
        effects: set[str] = set()
        observation_locations: List[Dict[str, float]] = []
        observation_times: set[str] = set()

        for candidate in candidates:
            support = candidate.supporting_evidence if isinstance(candidate.supporting_evidence, dict) else {}
            report_ids.update(str(x) for x in support.get("report_ids", []) if x is not None)
            sensor_ids.update(str(x) for x in support.get("sensor_ids", []) if x is not None)
            sensor_types.update(str(x) for x in support.get("sensor_types", []) if x is not None)
            effects.update(str(x) for x in support.get("effects", []) if x is not None)
            for loc in support.get("observation_locations", []) or []:
                if not isinstance(loc, dict):
                    continue
                try:
                    observation_locations.append({"latitude": float(loc["latitude"]), "longitude": float(loc["longitude"])})
                except (KeyError, TypeError, ValueError):
                    pass
            for value in support.get("observation_times", []) or []:
                dt = parse_datetime(value)
                if dt is not None:
                    observation_times.add(iso_z(dt))
            for key in ["earliest_observation_time", "latest_observation_time"]:
                dt = parse_datetime(support.get(key))
                if dt is not None:
                    observation_times.add(iso_z(dt))

        return {
            "report_ids": sorted(report_ids),
            "num_reports": len(report_ids),
            "sensor_ids": sorted(sensor_ids),
            "sensor_types": sorted(sensor_types),
            "effects": sorted(effects),
            "observation_locations": observation_locations[:25],
            "observation_times": sorted(observation_times),
            "earliest_observation_time": min(observation_times) if observation_times else None,
            "latest_observation_time": max(observation_times) if observation_times else None,
        }

    def _merge_candidate_pair(
        self,
        base: CandidateIncident,
        incoming: CandidateIncident,
        *,
        current_time: datetime,
        reason: str,
    ) -> CandidateIncident:
        """Absorb one compatible candidate into another while preserving base id/history."""
        candidates = [base, incoming]
        mass = sum(max(0.0, safe_float(c.cluster_mass, 0.0)) for c in candidates)
        source_summary = self._merge_source_summaries(candidates)
        affectedness = self._merge_cell_maps(
            [c.affectedness_map for c in candidates],
            value_key="coverage",
            max_cells=60,
        )
        support = self._merge_supporting_evidence(candidates)

        dts: List[datetime] = []
        weights: List[float] = []
        for c in candidates:
            dt = parse_datetime(c.estimated_start_time)
            if dt is not None:
                dts.append(dt)
                weights.append(max(0.001, safe_float(c.cluster_mass, 0.0)))
        merged_start = weighted_datetime_mean(dts, weights)
        start_time = iso_z(merged_start.replace(minute=0, second=0, microsecond=0)) if merged_start is not None else (base.estimated_start_time or incoming.estimated_start_time)

        member_particle_ids = list(dict.fromkeys(list(base.member_particle_ids or []) + list(incoming.member_particle_ids or [])))
        base_stability = base.stability if isinstance(base.stability, dict) else {}
        incoming_stability = incoming.stability if isinstance(incoming.stability, dict) else {}
        history = list(base_stability.get("mass_history", []))[-20:]
        if history:
            history[-1] = mass
        else:
            history = [mass]
        first_seen_candidates = [
            safe_float(base_stability.get("first_seen_update"), self.update_index),
            safe_float(incoming_stability.get("first_seen_update"), self.update_index),
        ]
        stability = {
            **base_stability,
            "age_updates": max(int(safe_float(base_stability.get("age_updates"), 1)), int(safe_float(incoming_stability.get("age_updates"), 1))),
            "first_seen_update": int(min(first_seen_candidates)),
            "last_seen_update": 0,
            "recent_support_count": support.get("num_reports", 0),
            "mass_history": history,
            "state_reason": reason,
            "merged_candidate_ids": list(dict.fromkeys(
                list(base_stability.get("merged_candidate_ids", []) or [])
                + list(incoming_stability.get("merged_candidate_ids", []) or [])
                + [base.candidate_id, incoming.candidate_id]
            )),
        }

        merged = CandidateIncident(
            candidate_id=base.candidate_id,
            incident_type=base.incident_type,
            state=base.state,
            source_region_summary=source_summary,
            estimated_start_time=start_time,
            affectedness_map=affectedness,
            cluster_mass=mass,
            supporting_evidence=support,
            member_particle_ids=member_particle_ids,
            stability=stability,
            clustering_model=base.clustering_model or incoming.clustering_model,
            updated_at=iso_z(current_time),
        )
        return merged

    def _assign_state(self, candidate: CandidateIncident, model: Dict[str, Any]) -> None:
        stability_cfg = model.get("stability") if isinstance(model.get("stability"), dict) else {}
        active_mass = safe_float(stability_cfg.get("active_mass_threshold"), 0.18)
        hypothesized_mass = safe_float(stability_cfg.get("hypothesized_mass_threshold"), 0.05)
        active_min_updates = int(max(1, safe_float(stability_cfg.get("active_min_updates"), 3)))
        active_min_recent_support = int(max(0, safe_float(stability_cfg.get("active_min_recent_support"), 2)))
        reject_mass = safe_float(stability_cfg.get("reject_mass_threshold"), 0.005)
        decay_ratio = safe_float(stability_cfg.get("decay_ratio"), 0.55)

        stability = candidate.stability
        mass_history = [float(x) for x in stability.get("mass_history", [])]
        age = int(stability.get("age_updates", 1))
        recent_support = int(stability.get("recent_support_count", 0))
        previous_mass = mass_history[-2] if len(mass_history) >= 2 else candidate.cluster_mass

        if candidate.cluster_mass < reject_mass:
            candidate.state = "rejected"
            reason = "mass_below_reject_threshold"
        elif previous_mass > 0 and candidate.cluster_mass < previous_mass * decay_ratio and age >= active_min_updates:
            candidate.state = "decaying"
            reason = "mass_decayed_relative_to_previous_update"
        elif (
            candidate.cluster_mass >= active_mass
            and age >= active_min_updates
            and recent_support >= active_min_recent_support
        ):
            candidate.state = "active"
            reason = "sufficient_mass_recent_support_and_temporal_stability"
        elif candidate.cluster_mass >= hypothesized_mass:
            candidate.state = "hypothesized"
            reason = "candidate_has_mass_but_not_enough_stability_yet"
        else:
            candidate.state = "rejected"
            reason = "insufficient_mass"
        candidate.stability["state_reason"] = reason

    def update(
        self,
        particles: Sequence[SourceHypothesisParticle],
        *,
        current_time: Optional[datetime] = None,
    ) -> List[CandidateIncident]:
        self.update_index += 1
        current_time = current_time or datetime.now(timezone.utc)
        fresh = self.cluster_active_particles(particles, current_time=current_time)
        new_candidates: Dict[str, CandidateIncident] = {}

        matched_previous_ids: set[str] = set()
        for candidate in fresh:
            previous = self._match_previous(candidate)
            if previous is not None:
                # Important: multiple fresh particle clusters may be compatible
                # with the same tracked candidate.  The older logic only let
                # the first fresh cluster inherit that candidate id; later
                # clusters became separate incidents.  Instead, let all
                # compatible fresh clusters inherit/merge into the tracked
                # candidate so new hypotheses can be added to an existing
                # candidate incident over time.
                matched_previous_ids.add(previous.candidate_id)
                candidate.candidate_id = previous.candidate_id
                prev_stability = previous.stability if isinstance(previous.stability, dict) else {}
                prev_history = list(prev_stability.get("mass_history", []))[-20:]
                candidate.stability["age_updates"] = int(prev_stability.get("age_updates", 1)) + 1
                candidate.stability["first_seen_update"] = prev_stability.get("first_seen_update", self.update_index)
                candidate.stability["mass_history"] = prev_history + [candidate.cluster_mass]
                candidate.stability["previous_state"] = previous.state
                candidate.stability["matched_previous_candidate_id"] = previous.candidate_id
            else:
                # If this is a brand-new candidate but it is compatible with a
                # candidate already formed in the current update, absorb it
                # immediately. This prevents two same-area clusters from being
                # emitted just because the underlying particle clustering split
                # them into two components/noise groups.
                current_match = self._match_current_candidate(candidate, new_candidates)
                if current_match is not None:
                    candidate.candidate_id = current_match.candidate_id
                    candidate.stability["first_seen_update"] = current_match.stability.get("first_seen_update", self.update_index)
                    candidate.stability["age_updates"] = current_match.stability.get("age_updates", 1)
                    candidate.stability["mass_history"] = list(current_match.stability.get("mass_history", []))[-20:] + [candidate.cluster_mass]
                    candidate.stability["matched_current_candidate_id"] = current_match.candidate_id
                else:
                    candidate.stability["first_seen_update"] = self.update_index
                    candidate.stability["age_updates"] = 1
                    candidate.stability["mass_history"] = [candidate.cluster_mass]

            model = get_or_create_incident_clustering_model(
                candidate.incident_type,
                output_dir=self.cluster_model_dir,
                reuse_existing=True,
                force_regenerate=False,
            )
            self._assign_state(candidate, model)
            if candidate.state == "rejected":
                continue

            existing = new_candidates.get(candidate.candidate_id)
            if existing is not None:
                candidate = self._merge_candidate_pair(
                    existing,
                    candidate,
                    current_time=current_time,
                    reason="merged_multiple_fresh_clusters_for_same_candidate",
                )
                self._assign_state(candidate, model)
            else:
                current_match = self._match_current_candidate(candidate, new_candidates)
                if current_match is not None:
                    candidate = self._merge_candidate_pair(
                        current_match,
                        candidate,
                        current_time=current_time,
                        reason="merged_compatible_same_update_candidate",
                    )
                    candidate.candidate_id = current_match.candidate_id
                    self._assign_state(candidate, model)

            if candidate.state != "rejected":
                new_candidates[candidate.candidate_id] = candidate

        # Keep unmatched previous active candidates as decaying/ended briefly so
        # downstream logs can show they disappeared, but do not visualize ended.
        for prev_id, previous in self.candidates.items():
            if prev_id in matched_previous_ids or prev_id in new_candidates:
                continue
            model = get_or_create_incident_clustering_model(
                previous.incident_type,
                output_dir=self.cluster_model_dir,
                reuse_existing=True,
                force_regenerate=False,
            )
            stability_cfg = model.get("stability") if isinstance(model.get("stability"), dict) else {}
            max_missed = int(max(1, safe_float(stability_cfg.get("max_unmatched_updates_before_ended"), 3)))
            missed = int(previous.stability.get("missed_updates", 0)) + 1
            previous.stability["missed_updates"] = missed
            previous.stability["mass_history"] = list(previous.stability.get("mass_history", []))[-20:] + [0.0]
            previous.updated_at = iso_z(current_time)
            previous.state = "ended" if missed >= max_missed else "decaying"
            previous.stability["state_reason"] = "not_matched_by_current_hypothesis_set"
            if previous.state != "ended":
                current_match = self._match_current_candidate(previous, new_candidates)
                if current_match is not None:
                    merged = self._merge_candidate_pair(
                        current_match,
                        previous,
                        current_time=current_time,
                        reason="merged_decaying_previous_with_current_candidate",
                    )
                    merged.candidate_id = current_match.candidate_id
                    self._assign_state(merged, model)
                    if merged.state != "rejected":
                        new_candidates[merged.candidate_id] = merged
                else:
                    new_candidates[prev_id] = previous

        selected = sorted(new_candidates.values(), key=lambda c: c.cluster_mass, reverse=True)[: self.max_candidates]
        self.candidates = {c.candidate_id: c for c in selected}
        return selected

    def visible_candidates(self) -> List[CandidateIncident]:
        return [c for c in self.candidates.values() if c.state in {"hypothesized", "active", "decaying"}]

    def save_state(self, path: str | Path) -> Path:
        payload = {
            "schema_version": "incident_cluster_tracker_state.v1",
            "update_index": self.update_index,
            "num_candidates": len(self.candidates),
            "candidates": [c.to_dict() for c in sorted(self.candidates.values(), key=lambda c: c.cluster_mass, reverse=True)],
        }
        return write_json(path, payload, overwrite=True)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def candidate_display_intensity(candidate: CandidateIncident) -> int:
    if candidate.state == "active":
        base = 85
    elif candidate.state == "hypothesized":
        base = 65
    elif candidate.state == "decaying":
        base = 40
    else:
        base = 20
    mass_bonus = int(round(15 * clamp01(candidate.cluster_mass)))
    return max(10, min(100, base + mass_bonus))


def candidate_grid_points(
    candidates: Sequence[CandidateIncident],
    *,
    max_cells_per_candidate: int = 25,
    color: str = "purple",
) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []
    for candidate in candidates:
        cells = list(candidate.affectedness_map or [])[:max_cells_per_candidate]
        if not cells:
            centroid = candidate.source_region_summary.get("centroid_cell") if isinstance(candidate.source_region_summary, dict) else None
            if isinstance(centroid, dict):
                cells = [{**centroid, "coverage_normalized": 1.0}]
        for idx, cell in enumerate(cells):
            try:
                i = int(cell["i"])
                j = int(cell["j"])
            except (KeyError, TypeError, ValueError):
                continue
            coverage = clamp01(safe_float(cell.get("coverage_normalized"), 1.0 if idx == 0 else 0.5))
            intensity = int(round(candidate_display_intensity(candidate) * max(0.25, coverage)))
            support = candidate.supporting_evidence if isinstance(candidate.supporting_evidence, dict) else {}
            text = (
                f"candidate incident: {candidate.incident_type}\n"
                f"cluster_id={candidate.candidate_id}\n"
                f"cluster_short={candidate.candidate_id[:8]}\n"
                f"state={candidate.state}\n"
                f"mass={candidate.cluster_mass:.4f}\n"
                f"start={candidate.estimated_start_time}\n"
                f"reports={support.get('num_reports', 0)}"
            )
            points.append(
                {
                    "i": i,
                    "j": j,
                    "color_intensity": max(1, min(100, intensity)),
                    "color": color,
                    "text": text,
                    "data": candidate.to_dict(),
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


def highlight_candidate_incidents(
    grid_server: Optional[Any],
    candidates: Sequence[CandidateIncident],
    *,
    layer_name: str = DEFAULT_INCIDENT_CLUSTER_LAYER,
    cell_km: float = 0.25,
    visible: bool = True,
    max_cells_per_candidate: int = 25,
    color: str = "purple",
) -> Optional[Dict[str, Any]]:
    if grid_server is None:
        return None
    points = candidate_grid_points(
        [c for c in candidates if c.state in {"hypothesized", "active", "decaying"}],
        max_cells_per_candidate=max_cells_per_candidate,
        color=color,
    )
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
            _post_grid_json(
                grid_server,
                "POST",
                "/grid/clear_layer",
                {"layer_name": layer_name, "visible": bool(visible)},
            )
            if not points:
                return {"status": "ok", "mode": "clear_fallback", "layer_name": layer_name, "num_cells": 0}
            return _post_grid_json(grid_server, "POST", "/highlight_batch_direct", payload)
        except Exception:
            raise replace_exc


# ---------------------------------------------------------------------------
# Batch development entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    SCRIPT_DIR = Path(__file__).resolve().parent

    ACTIVE_HYPOTHESES_PATH = Path("detection/hypotheses/active_hypotheses.json")
    if not ACTIVE_HYPOTHESES_PATH.exists():
        fallback = SCRIPT_DIR / "sample_active_hypotheses_server_grid.json"
        if fallback.exists():
            ACTIVE_HYPOTHESES_PATH = fallback

    OUTPUT_PATH = Path("detection/incidents/candidate_incidents.json")
    CLUSTER_MODEL_DIR = Path("detection/cluster_models")

    # Batch mode does not require the visualization server.
    GRID_CONFIG: Optional[GridConfig] = None
    MAX_CANDIDATES = 25

    particles = list(iter_active_particles(ACTIVE_HYPOTHESES_PATH))
    tracker = IncidentClusterTracker(
        grid_config=GRID_CONFIG,
        cluster_model_dir=CLUSTER_MODEL_DIR,
        max_candidates=MAX_CANDIDATES,
    )
    candidates = tracker.update(particles)
    tracker.save_state(OUTPUT_PATH)
    log(f"Clustered {len(particles)} particles into {len(candidates)} candidate incident(s).")
    log(f"Saved candidate incidents to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
