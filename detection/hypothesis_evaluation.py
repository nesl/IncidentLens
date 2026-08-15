#!/usr/bin/env python3
"""Evaluate active source-hypothesis particles against new observations.

This module consumes the output object emitted by `observation_model.py` and
updates the active hypothesis set maintained by `hypothesis_proposal.py`.

For each active particle h_j and each observed effect (rho, effect) in the new
observation, the evaluator queries the particle's effect-specific propagation
model to estimate

    C_effect(observation_location, observation_time | h_j) in [0, 1]

and compares that prediction with the observed strength rho. Supporting
observations increase particle weights; contradictory observations decrease them;
low-quality or weakly localized observations produce weaker updates.

The evaluator then normalizes, prunes, merges/removes redundant particles, and
keeps a spatially diverse top-N active set. Visualization removal is handled by
replacing the display layer with the post-pruning active set; this requires the
updated server endpoint `/highlight_batch_replace` or `/grid/clear_layer`.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:  # package execution: python -m detection.full_pipeline
    from detection.hypothesis_proposal import (  # type: ignore
        GridServerClient,
        HypothesisManager,
        SourceHypothesisParticle,
        append_jsonl,
        haversine_km,
        iso_z,
        normalize_particle_weights,
        parse_datetime,
        select_top_spatially_uniform_particles,
        write_json,
    )
except Exception:  # script/local execution
    from hypothesis_proposal import (  # type: ignore
        GridServerClient,
        HypothesisManager,
        SourceHypothesisParticle,
        append_jsonl,
        haversine_km,
        iso_z,
        normalize_particle_weights,
        parse_datetime,
        select_top_spatially_uniform_particles,
        write_json,
    )


LEVEL_TO_SCORE: Dict[str, float] = {"low": 0.2, "medium": 0.6, "high": 1.0}


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def item_score(item: Dict[str, Any], *, default: float = 0.6) -> float:
    if not isinstance(item, dict):
        return default
    raw_score = item.get("score")
    try:
        if raw_score is not None:
            return clamp01(float(raw_score))
    except (TypeError, ValueError):
        pass
    return LEVEL_TO_SCORE.get(str(item.get("level") or "").strip().lower(), default)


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


def observation_time(observation_output: Dict[str, Any]) -> Optional[datetime]:
    return parse_datetime(observation_output.get("report_date") or observation_output.get("time"))


def observed_effects_by_name(observation_output: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for item in observation_output.get("observed_effects") or []:
        if isinstance(item, dict) and item.get("name"):
            name = str(item["name"])
            result[name] = {**item, "score": item_score(item)}
    return result


def possible_incident_score(observation_output: Dict[str, Any], incident_type: str) -> Optional[float]:
    for item in observation_output.get("possible_incidents") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("incident") or item.get("incident_type") or "")
        if name == incident_type:
            return item_score(item)
    return None


def observation_quality(observation_output: Dict[str, Any]) -> float:
    """A lightweight modality/source quality prior in [0,1].

    This is deliberately conservative: it does not decide whether an observation
    is true, it only controls how much the observation can move particle weights.
    """
    sensor_type = str(observation_output.get("sensor_type") or "").strip().lower()
    has_location = observation_location(observation_output) is not None
    effects = observation_output.get("observed_effects") or []

    normalized_sensor_type = sensor_type.replace("-", "_").replace(" ", "_")
    if normalized_sensor_type in {"air", "air_data", "air_quality", "airquality"}:
        base = 0.9
    elif normalized_sensor_type in {"california_traffic", "traffic", "road_sensor", "pem_data_station_5min", "pems", "traffic_data"}:
        base = 0.85
    elif normalized_sensor_type in {"weather", "weather_data"}:
        base = 0.75
    elif normalized_sensor_type in {"cctv", "alertcalifornia", "alert_california", "camera", "image", "traffic_camera"}:
        base = 0.85
    elif normalized_sensor_type in {"citizen", "citizen_data"}:
        base = 0.6
    elif normalized_sensor_type in {"twitter", "twitter_data", "social", "news"}:
        base = 0.5
    else:
        base = 0.65

    if not has_location:
        base *= 0.35
    if not effects:
        base *= 0.5
    return clamp01(base)


def hours_between(later: datetime, earlier: datetime) -> float:
    return (later.astimezone(timezone.utc) - earlier.astimezone(timezone.utc)).total_seconds() / 3600.0


def model_params(effect_model: Dict[str, Any]) -> Dict[str, Any]:
    params = effect_model.get("parameters")
    return params if isinstance(params, dict) else {}


def get_float(params: Dict[str, Any], key: str, default: float) -> float:
    try:
        value = params.get(key, default)
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def coverage_field_radial(params: Dict[str, Any], distance_km: float, dt_hours: float) -> float:
    if dt_hours < 0:
        return 0.0
    initial_radius = get_float(params, "initial_radius_km", get_float(params, "radius_km", 0.5))
    speed = get_float(params, "spread_speed_kmph", 0.75)
    decay_length = max(0.1, get_float(params, "decay_length_km", 2.0))
    time_decay = max(0.1, get_float(params, "time_decay_hours", 6.0))
    peak = clamp01(get_float(params, "peak_intensity", 0.85))
    radius = initial_radius + max(0.0, speed) * dt_hours
    spatial = math.exp(-max(0.0, distance_km - radius) / decay_length)
    temporal = math.exp(-max(0.0, dt_hours) / time_decay)
    return clamp01(peak * spatial * temporal)


def coverage_field_anisotropic(params: Dict[str, Any], distance_km: float, dt_hours: float, bearing_degrees: Optional[float]) -> float:
    if dt_hours < 0:
        return 0.0
    initial_radius = get_float(params, "initial_radius_km", 0.5)
    speed = get_float(params, "spread_speed_kmph", 3.0)
    decay_length = max(0.1, get_float(params, "decay_length_km", 8.0))
    time_decay = max(0.1, get_float(params, "time_decay_hours", 6.0))
    peak = clamp01(get_float(params, "peak_intensity", 0.9))
    anisotropy = max(1.0, get_float(params, "anisotropy_ratio", 1.0))
    direction = params.get("direction_degrees")

    directional_gain = 1.0
    try:
        if direction is not None and bearing_degrees is not None:
            diff = abs((float(bearing_degrees) - float(direction) + 180.0) % 360.0 - 180.0)
            # Forward direction can travel farther; opposite direction shorter.
            directional_gain = 1.0 + (anisotropy - 1.0) * max(0.0, math.cos(math.radians(diff)))
    except (TypeError, ValueError):
        directional_gain = 1.0

    radius = initial_radius + max(0.0, speed) * dt_hours * directional_gain
    spatial = math.exp(-max(0.0, distance_km - radius) / decay_length)
    temporal = math.exp(-max(0.0, dt_hours) / time_decay)
    return clamp01(peak * spatial * temporal)


def coverage_network(params: Dict[str, Any], distance_km: float, dt_hours: float, cell_km: float) -> float:
    if dt_hours < 0:
        return 0.0
    speed = max(0.1, get_float(params, "diffusion_speed_kmph", 10.0))
    hop_decay = clamp01(get_float(params, "hop_decay", 0.65))
    max_hops = max(1.0, get_float(params, "max_hops", 8.0))
    time_decay = max(0.1, get_float(params, "time_decay_hours", 4.0))
    peak = clamp01(get_float(params, "peak_intensity", 0.85))
    support_radius = max(speed * dt_hours, cell_km * max_hops, cell_km)
    if distance_km > support_radius:
        spatial = math.exp(-(distance_km - support_radius) / max(cell_km, 0.1)) * (hop_decay ** max_hops)
    else:
        approx_hops = distance_km / max(cell_km, 0.1)
        spatial = hop_decay ** approx_hops
    temporal = math.exp(-max(0.0, dt_hours) / time_decay)
    return clamp01(peak * spatial * temporal)


def coverage_local(params: Dict[str, Any], distance_km: float, dt_hours: float, cell_km: float) -> float:
    if dt_hours < 0:
        return 0.0
    radius = max(0.0, get_float(params, "radius_km", 0.5))
    peak = clamp01(get_float(params, "peak_intensity", 0.8))
    time_decay = max(0.1, get_float(params, "time_decay_hours", 6.0))
    if distance_km <= radius:
        spatial = 1.0
    else:
        spatial = math.exp(-(distance_km - radius) / max(cell_km, 0.1))
    temporal = math.exp(-max(0.0, dt_hours) / time_decay)
    return clamp01(peak * spatial * temporal)


def bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_lon = math.radians(lon2 - lon1)
    x = math.sin(d_lon) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def predicted_coverage(
    effect_model: Dict[str, Any],
    *,
    observation_latitude: float,
    observation_longitude: float,
    observation_time_dt: datetime,
    default_cell_km: float = 0.25,
) -> float:
    """Evaluate C_effect(l_i, t_i | h_j) for one bound effect model."""
    params = model_params(effect_model)
    try:
        src_lat = float(params["source_latitude"])
        src_lon = float(params["source_longitude"])
    except (KeyError, TypeError, ValueError):
        return 0.0

    start_dt = parse_datetime(params.get("start_time"))
    if start_dt is None:
        return 0.0

    dt_hours = hours_between(observation_time_dt, start_dt)
    distance_km = haversine_km(src_lat, src_lon, observation_latitude, observation_longitude)
    cell_km = max(0.05, get_float(params, "cell_km", default_cell_km))
    model_name = str(effect_model.get("model_name") or "")
    family = str(effect_model.get("model_family") or "")

    if model_name == "field_anisotropic_kernel":
        bearing = bearing_degrees(src_lat, src_lon, observation_latitude, observation_longitude)
        return coverage_field_anisotropic(params, distance_km, dt_hours, bearing)
    if model_name == "field_radial_decay" or family == "field":
        return coverage_field_radial(params, distance_km, dt_hours)
    if model_name in {"network_road_diffusion", "network_pedestrian_diffusion"} or family == "network":
        return coverage_network(params, distance_km, dt_hours, cell_km)
    if model_name == "local_static_presence" or family == "local":
        return coverage_local(params, distance_km, dt_hours, cell_km)
    return coverage_local(params, distance_km, dt_hours, cell_km)


@dataclass
class ParticleEvaluation:
    particle_id: str
    old_weight: float
    new_weight: float
    multiplier: float
    mean_support: float
    mean_abs_error: float
    effect_results: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class EvaluationSummary:
    report_id: Optional[str]
    evaluated_particles: int
    removed_particles: int
    active_particles_before: int
    active_particles_after: int
    observation_quality: float
    particle_evaluations: List[ParticleEvaluation] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "hypothesis_evaluation.v1",
            "report_id": self.report_id,
            "evaluated_particles": self.evaluated_particles,
            "removed_particles": self.removed_particles,
            "active_particles_before": self.active_particles_before,
            "active_particles_after": self.active_particles_after,
            "observation_quality": self.observation_quality,
            "particle_evaluations": [
                {
                    "particle_id": ev.particle_id,
                    "old_weight": ev.old_weight,
                    "new_weight": ev.new_weight,
                    "multiplier": ev.multiplier,
                    "mean_support": ev.mean_support,
                    "mean_abs_error": ev.mean_abs_error,
                    "effect_results": ev.effect_results,
                }
                for ev in self.particle_evaluations
            ],
        }



# Sensor/modality-specific observability for negative evidence.  A normal air
# sensor reading should penalize smoke/haze hypotheses, but it should not
# penalize a road-closure hypothesis.  Similarly, a normal traffic sensor can
# contradict traffic disruption hypotheses but says little about smoke.
NEGATIVE_EVIDENCE_OBSERVABLE_EFFECTS_BY_SENSOR_TYPE: Dict[str, set[str]] = {
    "air": {"possible_smoke_or_haze"},
    "air_data": {"possible_smoke_or_haze"},
    "air_quality": {"possible_smoke_or_haze"},
    "airquality": {"possible_smoke_or_haze"},
    "california_traffic": {"stopped_or_slow_traffic", "high_vehicle_density", "road_blockage_or_barricade"},
    "traffic": {"stopped_or_slow_traffic", "high_vehicle_density", "road_blockage_or_barricade"},
    "traffic_data": {"stopped_or_slow_traffic", "high_vehicle_density", "road_blockage_or_barricade"},
    "road_sensor": {"stopped_or_slow_traffic", "high_vehicle_density", "road_blockage_or_barricade"},
    "pem_data_station_5min": {"stopped_or_slow_traffic", "high_vehicle_density", "road_blockage_or_barricade"},
    "pems": {"stopped_or_slow_traffic", "high_vehicle_density", "road_blockage_or_barricade"},
    "cctv": {
        "possible_smoke_or_haze",
        "visible_flames_or_fire",
        "standing_or_flowing_water",
        "stopped_or_slow_traffic",
        "high_vehicle_density",
        "road_blockage_or_barricade",
        "high_pedestrian_density",
        "visible_damage_or_debris",
        "emergency_vehicle_presence",
    },
    "alertcalifornia": {"possible_smoke_or_haze", "visible_flames_or_fire"},
    "alert_california": {"possible_smoke_or_haze", "visible_flames_or_fire"},
    "camera": {
        "possible_smoke_or_haze",
        "visible_flames_or_fire",
        "standing_or_flowing_water",
        "stopped_or_slow_traffic",
        "high_vehicle_density",
        "road_blockage_or_barricade",
        "high_pedestrian_density",
        "visible_damage_or_debris",
        "emergency_vehicle_presence",
    },
    "image": {
        "possible_smoke_or_haze",
        "visible_flames_or_fire",
        "standing_or_flowing_water",
        "stopped_or_slow_traffic",
        "high_vehicle_density",
        "road_blockage_or_barricade",
        "high_pedestrian_density",
        "visible_damage_or_debris",
        "emergency_vehicle_presence",
    },
    "traffic_camera": {
        "stopped_or_slow_traffic",
        "high_vehicle_density",
        "road_blockage_or_barricade",
        "visible_damage_or_debris",
        "emergency_vehicle_presence",
    },
}


def normalized_sensor_type_for_evaluation(value: Any) -> str:
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def observable_effects_for_negative_evidence(observation_output: Dict[str, Any]) -> set[str]:
    """Return effects that a no-effect report can reasonably contradict.

    This intentionally returns an empty set for weather/text/social sources:
    absence of a detected effect in those modalities is usually weak or
    ambiguous, so it should not downweight source hypotheses.
    """
    metadata = observation_output.get("metadata") if isinstance(observation_output.get("metadata"), dict) else {}
    sensor_type = normalized_sensor_type_for_evaluation(observation_output.get("sensor_type"))
    modality = normalized_sensor_type_for_evaluation(metadata.get("modality"))

    effects = set(NEGATIVE_EVIDENCE_OBSERVABLE_EFFECTS_BY_SENSOR_TYPE.get(sensor_type, set()))
    if modality:
        effects |= set(NEGATIVE_EVIDENCE_OBSERVABLE_EFFECTS_BY_SENSOR_TYPE.get(modality, set()))
    return effects


def is_empty_negative_observation(observation_output: Dict[str, Any]) -> bool:
    """Return True when an observation should be treated as a non-detection.

    We only use truly empty observations as negative evidence.  If the observation
    model still emitted a possible incident, the report is ambiguous/supportive
    rather than a clean negative example.
    """
    return not (observation_output.get("observed_effects") or []) and not (observation_output.get("possible_incidents") or [])



@dataclass
class RetrospectiveEvaluationSummary:
    """Summary for bounded replay of recent observations against newly born particles."""

    current_report_id: Optional[str]
    evaluated_particles: int
    evaluated_observations: int
    skipped_observations: int
    lookback_hours: float
    max_observations: int
    min_predicted_coverage: float
    particle_evaluations: List[ParticleEvaluation] = field(default_factory=list)
    skip_reasons: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "hypothesis_retrospective_evaluation.v1",
            "current_report_id": self.current_report_id,
            "evaluated_particles": self.evaluated_particles,
            "evaluated_observations": self.evaluated_observations,
            "skipped_observations": self.skipped_observations,
            "lookback_hours": self.lookback_hours,
            "max_observations": self.max_observations,
            "min_predicted_coverage": self.min_predicted_coverage,
            "skip_reasons": dict(self.skip_reasons),
            "particle_evaluations": [
                {
                    "particle_id": ev.particle_id,
                    "old_weight": ev.old_weight,
                    "new_weight": ev.new_weight,
                    "multiplier": ev.multiplier,
                    "mean_support": ev.mean_support,
                    "mean_abs_error": ev.mean_abs_error,
                    "effect_results": ev.effect_results,
                }
                for ev in self.particle_evaluations
            ],
        }


def particle_start_datetime(particle: SourceHypothesisParticle) -> Optional[datetime]:
    return parse_datetime(getattr(particle, "start_time", None))


def observation_report_id(observation_output: Dict[str, Any]) -> Optional[str]:
    value = observation_output.get("report_id")
    return str(value) if value is not None else None


def particle_creator_report_ids(particle: SourceHypothesisParticle) -> set[str]:
    ids: set[str] = set()
    for value in [getattr(particle, "created_from_report_id", None)]:
        if value:
            ids.add(str(value))
    ev = particle.evidence if isinstance(particle.evidence, dict) else {}
    for key in ("report_id", "created_from_report_id"):
        value = ev.get(key)
        if value:
            ids.add(str(value))
    return ids


def effect_models_by_name_for_particle(particle: SourceHypothesisParticle) -> Dict[str, Dict[str, Any]]:
    return {
        str(model.get("effect")): model
        for model in particle.effect_models or []
        if isinstance(model, dict) and model.get("effect")
    }


def relevant_effect_model_names_for_observation(
    particle: SourceHypothesisParticle,
    observation_output: Dict[str, Any],
) -> set[str]:
    """Return particle effect names that this observation can meaningfully test."""
    models = effect_models_by_name_for_particle(particle)
    if not models:
        return set()
    positive_effects = set(observed_effects_by_name(observation_output).keys())
    if positive_effects:
        return positive_effects & set(models.keys())
    if is_empty_negative_observation(observation_output):
        return observable_effects_for_negative_evidence(observation_output) & set(models.keys())
    return set()


def max_relevant_predicted_coverage(
    particle: SourceHypothesisParticle,
    observation_output: Dict[str, Any],
    *,
    obs_lat: float,
    obs_lon: float,
    obs_time: datetime,
    default_cell_km: float,
) -> float:
    """Highest predicted coverage among effects relevant to this observation.

    Retrospective replay uses this as a scope gate.  A historical observation is
    only replayed when the new particle actually predicts that this sensor/time
    falls in its propagation footprint.  This avoids penalizing a new wildfire
    for unrelated smoke observations elsewhere or for stale normal readings from
    before the hypothesized start time.
    """
    models = effect_models_by_name_for_particle(particle)
    names = relevant_effect_model_names_for_observation(particle, observation_output)
    if not names:
        return 0.0
    best = 0.0
    for name in names:
        model = models.get(name)
        if model is None:
            continue
        best = max(
            best,
            predicted_coverage(
                model,
                observation_latitude=obs_lat,
                observation_longitude=obs_lon,
                observation_time_dt=obs_time,
                default_cell_km=default_cell_km,
            ),
        )
    return clamp01(best)

class HypothesisEvaluator:
    """Updates active hypothesis weights from observation-model outputs."""

    def __init__(
        self,
        *,
        support_strength: float = 0.8,
        contradiction_strength: float = 1.2,
        incident_support_strength: float = 0.25,
        unmatched_effect_penalty: float = 0.15,
        negative_evidence_strength: float = 0.9,
        negative_evidence_min_predicted_coverage: float = 0.35,
        negative_evidence_max_effects: int = 3,
        min_relative_weight: float = 0.01,
        max_evaluation_records_per_particle: int = 8,
        default_cell_km: float = 0.25,
    ) -> None:
        self.support_strength = float(support_strength)
        self.contradiction_strength = float(contradiction_strength)
        self.incident_support_strength = float(incident_support_strength)
        self.unmatched_effect_penalty = float(unmatched_effect_penalty)
        self.negative_evidence_strength = float(negative_evidence_strength)
        self.negative_evidence_min_predicted_coverage = clamp01(float(negative_evidence_min_predicted_coverage))
        self.negative_evidence_max_effects = max(1, int(negative_evidence_max_effects))
        self.min_relative_weight = float(min_relative_weight)
        self.max_evaluation_records_per_particle = int(max_evaluation_records_per_particle)
        self.default_cell_km = float(default_cell_km)

    def evaluate_empty_observation(
        self,
        particle: SourceHypothesisParticle,
        observation_output: Dict[str, Any],
        *,
        obs_lat: float,
        obs_lon: float,
        obs_time: datetime,
        obs_quality: float,
        effect_models_by_name: Dict[str, Dict[str, Any]],
    ) -> ParticleEvaluation:
        """Use an empty/no-effect report as negative evidence when appropriate.

        If a particle predicts that this sensor should currently observe one of
        the effects it can measure, but the observation model emitted no effects
        and no possible incidents, downweight that particle.  This converts
        ordinary observations inside a hypothesis' propagation scope into actual
        contradictory evidence instead of leaving weights unchanged.
        """
        old_weight = float(particle.weight)
        observable_effects = observable_effects_for_negative_evidence(observation_output)
        if not is_empty_negative_observation(observation_output) or not observable_effects:
            reason = "not_a_clean_negative_observation" if not is_empty_negative_observation(observation_output) else "sensor_has_no_configured_negative_effects"
            return ParticleEvaluation(
                particle_id=particle.particle_id,
                old_weight=old_weight,
                new_weight=old_weight,
                multiplier=1.0,
                mean_support=0.0,
                mean_abs_error=0.0,
                effect_results=[{"reason": reason, "negative_evidence": False}],
            )

        scored_effects: List[Dict[str, Any]] = []
        for effect_name, model in effect_models_by_name.items():
            if effect_name not in observable_effects:
                continue
            predicted = predicted_coverage(
                model,
                observation_latitude=obs_lat,
                observation_longitude=obs_lon,
                observation_time_dt=obs_time,
                default_cell_km=self.default_cell_km,
            )
            if predicted < self.negative_evidence_min_predicted_coverage:
                scored_effects.append(
                    {
                        "effect": effect_name,
                        "observed_strength": 0.0,
                        "predicted_coverage": predicted,
                        "signed_update": 0.0,
                        "reason": "empty_observation_below_negative_evidence_threshold",
                        "negative_evidence": False,
                    }
                )
                continue
            # Only penalize the part above the threshold, so weak predicted
            # coverage does not create excessive false negatives.
            denom = max(1e-9, 1.0 - self.negative_evidence_min_predicted_coverage)
            excess = clamp01((predicted - self.negative_evidence_min_predicted_coverage) / denom)
            signed = -self.negative_evidence_strength * excess
            scored_effects.append(
                {
                    "effect": effect_name,
                    "observed_strength": 0.0,
                    "predicted_coverage": predicted,
                    "signed_update": signed,
                    "reason": "empty_observation_contradicts_predicted_effect",
                    "negative_evidence": True,
                    "negative_threshold": self.negative_evidence_min_predicted_coverage,
                }
            )

        penalizing_terms = [item for item in scored_effects if item.get("negative_evidence")]
        if not penalizing_terms:
            return ParticleEvaluation(
                particle_id=particle.particle_id,
                old_weight=old_weight,
                new_weight=old_weight,
                multiplier=1.0,
                mean_support=0.0,
                mean_abs_error=0.0,
                effect_results=scored_effects or [{"reason": "no_particle_effects_observable_by_sensor", "negative_evidence": False}],
            )

        penalizing_terms.sort(key=lambda item: float(item.get("predicted_coverage", 0.0)), reverse=True)
        kept_terms = penalizing_terms[: self.negative_evidence_max_effects]
        signed_mean = sum(float(item.get("signed_update", 0.0)) for item in kept_terms) / max(1, len(kept_terms))
        multiplier = math.exp(obs_quality * signed_mean)
        new_weight = max(0.0, old_weight * multiplier)
        particle.weight = new_weight

        particle.evidence.setdefault("evaluations", [])
        particle.evidence["evaluations"].append(
            {
                "report_id": observation_output.get("report_id"),
                "observation_time": observation_output.get("report_date"),
                "quality": obs_quality,
                "old_weight": old_weight,
                "new_weight": new_weight,
                "multiplier": multiplier,
                "negative_evidence": True,
                "observable_effects": sorted(observable_effects),
                "effect_results": kept_terms,
            }
        )
        particle.evidence["evaluations"] = particle.evidence["evaluations"][-self.max_evaluation_records_per_particle :]

        return ParticleEvaluation(
            particle_id=particle.particle_id,
            old_weight=old_weight,
            new_weight=new_weight,
            multiplier=multiplier,
            mean_support=0.0,
            mean_abs_error=sum(float(item.get("predicted_coverage", 0.0)) for item in kept_terms) / max(1, len(kept_terms)),
            effect_results=kept_terms,
        )

    def evaluate_particle(
        self,
        particle: SourceHypothesisParticle,
        observation_output: Dict[str, Any],
        *,
        obs_lat: float,
        obs_lon: float,
        obs_time: datetime,
        obs_quality: float,
    ) -> ParticleEvaluation:
        effects = observed_effects_by_name(observation_output)
        effect_models_by_name = {
            str(model.get("effect")): model
            for model in particle.effect_models
            if isinstance(model, dict) and model.get("effect")
        }

        effect_results: List[Dict[str, Any]] = []
        if not effects:
            return self.evaluate_empty_observation(
                particle,
                observation_output,
                obs_lat=obs_lat,
                obs_lon=obs_lon,
                obs_time=obs_time,
                obs_quality=obs_quality,
                effect_models_by_name=effect_models_by_name,
            )

        signed_terms: List[float] = []
        support_values: List[float] = []
        abs_errors: List[float] = []

        for effect_name, effect_item in effects.items():
            observed_strength = item_score(effect_item, default=0.6)
            model = effect_models_by_name.get(effect_name)
            if model is None:
                predicted = 0.0
                signed = -self.unmatched_effect_penalty * observed_strength
                reason = "particle_has_no_matching_effect_model"
            else:
                predicted = predicted_coverage(
                    model,
                    observation_latitude=obs_lat,
                    observation_longitude=obs_lon,
                    observation_time_dt=obs_time,
                    default_cell_km=self.default_cell_km,
                )
                abs_error = abs(predicted - observed_strength)
                # Positive when prediction and observation agree, negative when
                # a strong observation appears where the hypothesis predicts low coverage.
                support = predicted * observed_strength
                contradiction = max(0.0, observed_strength - predicted)
                signed = self.support_strength * support - self.contradiction_strength * contradiction
                # If both are close, add a small agreement bonus even if values are moderate.
                signed += 0.25 * (1.0 - abs_error)
                reason = "matched_effect_model"
                support_values.append(support)
                abs_errors.append(abs_error)

            effect_results.append(
                {
                    "effect": effect_name,
                    "observed_strength": observed_strength,
                    "predicted_coverage": predicted,
                    "signed_update": signed,
                    "reason": reason,
                    "evidence": effect_item.get("evidence"),
                }
            )
            signed_terms.append(signed)

        incident_score = possible_incident_score(observation_output, particle.incident_type)
        if incident_score is not None:
            signed_terms.append(self.incident_support_strength * incident_score)

        signed_mean = sum(signed_terms) / max(1, len(signed_terms))
        multiplier = math.exp(obs_quality * signed_mean)
        old_weight = float(particle.weight)
        new_weight = max(0.0, old_weight * multiplier)
        particle.weight = new_weight

        # Store compact evaluation provenance on the particle itself.
        particle.evidence.setdefault("evaluations", [])
        particle.evidence["evaluations"].append(
            {
                "report_id": observation_output.get("report_id"),
                "observation_time": observation_output.get("report_date"),
                "quality": obs_quality,
                "old_weight": old_weight,
                "new_weight": new_weight,
                "multiplier": multiplier,
                "effect_results": effect_results,
            }
        )
        particle.evidence["evaluations"] = particle.evidence["evaluations"][-self.max_evaluation_records_per_particle :]

        return ParticleEvaluation(
            particle_id=particle.particle_id,
            old_weight=old_weight,
            new_weight=new_weight,
            multiplier=multiplier,
            mean_support=sum(support_values) / max(1, len(support_values)),
            mean_abs_error=sum(abs_errors) / max(1, len(abs_errors)),
            effect_results=effect_results,
        )

    def evaluate_new_particles_against_history(
        self,
        particles: Sequence[SourceHypothesisParticle],
        observation_history: Sequence[Dict[str, Any]],
        *,
        current_observation: Optional[Dict[str, Any]] = None,
        lookback_hours: float = 3.0,
        max_observations: int = 80,
        min_predicted_coverage: float = 0.25,
        time_decay_hours: Optional[float] = None,
    ) -> RetrospectiveEvaluationSummary:
        """Replay a bounded recent history against newly born particles.

        This is intentionally *not* a full smoothing pass.  It only evaluates
        newly born particles against recent observations that are temporally
        plausible and inside the particle's predicted propagation footprint.

        Guards against stale or unrelated history:
          * skip observations before the particle start time;
          * skip observations outside the current lookback window;
          * skip observations whose sensor/effects cannot test the particle;
          * skip observations where predicted coverage is below a scope gate;
          * weaken older history with an exponential freshness factor.
        """
        current_dt = observation_time(current_observation or {}) or now_utc()
        lookback_hours = max(0.0, float(lookback_hours))
        max_observations = max(0, int(max_observations))
        min_predicted_coverage = clamp01(float(min_predicted_coverage))
        time_decay_hours = float(time_decay_hours) if time_decay_hours is not None else max(0.1, lookback_hours / 2.0)

        skip_reasons: Dict[str, int] = {}
        evaluations: List[ParticleEvaluation] = []
        evaluated_obs_keys: set[str] = set()

        def skip(reason: str) -> None:
            skip_reasons[reason] = int(skip_reasons.get(reason, 0)) + 1

        if not particles or not observation_history or max_observations <= 0 or lookback_hours <= 0:
            return RetrospectiveEvaluationSummary(
                current_report_id=observation_report_id(current_observation or {}),
                evaluated_particles=0,
                evaluated_observations=0,
                skipped_observations=0,
                lookback_hours=lookback_hours,
                max_observations=max_observations,
                min_predicted_coverage=min_predicted_coverage,
                particle_evaluations=[],
                skip_reasons={},
            )

        cutoff_dt = current_dt - timedelta(hours=lookback_hours)
        # Work newest-first, then restore chronological order for selected items.
        selected_history: List[Tuple[datetime, Dict[str, Any]]] = []
        for obs in reversed(list(observation_history)):
            obs_dt = observation_time(obs)
            if obs_dt is None:
                skip("observation_missing_time")
                continue
            if obs_dt > current_dt:
                skip("observation_after_current_time")
                continue
            if obs_dt < cutoff_dt:
                # Since history is normally chronological, older entries beyond
                # the cutoff can be ignored without counting every old record.
                break
            if observation_location(obs) is None:
                skip("observation_missing_location")
                continue
            selected_history.append((obs_dt, obs))
            if len(selected_history) >= max_observations:
                break
        selected_history.reverse()

        current_id = observation_report_id(current_observation or {})
        for particle in particles:
            p_start = particle_start_datetime(particle)
            creator_ids = particle_creator_report_ids(particle)
            for obs_dt, obs in selected_history:
                obs_id = observation_report_id(obs)
                if obs_id and (obs_id == current_id or obs_id in creator_ids):
                    skip("same_as_current_or_creator_report")
                    continue
                if p_start is not None and obs_dt < p_start:
                    skip("observation_before_particle_start_time")
                    continue
                obs_loc = observation_location(obs)
                if obs_loc is None:
                    skip("observation_missing_location")
                    continue
                if not relevant_effect_model_names_for_observation(particle, obs):
                    skip("observation_not_relevant_to_particle_effects")
                    continue
                obs_lat, obs_lon = obs_loc
                max_cov = max_relevant_predicted_coverage(
                    particle,
                    obs,
                    obs_lat=obs_lat,
                    obs_lon=obs_lon,
                    obs_time=obs_dt,
                    default_cell_km=self.default_cell_km,
                )
                if max_cov < min_predicted_coverage:
                    skip("outside_particle_predicted_scope")
                    continue

                age_hours = max(0.0, (current_dt - obs_dt).total_seconds() / 3600.0)
                freshness = math.exp(-age_hours / max(0.1, time_decay_hours))
                obs_quality = observation_quality(obs) * max(0.15, freshness)
                ev = self.evaluate_particle(
                    particle,
                    obs,
                    obs_lat=obs_lat,
                    obs_lon=obs_lon,
                    obs_time=obs_dt,
                    obs_quality=obs_quality,
                )
                for item in ev.effect_results:
                    if isinstance(item, dict):
                        item["retrospective"] = True
                        item["retrospective_max_predicted_coverage"] = max_cov
                        item["retrospective_age_hours"] = round(age_hours, 3)
                        item["retrospective_freshness"] = round(freshness, 6)
                # Mark the compact particle provenance record that evaluate_particle just appended.
                try:
                    records = particle.evidence.get("evaluations") if isinstance(particle.evidence, dict) else None
                    if isinstance(records, list) and records:
                        records[-1]["retrospective"] = True
                        records[-1]["current_report_id"] = current_id
                        records[-1]["max_predicted_coverage_scope_gate"] = max_cov
                        records[-1]["history_age_hours"] = round(age_hours, 3)
                        records[-1]["history_freshness"] = round(freshness, 6)
                except Exception:
                    pass
                evaluations.append(ev)
                evaluated_obs_keys.add(str(obs_id or f"{obs_dt.isoformat()}|{obs_lat:.5f}|{obs_lon:.5f}"))

        return RetrospectiveEvaluationSummary(
            current_report_id=current_id,
            evaluated_particles=len({ev.particle_id for ev in evaluations}),
            evaluated_observations=len(evaluated_obs_keys),
            skipped_observations=sum(skip_reasons.values()),
            lookback_hours=lookback_hours,
            max_observations=max_observations,
            min_predicted_coverage=min_predicted_coverage,
            particle_evaluations=evaluations,
            skip_reasons=skip_reasons,
        )


    def select_relevant_negative_observations(
        self,
        particles: Sequence[SourceHypothesisParticle],
        candidate_observations: Sequence[Dict[str, Any]],
        *,
        current_observation: Optional[Dict[str, Any]] = None,
        lookback_hours: float = 5.0,
        max_observations_per_hour: int = 3,
        min_predicted_coverage: float = 0.25,
        max_total_observations: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Select a small lazy-retrieved set of cached negative observations.

        This is used by real-data positive-only replay.  The online stream can
        skip tens of thousands of ordinary/non-anomalous reports, while this
        selector pulls back a small number of normal observations that actually
        fall inside the propagation footprint of newly born particles.

        Selection constraints:
          * only clean negative observations are eligible;
          * observation must be inside the lookback window and not after current;
          * observation must be at/after at least one particle start time;
          * the sensor must be able to observe one of the particle effects;
          * predicted coverage for a relevant effect must exceed a scope gate;
          * keep at most ``max_observations_per_hour`` per observation hour.
        """
        current_dt = observation_time(current_observation or {}) or now_utc()
        lookback_hours = max(0.0, float(lookback_hours))
        max_per_hour = max(0, int(max_observations_per_hour))
        min_predicted_coverage = clamp01(float(min_predicted_coverage))
        if max_total_observations is None:
            max_total = max_per_hour * max(1, int(math.ceil(lookback_hours)))
        else:
            max_total = max(0, int(max_total_observations))

        skip_reasons: Dict[str, int] = {}
        selected_by_hour: Dict[str, List[Tuple[float, datetime, Dict[str, Any]]]] = {}
        candidate_count = 0

        def skip(reason: str) -> None:
            skip_reasons[reason] = int(skip_reasons.get(reason, 0)) + 1

        if not particles or not candidate_observations or lookback_hours <= 0 or max_per_hour <= 0 or max_total <= 0:
            return [], {
                "enabled": True,
                "candidate_observations": len(candidate_observations or []),
                "selected_observations": 0,
                "lookback_hours": lookback_hours,
                "max_observations_per_hour": max_per_hour,
                "max_total_observations": max_total,
                "min_predicted_coverage": min_predicted_coverage,
                "skip_reasons": {},
                "reason": "disabled_or_empty_inputs",
            }

        cutoff_dt = current_dt - timedelta(hours=lookback_hours)
        current_id = observation_report_id(current_observation or {})

        for obs in candidate_observations:
            candidate_count += 1
            if not is_empty_negative_observation(obs):
                skip("not_clean_negative")
                continue
            obs_dt = observation_time(obs)
            if obs_dt is None:
                skip("observation_missing_time")
                continue
            if obs_dt > current_dt:
                skip("observation_after_current_time")
                continue
            if obs_dt < cutoff_dt:
                skip("outside_lookback")
                continue
            obs_id = observation_report_id(obs)
            if current_id and obs_id == current_id:
                skip("same_as_current_observation")
                continue
            obs_loc = observation_location(obs)
            if obs_loc is None:
                skip("observation_missing_location")
                continue

            obs_lat, obs_lon = obs_loc
            best_score = 0.0
            best_particle_id: Optional[str] = None
            best_effect: Optional[str] = None

            for particle in particles:
                p_start = particle_start_datetime(particle)
                if p_start is not None and obs_dt < p_start:
                    continue
                relevant_names = relevant_effect_model_names_for_observation(particle, obs)
                if not relevant_names:
                    continue
                models = effect_models_by_name_for_particle(particle)
                for effect_name in relevant_names:
                    model = models.get(effect_name)
                    if model is None:
                        continue
                    cov = predicted_coverage(
                        model,
                        observation_latitude=obs_lat,
                        observation_longitude=obs_lon,
                        observation_time_dt=obs_dt,
                        default_cell_km=self.default_cell_km,
                    )
                    if cov > best_score:
                        best_score = cov
                        best_particle_id = getattr(particle, "particle_id", None)
                        best_effect = effect_name

            if best_score < min_predicted_coverage:
                skip("outside_particle_predicted_scope")
                continue

            # Coverage is primary; recency is secondary.  This favors negatives
            # that are actually useful for falsifying a propagated footprint.
            age_hours = max(0.0, (current_dt - obs_dt).total_seconds() / 3600.0)
            freshness = math.exp(-age_hours / max(0.1, lookback_hours / 2.0))
            score = float(best_score) * (0.75 + 0.25 * freshness)

            obs_copy = dict(obs)
            obs_copy.setdefault("_lazy_negative_retrieval", {})
            if isinstance(obs_copy["_lazy_negative_retrieval"], dict):
                obs_copy["_lazy_negative_retrieval"].update(
                    {
                        "selected": True,
                        "max_predicted_coverage": round(float(best_score), 6),
                        "best_particle_id": best_particle_id,
                        "best_effect": best_effect,
                        "age_hours": round(float(age_hours), 3),
                        "selection_score": round(float(score), 6),
                    }
                )

            hour_key = obs_dt.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0).isoformat()
            selected_by_hour.setdefault(hour_key, []).append((score, obs_dt, obs_copy))

        selected: List[Dict[str, Any]] = []
        hour_summaries: Dict[str, int] = {}
        for hour_key, items in sorted(selected_by_hour.items()):
            items.sort(key=lambda item: item[0], reverse=True)
            kept = [obs for _, _, obs in items[:max_per_hour]]
            kept.sort(key=lambda obs: observation_time(obs) or current_dt)
            selected.extend(kept)
            hour_summaries[hour_key] = len(kept)

        # Preserve chronological order for the downstream retrospective replay.
        selected.sort(key=lambda obs: observation_time(obs) or current_dt)
        if len(selected) > max_total:
            # If we must drop, keep the highest-coverage/most-relevant records
            # then restore chronological order.
            selected.sort(
                key=lambda obs: float(
                    ((obs.get("_lazy_negative_retrieval") or {}).get("selection_score"))
                    if isinstance(obs.get("_lazy_negative_retrieval"), dict)
                    else 0.0
                ),
                reverse=True,
            )
            selected = selected[:max_total]
            selected.sort(key=lambda obs: observation_time(obs) or current_dt)

        return selected, {
            "enabled": True,
            "candidate_observations": candidate_count,
            "selected_observations": len(selected),
            "lookback_hours": lookback_hours,
            "max_observations_per_hour": max_per_hour,
            "max_total_observations": max_total,
            "min_predicted_coverage": min_predicted_coverage,
            "hourly_selected_counts": hour_summaries,
            "selected_report_ids": [observation_report_id(obs) for obs in selected if observation_report_id(obs)],
            "skip_reasons": dict(skip_reasons),
        }


    def maintain(
        self,
        manager: HypothesisManager,
        *,
        max_active_particles: Optional[int] = None,
        spatially_distribute_particles: bool = True,
    ) -> int:
        """Normalize, prune, diversify, and update manager.active_particles.

        Returns the number of removed particles.
        """
        before = len(manager.active_particles)
        particles = list(manager.active_particles.values())
        if not particles:
            return 0

        max_weight = max((p.weight for p in particles), default=0.0)
        if max_weight > 0 and self.min_relative_weight > 0:
            particles = [p for p in particles if p.weight >= max_weight * self.min_relative_weight]

        budget = int(max_active_particles or manager.max_active_particles)
        if len(particles) > budget:
            if spatially_distribute_particles:
                particles = select_top_spatially_uniform_particles(
                    particles,
                    max_particles=budget,
                    normalize_weights_for_selected=False,
                )
            else:
                particles = sorted(particles, key=lambda p: p.weight, reverse=True)[:budget]

        normalize_particle_weights(particles)
        manager.active_particles = {p.particle_id: p for p in particles}
        return max(0, before - len(particles))

    def evaluate_and_maintain(
        self,
        manager: HypothesisManager,
        observation_output: Dict[str, Any],
        *,
        max_active_particles: Optional[int] = None,
        spatially_distribute_particles: bool = True,
    ) -> EvaluationSummary:
        before = len(manager.active_particles)
        obs_quality = observation_quality(observation_output)
        obs_loc = observation_location(observation_output)
        obs_dt = observation_time(observation_output)

        evaluations: List[ParticleEvaluation] = []
        if before > 0 and obs_loc is not None and obs_dt is not None:
            obs_lat, obs_lon = obs_loc
            for particle in list(manager.active_particles.values()):
                evaluations.append(
                    self.evaluate_particle(
                        particle,
                        observation_output,
                        obs_lat=obs_lat,
                        obs_lon=obs_lon,
                        obs_time=obs_dt,
                        obs_quality=obs_quality,
                    )
                )

        removed = self.maintain(
            manager,
            max_active_particles=max_active_particles,
            spatially_distribute_particles=spatially_distribute_particles,
        )
        return EvaluationSummary(
            report_id=observation_output.get("report_id"),
            evaluated_particles=len(evaluations),
            removed_particles=removed,
            active_particles_before=before,
            active_particles_after=len(manager.active_particles),
            observation_quality=obs_quality,
            particle_evaluations=evaluations,
        )


def write_evaluation_summary_jsonl(path: str | Path, summary: EvaluationSummary) -> None:
    append_jsonl(path, [summary.to_dict()])


def iter_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as infile:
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


def main() -> int:
    """Batch/dev entry point.

    This is mostly useful for replaying observation-model outputs against a saved
    active hypothesis state. In the live system, full_pipeline.py constructs and
    calls HypothesisEvaluator directly.
    """
    OBSERVATION_MODEL_OUTPUTS_PATH = Path("detection/outputs/observation_model_outputs_stream.jsonl")
    ACTIVE_SET_PATH = Path("detection/hypotheses/active_hypotheses.json")
    EVALUATION_OUTPUT_PATH = Path("detection/hypotheses/hypothesis_evaluations.jsonl")

    if not ACTIVE_SET_PATH.exists():
        log(f"No active hypothesis state found at {ACTIVE_SET_PATH}; run full_pipeline.py first.")
        return 1

    try:
        from hypothesis_proposal import load_vocabulary, load_grid_config_from_server_or_file  # type: ignore
    except Exception:
        from detection.hypothesis_proposal import load_vocabulary, load_grid_config_from_server_or_file  # type: ignore

    SCRIPT_DIR = Path(__file__).resolve().parent
    allowed_effects = load_vocabulary(SCRIPT_DIR / "observation_effects.txt")
    allowed_incidents = load_vocabulary(SCRIPT_DIR / "filtered_incidents.txt")
    grid_config, grid_server = load_grid_config_from_server_or_file()

    manager = HypothesisManager(
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        grid_config=grid_config,
        prop_model_dir=Path("detection/prop_models"),
        max_active_particles=100,
    )
    state = json.loads(ACTIVE_SET_PATH.read_text())
    for item in state.get("particles", []):
        particle = SourceHypothesisParticle(**item)
        manager.active_particles[particle.particle_id] = particle

    evaluator = HypothesisEvaluator(default_cell_km=(grid_config.cell_km if grid_config else 0.25))
    if EVALUATION_OUTPUT_PATH.exists():
        EVALUATION_OUTPUT_PATH.unlink()

    count = 0
    for obs in iter_jsonl(OBSERVATION_MODEL_OUTPUTS_PATH):
        summary = evaluator.evaluate_and_maintain(manager, obs, max_active_particles=100)
        write_evaluation_summary_jsonl(EVALUATION_OUTPUT_PATH, summary)
        count += 1

    manager.save_active_set(ACTIVE_SET_PATH)
    if grid_server is not None and manager.grid_config is not None:
        grid_server.highlight_particles(
            manager.active_set(),
            layer_name="source_hypotheses",
            cell_km=manager.grid_config.cell_km,
            visible=True,
            max_particles=100,
        )
    log(f"Evaluated {count} observation-model output(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
