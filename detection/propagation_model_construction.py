#!/usr/bin/env python3
"""Construct reusable propagation-model templates for incident types.

This module implements the propagation-model construction stage:

    M_j = B_prop(c_j, E_i, X)

but persists the result at the *incident-type* level rather than the individual
hypothesis level. For example, once a `wildfire` propagation model template is
created, future wildfire hypotheses reuse:

    detection/prop_models/wildfire_propagation_model.json

The reusable template says which effects should have propagation models and what
model family/parameters should be used. Runtime-specific values such as source
latitude, source longitude, and start time are intentionally not baked into the
reusable file. They are bound later with `instantiate_model_for_hypothesis(...)`.

Each instantiated effect model estimates:

    C_effect(g, t | h_j) in [0, 1]

where 0 means the effect is not expected at grid cell g/time t and 1 means the
effect is strongly expected.

For easier development, edit settings directly inside main().
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Sequence

Level = Literal["low", "medium", "high"]
ModelFamily = Literal["field", "network", "local"]

LEVEL_TO_SCORE: Dict[Level, float] = {
    "low": 0.2,
    "medium": 0.6,
    "high": 1.0,
}
VALID_LEVELS = set(LEVEL_TO_SCORE)

RUNTIME_BINDINGS = ["source_latitude", "source_longitude", "start_time"]


# ---------------------------------------------------------------------------
# Model catalog
# ---------------------------------------------------------------------------

# These are model interfaces/configuration families. Downstream inference code
# should implement each named model so it consumes the parameters here and
# returns C_effect(g,t|h_j) in [0, 1].
MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "field_anisotropic_kernel": {
        "family": "field",
        "description": (
            "Continuous spatiotemporal field with directional spread. Useful for "
            "smoke, fire spread, flood/water flow, or any effect shaped by wind, "
            "terrain, or a dominant direction."
        ),
        "suitable_effects": [
            "possible_smoke_or_haze",
            "visible_flames_or_fire",
            "standing_or_flowing_water",
        ],
        "template_parameters": {
            "initial_radius_km": "float >= 0",
            "spread_speed_kmph": "float >= 0",
            "decay_length_km": "float > 0",
            "time_decay_hours": "float > 0",
            "direction_degrees": "float in [0,360), optional/null; bound from context if available",
            "anisotropy_ratio": "float >= 1",
            "peak_intensity": "float in [0,1]",
        },
        "runtime_bindings": RUNTIME_BINDINGS,
    },
    "field_radial_decay": {
        "family": "field",
        "description": (
            "Continuous spatiotemporal field with approximately isotropic spread. "
            "Useful for compact effects where direction is unknown or not needed."
        ),
        "suitable_effects": [
            "visible_flames_or_fire",
            "standing_or_flowing_water",
            "visible_damage_or_debris",
            "emergency_vehicle_presence",
        ],
        "template_parameters": {
            "initial_radius_km": "float >= 0",
            "spread_speed_kmph": "float >= 0",
            "decay_length_km": "float > 0",
            "time_decay_hours": "float > 0",
            "peak_intensity": "float in [0,1]",
        },
        "runtime_bindings": RUNTIME_BINDINGS,
    },
    "network_road_diffusion": {
        "family": "network",
        "description": (
            "Directed diffusion over a road graph. Useful for congestion, road "
            "closures, barricades, evacuation traffic, and effects that propagate "
            "through road links rather than Euclidean space."
        ),
        "suitable_effects": [
            "stopped_or_slow_traffic",
            "high_vehicle_density",
            "road_blockage_or_barricade",
            "emergency_vehicle_presence",
        ],
        "template_parameters": {
            "network_type": "road",
            "directionality": "upstream|downstream|bidirectional",
            "diffusion_speed_kmph": "float >= 0",
            "hop_decay": "float in (0,1]",
            "max_hops": "integer >= 0",
            "time_decay_hours": "float > 0",
            "peak_intensity": "float in [0,1]",
        },
        "runtime_bindings": RUNTIME_BINDINGS,
    },
    "network_pedestrian_diffusion": {
        "family": "network",
        "description": (
            "Diffusion over a walkable/crowd-movement graph or local street graph. "
            "Useful for protests, demonstrations, evacuations, school-closing crowds, "
            "or other pedestrian-density effects."
        ),
        "suitable_effects": [
            "high_pedestrian_density",
            "road_blockage_or_barricade",
            "emergency_vehicle_presence",
        ],
        "template_parameters": {
            "network_type": "pedestrian",
            "directionality": "bidirectional|outward|inward",
            "diffusion_speed_kmph": "float >= 0",
            "hop_decay": "float in (0,1]",
            "max_hops": "integer >= 0",
            "time_decay_hours": "float > 0",
            "peak_intensity": "float in [0,1]",
        },
        "runtime_bindings": RUNTIME_BINDINGS,
    },
    "local_static_presence": {
        "family": "local",
        "description": (
            "A compact local kernel for effects expected near the incident source "
            "that do not naturally propagate far."
        ),
        "suitable_effects": [
            "emergency_vehicle_presence",
            "visible_damage_or_debris",
            "road_blockage_or_barricade",
            "visible_flames_or_fire",
            "high_pedestrian_density",
        ],
        "template_parameters": {
            "radius_km": "float >= 0",
            "time_decay_hours": "float > 0",
            "peak_intensity": "float in [0,1]",
        },
        "runtime_bindings": RUNTIME_BINDINGS,
    },
}

EFFECT_MODEL_PREFERENCES: Dict[str, List[str]] = {
    "possible_smoke_or_haze": ["field_anisotropic_kernel", "field_radial_decay"],
    "visible_flames_or_fire": ["field_radial_decay", "field_anisotropic_kernel", "local_static_presence"],
    "standing_or_flowing_water": ["field_anisotropic_kernel", "field_radial_decay"],
    "stopped_or_slow_traffic": ["network_road_diffusion"],
    "high_vehicle_density": ["network_road_diffusion"],
    "road_blockage_or_barricade": ["network_road_diffusion", "local_static_presence"],
    "high_pedestrian_density": ["network_pedestrian_diffusion", "local_static_presence"],
    "emergency_vehicle_presence": ["local_static_presence", "network_road_diffusion"],
    "visible_damage_or_debris": ["local_static_presence", "field_radial_decay"],
}

DEFAULT_EFFECTS_BY_INCIDENT: Dict[str, List[str]] = {
    "active shooter situation": [
        "emergency_vehicle_presence",
        "high_pedestrian_density",
        "road_blockage_or_barricade",
    ],
    "civil protest": [
        "high_pedestrian_density",
        "road_blockage_or_barricade",
        "stopped_or_slow_traffic",
    ],
    "demonstration": [
        "high_pedestrian_density",
        "road_blockage_or_barricade",
        "stopped_or_slow_traffic",
    ],
    "fire": [
        "visible_flames_or_fire",
        "possible_smoke_or_haze",
        "emergency_vehicle_presence",
        "visible_damage_or_debris",
    ],
    "home crime": [
        "emergency_vehicle_presence",
        "visible_damage_or_debris",
    ],
    "road vehicle accident": [
        "stopped_or_slow_traffic",
        "high_vehicle_density",
        "visible_damage_or_debris",
        "emergency_vehicle_presence",
    ],
    "wildfire": [
        "possible_smoke_or_haze",
        "visible_flames_or_fire",
        "road_blockage_or_barricade",
        "stopped_or_slow_traffic",
    ],
    "bomb threat": [
        "emergency_vehicle_presence",
        "road_blockage_or_barricade",
        "high_pedestrian_density",
    ],
    "dangerous person threat": [
        "emergency_vehicle_presence",
        "high_pedestrian_density",
        "road_blockage_or_barricade",
    ],
    "flood": [
        "standing_or_flowing_water",
        "road_blockage_or_barricade",
        "stopped_or_slow_traffic",
    ],
    "industrial crime": [
        "visible_damage_or_debris",
        "possible_smoke_or_haze",
        "emergency_vehicle_presence",
    ],
    "road closure": [
        "road_blockage_or_barricade",
        "stopped_or_slow_traffic",
        "high_vehicle_density",
    ],
    "school closing": [
        "high_vehicle_density",
        "high_pedestrian_density",
        "road_blockage_or_barricade",
    ],
    "terrorist incident": [
        "visible_damage_or_debris",
        "emergency_vehicle_presence",
        "road_blockage_or_barricade",
        "high_pedestrian_density",
    ],
}


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EffectModelTemplate:
    effect: str
    model_family: ModelFamily
    model_name: str
    template_parameters: Dict[str, Any]
    confidence_level: Level
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "effect": self.effect,
            "model_family": self.model_family,
            "model_name": self.model_name,
            "output_semantics": f"C_{self.effect}(g,t|h_j) in [0,1]",
            "template_parameters": self.template_parameters,
            "runtime_bindings": list(MODEL_CATALOG[self.model_name]["runtime_bindings"]),
            "confidence_level": self.confidence_level,
            "confidence_score": LEVEL_TO_SCORE[self.confidence_level],
            "rationale": self.rationale,
        }


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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


def load_hypotheses(path: Optional[str | Path], fallback: Dict[str, Any]) -> List[Dict[str, Any]]:
    if path is None:
        return [fallback]
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return list(iter_jsonl(path))
    with path.open("r", encoding="utf-8") as infile:
        value = json.load(infile)
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        if isinstance(value.get("hypotheses"), list):
            return [item for item in value["hypotheses"] if isinstance(item, dict)]
        return [value]
    raise ValueError(f"Could not read incident hypotheses from {path}")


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


def get_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists() and not path.is_absolute():
        fallback = Path(__file__).resolve().parent / path
        if fallback.exists():
            path = fallback
    with path.open("r", encoding="utf-8") as infile:
        value = json.load(infile)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in config file: {path}")
    return value


def disable_langsmith_tracing() -> None:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ.pop("LANGSMITH_API_KEY", None)
    os.environ.pop("LANGCHAIN_API_KEY", None)


def build_langchain_chatopenai(
    *,
    config_path: str | Path,
    model: str,
    temperature: float,
) -> Any:
    config = get_config(config_path)
    openai = config.get("openai")
    if not isinstance(openai, dict) or not openai.get("api"):
        raise ValueError(f"Missing config['openai']['api'] in {config_path}")

    disable_langsmith_tracing()
    os.environ["OPENAI_API_KEY"] = str(openai["api"])

    try:
        from langchain_openai import ChatOpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "LangChain backend requires `pip install langchain-openai langchain-core`."
        ) from exc

    return ChatOpenAI(model=model, temperature=temperature)


def extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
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
        raise ValueError("Model response was not a JSON object")
    return value


def invoke_langchain_json(llm: Any, prompt: str) -> Dict[str, Any]:
    try:
        from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
    except ImportError as exc:
        raise RuntimeError("LangChain backend requires `pip install langchain-core`.") from exc

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You construct reusable propagation-model templates for an "
                    "incident inference system. Return only valid JSON and obey "
                    "the allowed labels/model catalog."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "\n".join(str(part) for part in content)
    return extract_json_object(str(content))


# ---------------------------------------------------------------------------
# Hypothesis normalization
# ---------------------------------------------------------------------------


def normalize_level(value: Any, default: Level = "medium") -> Level:
    level = str(value or default).strip().lower()
    if level in VALID_LEVELS:
        return level  # type: ignore[return-value]
    return default


def get_incident_type(hypothesis_or_type: Dict[str, Any] | str) -> str:
    if isinstance(hypothesis_or_type, str):
        return hypothesis_or_type.strip()
    return str(
        hypothesis_or_type.get("incident_type")
        or hypothesis_or_type.get("incident")
        or hypothesis_or_type.get("name")
        or ""
    ).strip()


def get_incident_id(hypothesis: Dict[str, Any]) -> str:
    return str(
        hypothesis.get("incident_id")
        or hypothesis.get("hypothesis_id")
        or hypothesis.get("id")
        or f"incident_{slugify(get_incident_type(hypothesis))}"
    )


def get_source_location(hypothesis: Dict[str, Any]) -> Dict[str, Optional[float]]:
    source = hypothesis.get("source") or hypothesis.get("location") or hypothesis.get("source_location") or {}
    if not isinstance(source, dict):
        source = {}

    lat = source.get("latitude", source.get("lat", hypothesis.get("latitude", hypothesis.get("lat"))))
    lon = source.get("longitude", source.get("lon", hypothesis.get("longitude", hypothesis.get("lon"))))

    def as_float(value: Any) -> Optional[float]:
        try:
            if value is None or value == "":
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    return {"latitude": as_float(lat), "longitude": as_float(lon)}


def get_start_time(hypothesis: Dict[str, Any]) -> Optional[str]:
    source = hypothesis.get("source")
    source_start_time = source.get("start_time") if isinstance(source, dict) else None
    value = (
        hypothesis.get("start_time")
        or hypothesis.get("time")
        or hypothesis.get("report_date")
        or source_start_time
    )
    return str(value) if value is not None else None


def get_observed_effects(hypothesis: Dict[str, Any], allowed_effects: Sequence[str]) -> List[Dict[str, Any]]:
    allowed = set(allowed_effects)
    raw = hypothesis.get("observed_effects") or hypothesis.get("effects") or hypothesis.get("effect_evidence") or []
    effects: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                name = item
                level: Level = "medium"
                score = LEVEL_TO_SCORE[level]
                evidence = "Provided as an observed effect."
            elif isinstance(item, dict):
                name = str(item.get("name") or item.get("effect") or item.get("label") or "")
                level = normalize_level(item.get("level"), default="medium")
                try:
                    score = float(item.get("score", LEVEL_TO_SCORE[level]))
                except (TypeError, ValueError):
                    score = LEVEL_TO_SCORE[level]
                evidence = str(item.get("evidence") or item.get("rationale") or "")
            else:
                continue
            if name in allowed:
                effects.append(
                    {
                        "name": name,
                        "level": level,
                        "score": max(0.0, min(1.0, score)),
                        "evidence": evidence,
                    }
                )
    return dedupe_effect_dicts(effects)


def dedupe_effect_dicts(effects: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[str, Dict[str, Any]] = {}
    for effect in effects:
        name = str(effect.get("name") or "")
        if not name:
            continue
        score = float(effect.get("score", LEVEL_TO_SCORE[normalize_level(effect.get("level"))]))
        old = best.get(name)
        if old is None or score > float(old.get("score", 0.0)):
            best[name] = effect
    return sorted(best.values(), key=lambda item: (-float(item.get("score", 0.0)), str(item.get("name"))))


def candidate_effects_for_incident_type(
    incident_type: str,
    *,
    allowed_effects: Sequence[str],
    max_effect_models: int,
    evidence_hypothesis: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Choose candidate effects for an incident-type template.

    Observed effects from one hypothesis can influence priority, but the final
    saved file remains generic for the incident type and does not store that
    hypothesis's location/time.
    """
    allowed = set(allowed_effects)
    candidates: List[Dict[str, Any]] = []

    if evidence_hypothesis is not None:
        candidates.extend(get_observed_effects(evidence_hypothesis, allowed_effects))

    for effect_name in DEFAULT_EFFECTS_BY_INCIDENT.get(incident_type, []):
        if effect_name in allowed and all(item["name"] != effect_name for item in candidates):
            candidates.append(
                {
                    "name": effect_name,
                    "level": "medium",
                    "score": LEVEL_TO_SCORE["medium"],
                    "evidence": f"Default reusable effect commonly associated with incident type '{incident_type}'.",
                }
            )

    return candidates[:max_effect_models]


def validate_incident_type(incident_type: str, allowed_incidents: Sequence[str]) -> None:
    if incident_type not in set(allowed_incidents):
        raise ValueError(
            f"Incident type {incident_type!r} is not in the allowed incident vocabulary: "
            f"{list(allowed_incidents)}"
        )


# ---------------------------------------------------------------------------
# Template parameters and validation
# ---------------------------------------------------------------------------


def heuristic_choose_model(effect: str, incident_type: str) -> str:
    preferred = EFFECT_MODEL_PREFERENCES.get(effect)
    if not preferred:
        return "local_static_presence"

    if incident_type in {"wildfire", "fire"} and effect == "possible_smoke_or_haze":
        return "field_anisotropic_kernel"
    if incident_type in {"road closure", "road vehicle accident", "wildfire", "flood"} and effect in {
        "stopped_or_slow_traffic",
        "high_vehicle_density",
        "road_blockage_or_barricade",
    }:
        return "network_road_diffusion"
    if incident_type in {"civil protest", "demonstration", "school closing"} and effect == "high_pedestrian_density":
        return "network_pedestrian_diffusion"
    return preferred[0]


def default_template_parameters(model_name: str, *, effect: str, incident_type: str) -> Dict[str, Any]:
    """Reusable default parameters, excluding source lat/lon/start time."""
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
        if effect == "visible_flames_or_fire":
            params.update({"spread_speed_kmph": 1.0, "decay_length_km": 2.0, "anisotropy_ratio": 1.5})
        elif effect == "standing_or_flowing_water":
            params.update({"spread_speed_kmph": 2.0, "decay_length_km": 4.0, "anisotropy_ratio": 1.8})
        if incident_type == "wildfire" and effect == "possible_smoke_or_haze":
            params.update({"spread_speed_kmph": 8.0, "decay_length_km": 12.0, "time_decay_hours": 8.0})
        return params

    if model_name == "field_radial_decay":
        params = {
            "initial_radius_km": 0.25,
            "spread_speed_kmph": 0.5,
            "decay_length_km": 1.5,
            "time_decay_hours": 4.0,
            "peak_intensity": 0.9,
        }
        if effect == "standing_or_flowing_water":
            params.update({"initial_radius_km": 0.5, "spread_speed_kmph": 1.5, "decay_length_km": 3.0})
        return params

    if model_name == "network_road_diffusion":
        params = {
            "network_type": "road",
            "directionality": "bidirectional",
            "diffusion_speed_kmph": 25.0,
            "hop_decay": 0.65,
            "max_hops": 8,
            "time_decay_hours": 3.0,
            "peak_intensity": 0.85,
        }
        if effect == "road_blockage_or_barricade":
            params.update({"diffusion_speed_kmph": 0.0, "hop_decay": 0.5, "max_hops": 3, "time_decay_hours": 8.0})
        elif effect == "stopped_or_slow_traffic":
            params.update({"directionality": "upstream", "diffusion_speed_kmph": 15.0, "max_hops": 10})
        elif effect == "high_vehicle_density":
            params.update({"directionality": "upstream", "diffusion_speed_kmph": 20.0, "max_hops": 10})
        return params

    if model_name == "network_pedestrian_diffusion":
        return {
            "network_type": "pedestrian",
            "directionality": "bidirectional",
            "diffusion_speed_kmph": 4.5,
            "hop_decay": 0.7,
            "max_hops": 8,
            "time_decay_hours": 2.5,
            "peak_intensity": 0.8,
        }

    if model_name == "local_static_presence":
        params = {
            "radius_km": 0.5,
            "time_decay_hours": 6.0,
            "peak_intensity": 0.8,
        }
        if effect == "emergency_vehicle_presence":
            params.update({"radius_km": 1.0, "time_decay_hours": 3.0})
        elif effect == "visible_damage_or_debris":
            params.update({"radius_km": 0.3, "time_decay_hours": 12.0})
        return params

    raise ValueError(f"Unknown model_name: {model_name}")


def clamp_float(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = default
    return max(lo, min(hi, x))


def positive_float(value: Any, default: float, *, allow_zero: bool = False) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = default
    if allow_zero:
        return max(0.0, x)
    return max(1e-9, x)


def nonnegative_int(value: Any, default: int) -> int:
    try:
        x = int(value)
    except (TypeError, ValueError):
        x = default
    return max(0, x)


def normalize_direction_degrees(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value) % 360.0
    except (TypeError, ValueError):
        return None


def normalize_template_parameters(
    model_name: str,
    params: Dict[str, Any],
    *,
    effect: str,
    incident_type: str,
) -> Dict[str, Any]:
    """Normalize reusable model params and remove runtime-specific bindings."""
    base = default_template_parameters(model_name, effect=effect, incident_type=incident_type)
    merged = {**base, **(params or {})}

    # Never bake source-specific values into the reusable incident-type model.
    for runtime_key in RUNTIME_BINDINGS:
        merged.pop(runtime_key, None)
    merged.pop("source_lat", None)
    merged.pop("source_lon", None)
    merged.pop("latitude", None)
    merged.pop("longitude", None)

    if model_name in {"field_anisotropic_kernel", "field_radial_decay"}:
        merged["initial_radius_km"] = positive_float(merged.get("initial_radius_km"), base["initial_radius_km"], allow_zero=True)
        merged["spread_speed_kmph"] = positive_float(merged.get("spread_speed_kmph"), base["spread_speed_kmph"], allow_zero=True)
        merged["decay_length_km"] = positive_float(merged.get("decay_length_km"), base["decay_length_km"])
        merged["time_decay_hours"] = positive_float(merged.get("time_decay_hours"), base["time_decay_hours"])
        merged["peak_intensity"] = clamp_float(merged.get("peak_intensity"), 0.0, 1.0, base["peak_intensity"])
        if model_name == "field_anisotropic_kernel":
            merged["direction_degrees"] = normalize_direction_degrees(merged.get("direction_degrees"))
            merged["anisotropy_ratio"] = max(1.0, positive_float(merged.get("anisotropy_ratio"), base["anisotropy_ratio"]))
        return merged

    if model_name in {"network_road_diffusion", "network_pedestrian_diffusion"}:
        merged["network_type"] = "road" if model_name == "network_road_diffusion" else "pedestrian"
        allowed_directionality = (
            {"upstream", "downstream", "bidirectional"}
            if model_name == "network_road_diffusion"
            else {"bidirectional", "outward", "inward"}
        )
        if merged.get("directionality") not in allowed_directionality:
            merged["directionality"] = base["directionality"]
        merged["diffusion_speed_kmph"] = positive_float(merged.get("diffusion_speed_kmph"), base["diffusion_speed_kmph"], allow_zero=True)
        merged["hop_decay"] = clamp_float(merged.get("hop_decay"), 1e-6, 1.0, base["hop_decay"])
        merged["max_hops"] = nonnegative_int(merged.get("max_hops"), base["max_hops"])
        merged["time_decay_hours"] = positive_float(merged.get("time_decay_hours"), base["time_decay_hours"])
        merged["peak_intensity"] = clamp_float(merged.get("peak_intensity"), 0.0, 1.0, base["peak_intensity"])
        return merged

    if model_name == "local_static_presence":
        merged["radius_km"] = positive_float(merged.get("radius_km"), base["radius_km"], allow_zero=True)
        merged["time_decay_hours"] = positive_float(merged.get("time_decay_hours"), base["time_decay_hours"])
        merged["peak_intensity"] = clamp_float(merged.get("peak_intensity"), 0.0, 1.0, base["peak_intensity"])
        return merged

    return merged


def validate_effect_templates_payload(
    payload: Dict[str, Any],
    *,
    incident_type: str,
    allowed_effects: Sequence[str],
    max_effect_models: int,
) -> List[EffectModelTemplate]:
    allowed_effect_set = set(allowed_effects)
    raw_models = payload.get("effect_models") or payload.get("models") or []
    if not isinstance(raw_models, list):
        raw_models = []

    templates: List[EffectModelTemplate] = []
    seen_effects: set[str] = set()

    for item in raw_models:
        if not isinstance(item, dict):
            continue

        effect = str(item.get("effect") or item.get("name") or item.get("label") or "").strip()
        if effect not in allowed_effect_set or effect in seen_effects:
            continue

        model_name = str(item.get("model_name") or item.get("model") or "").strip()
        if model_name not in MODEL_CATALOG:
            model_name = heuristic_choose_model(effect, incident_type)

        catalog_item = MODEL_CATALOG[model_name]
        if effect not in catalog_item["suitable_effects"]:
            model_name = heuristic_choose_model(effect, incident_type)
            catalog_item = MODEL_CATALOG[model_name]

        raw_params = item.get("template_parameters") or item.get("parameters")
        if not isinstance(raw_params, dict):
            raw_params = {}

        templates.append(
            EffectModelTemplate(
                effect=effect,
                model_family=catalog_item["family"],
                model_name=model_name,
                template_parameters=normalize_template_parameters(
                    model_name,
                    raw_params,
                    effect=effect,
                    incident_type=incident_type,
                ),
                confidence_level=normalize_level(item.get("confidence_level"), default="medium"),
                rationale=str(item.get("rationale") or item.get("reason") or "LLM-selected reusable propagation model."),
            )
        )
        seen_effects.add(effect)
        if len(templates) >= max_effect_models:
            break

    if not templates:
        templates = heuristic_construct_effect_templates(
            incident_type,
            allowed_effects=allowed_effects,
            max_effect_models=max_effect_models,
        )

    return templates[:max_effect_models]


# ---------------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------------


def heuristic_construct_effect_templates(
    incident_type: str,
    *,
    allowed_effects: Sequence[str],
    max_effect_models: int,
    evidence_hypothesis: Optional[Dict[str, Any]] = None,
) -> List[EffectModelTemplate]:
    templates: List[EffectModelTemplate] = []
    for effect_item in candidate_effects_for_incident_type(
        incident_type,
        allowed_effects=allowed_effects,
        max_effect_models=max_effect_models,
        evidence_hypothesis=evidence_hypothesis,
    ):
        effect = effect_item["name"]
        model_name = heuristic_choose_model(effect, incident_type)
        catalog_item = MODEL_CATALOG[model_name]
        templates.append(
            EffectModelTemplate(
                effect=effect,
                model_family=catalog_item["family"],
                model_name=model_name,
                template_parameters=default_template_parameters(model_name, effect=effect, incident_type=incident_type),
                confidence_level=normalize_level(effect_item.get("level"), default="medium"),
                rationale=(
                    f"Reusable heuristic selection for effect '{effect}' under incident type "
                    f"'{incident_type}'. {effect_item.get('evidence', '')}"
                ).strip(),
            )
        )
    return templates[:max_effect_models]


def propagation_model_prompt(
    incident_type: str,
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    max_effect_models: int,
    evidence_hypothesis: Optional[Dict[str, Any]] = None,
) -> str:
    candidates = candidate_effects_for_incident_type(
        incident_type,
        allowed_effects=allowed_effects,
        max_effect_models=max_effect_models * 2,
        evidence_hypothesis=evidence_hypothesis,
    )
    catalog_for_prompt = {
        name: {
            "family": item["family"],
            "description": item["description"],
            "suitable_effects": item["suitable_effects"],
            "template_parameters": item["template_parameters"],
            "runtime_bindings": item["runtime_bindings"],
        }
        for name, item in MODEL_CATALOG.items()
    }

    return f"""
You are the propagation model constructor B_prop for an incident inference system.
Create ONE reusable propagation-model template for the incident type below.
The saved template may be reused for future hypotheses of the same incident type.

Allowed incident types:
{json.dumps(list(allowed_incidents), ensure_ascii=False)}

Allowed effect labels:
{json.dumps(list(allowed_effects), ensure_ascii=False)}

Incident type to construct:
{json.dumps(incident_type, ensure_ascii=False)}

Candidate effects to consider, ordered by evidence/default priority:
{json.dumps(candidates, ensure_ascii=False, indent=2, sort_keys=True)}

Available propagation model catalog. Choose model_name exactly from this catalog:
{json.dumps(catalog_for_prompt, ensure_ascii=False, indent=2, sort_keys=True)}

Rules:
- Return at most {max_effect_models} effect models.
- Every effect must be from the allowed effect labels exactly as written.
- Every model_name must be from the catalog exactly as written.
- Use field models for spatial fields like smoke, fire, water, and local physical damage.
- Use network models for road-based, pedestrian, traffic, closure, or crowd effects.
- DO NOT include source_latitude, source_longitude, latitude, longitude, start_time, or report_date in template_parameters.
- Runtime-specific fields will be bound later from each hypothesis using runtime_bindings.
- Include only reusable default parameters that should make sense across incidents of this type.
- Use confidence_level low/medium/high to express confidence in this effect model.
- Do not add incident labels here; this stage only constructs propagation models for effects.

Optional evidence hypothesis. Use it only as weak evidence for choosing defaults; do not bake its coordinates or time into the saved template:
{json.dumps(evidence_hypothesis or {}, ensure_ascii=False, indent=2, sort_keys=True)}

Return only valid JSON with this exact shape:
{{
  "effect_models": [
    {{
      "effect": "effect_label",
      "model_name": "catalog_model_name",
      "template_parameters": {{"param": "value"}},
      "confidence_level": "low|medium|high",
      "rationale": "short reason"
    }}
  ]
}}
""".strip()


def llm_construct_effect_templates(
    incident_type: str,
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    max_effect_models: int,
    llm: Any,
    evidence_hypothesis: Optional[Dict[str, Any]] = None,
) -> List[EffectModelTemplate]:
    prompt = propagation_model_prompt(
        incident_type,
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        max_effect_models=max_effect_models,
        evidence_hypothesis=evidence_hypothesis,
    )
    payload = invoke_langchain_json(llm, prompt)
    return validate_effect_templates_payload(
        payload,
        incident_type=incident_type,
        allowed_effects=allowed_effects,
        max_effect_models=max_effect_models,
    )


def construct_incident_propagation_model(
    incident_type: str,
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    max_effect_models: int,
    model_backend: str = "heuristic",
    llm: Optional[Any] = None,
    model_name: str = "heuristic",
    evidence_hypothesis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    incident_type = get_incident_type(incident_type)
    validate_incident_type(incident_type, allowed_incidents)

    if model_backend == "langchain":
        if llm is None:
            raise ValueError("model_backend='langchain' requires an llm object")
        templates = llm_construct_effect_templates(
            incident_type,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            max_effect_models=max_effect_models,
            llm=llm,
            evidence_hypothesis=evidence_hypothesis,
        )
    elif model_backend == "heuristic":
        templates = heuristic_construct_effect_templates(
            incident_type,
            allowed_effects=allowed_effects,
            max_effect_models=max_effect_models,
            evidence_hypothesis=evidence_hypothesis,
        )
    else:
        raise ValueError(f"Unsupported model_backend: {model_backend!r}")

    return {
        "schema_version": "propagation_model_construction.v2",
        "created_at": now_utc_iso(),
        "incident_type": incident_type,
        "model_scope": "incident_type_template",
        "reusable_across_hypotheses": True,
        "max_effect_models": max_effect_models,
        "effect_models": [template.to_dict() for template in templates],
        "runtime_binding_policy": {
            "description": (
                "This file is reusable for the incident type. Bind source_latitude, "
                "source_longitude, and start_time from each concrete source hypothesis "
                "when instantiating the model."
            ),
            "required_bindings": list(RUNTIME_BINDINGS),
        },
        "constructor": {
            "backend": model_backend,
            "model_name": model_name,
            "allowed_model_names": sorted(MODEL_CATALOG.keys()),
        },
    }




def construct_propagation_plan(
    hypothesis: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    max_effect_models: int,
    model_backend: str = "heuristic",
    llm: Optional[Any] = None,
    model_name: str = "heuristic",
) -> Dict[str, Any]:
    """Backward-compatible wrapper used by hypothesis_proposal.py.

    Older hypothesis_proposal.py imports construct_propagation_plan(...) and
    expects effect model parameters under the key "parameters".  The newer
    construction module builds reusable incident-type templates with
    construct_incident_propagation_model(...) and stores reusable values under
    "template_parameters".  This wrapper preserves the old API while delegating
    to the newer implementation.
    """
    incident_type = get_incident_type(hypothesis)
    plan = construct_incident_propagation_model(
        incident_type,
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        max_effect_models=max_effect_models,
        model_backend=model_backend,
        llm=llm,
        model_name=model_name,
        evidence_hypothesis=hypothesis,
    )

    # Preserve old/source-specific metadata expected by callers while keeping the
    # reusable template semantics.
    plan = json.loads(json.dumps(plan))
    plan["incident_id"] = get_incident_id(hypothesis)
    plan["source_hypothesis"] = hypothesis
    plan["input_hypothesis"] = hypothesis

    for effect_model in plan.get("effect_models", []):
        if not isinstance(effect_model, dict):
            continue
        if "parameters" not in effect_model and isinstance(effect_model.get("template_parameters"), dict):
            effect_model["parameters"] = dict(effect_model["template_parameters"])

    return plan

def incident_model_path(incident_type: str, output_dir: str | Path) -> Path:
    return Path(output_dir) / f"{slugify(incident_type)}_propagation_model.json"


def load_incident_propagation_model(
    incident_type: str,
    *,
    output_dir: str | Path,
) -> Optional[Dict[str, Any]]:
    path = incident_model_path(incident_type, output_dir)
    if not path.exists():
        return None
    model = read_json(path)
    if model.get("incident_type") != incident_type:
        raise ValueError(
            f"Existing model file {path} has incident_type={model.get('incident_type')!r}, "
            f"expected {incident_type!r}"
        )
    return model


def save_incident_propagation_model(
    model: Dict[str, Any],
    *,
    output_dir: str | Path,
    overwrite: bool = True,
) -> Path:
    incident_type = str(model.get("incident_type") or "")
    if not incident_type:
        raise ValueError("Cannot save propagation model without incident_type")
    return write_json(incident_model_path(incident_type, output_dir), model, overwrite=overwrite)


def get_or_create_incident_propagation_model(
    incident_type: str,
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    max_effect_models: int,
    model_backend: str,
    llm: Optional[Any],
    model_name: str,
    output_dir: str | Path,
    reuse_existing: bool = True,
    force_regenerate: bool = False,
    evidence_hypothesis: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, Any], Path, bool]:
    """Return (model, path, created_new)."""
    incident_type = get_incident_type(incident_type)
    validate_incident_type(incident_type, allowed_incidents)
    path = incident_model_path(incident_type, output_dir)

    if reuse_existing and not force_regenerate and path.exists():
        return read_json(path), path, False

    model = construct_incident_propagation_model(
        incident_type,
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        max_effect_models=max_effect_models,
        model_backend=model_backend,
        llm=llm,
        model_name=model_name,
        evidence_hypothesis=evidence_hypothesis,
    )
    save_incident_propagation_model(model, output_dir=output_dir, overwrite=True)
    return model, path, True


def construct_and_save_incident_models(
    hypotheses: Iterable[Dict[str, Any]],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    max_effect_models: int,
    model_backend: str,
    llm: Optional[Any],
    model_name: str,
    output_dir: str | Path,
    reuse_existing: bool,
    force_regenerate: bool,
) -> List[Path]:
    paths: List[Path] = []
    seen_incident_types: set[str] = set()

    for hypothesis in hypotheses:
        incident_type = get_incident_type(hypothesis)
        if incident_type in seen_incident_types:
            continue
        seen_incident_types.add(incident_type)

        _model, path, created_new = get_or_create_incident_propagation_model(
            incident_type,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            max_effect_models=max_effect_models,
            model_backend=model_backend,
            llm=llm,
            model_name=model_name,
            output_dir=output_dir,
            reuse_existing=reuse_existing,
            force_regenerate=force_regenerate,
            evidence_hypothesis=hypothesis,
        )
        paths.append(path)
        if created_new:
            log(f"Created propagation model template: {path}")
        else:
            log(f"Reused existing propagation model template: {path}")

    return paths


# ---------------------------------------------------------------------------
# Runtime instantiation helper
# ---------------------------------------------------------------------------


def instantiate_model_for_hypothesis(
    incident_model: Dict[str, Any],
    hypothesis: Dict[str, Any],
    *,
    require_location: bool = False,
    require_start_time: bool = False,
) -> Dict[str, Any]:
    """Bind a reusable incident-type template to one concrete hypothesis.

    This produces a source-specific plan that downstream inference can evaluate.
    It does not overwrite the reusable template on disk.
    """
    incident_type = get_incident_type(hypothesis)
    if incident_model.get("incident_type") != incident_type:
        raise ValueError(
            f"Template incident_type={incident_model.get('incident_type')!r} does not match "
            f"hypothesis incident_type={incident_type!r}"
        )

    loc = get_source_location(hypothesis)
    start_time = get_start_time(hypothesis)
    if require_location and (loc["latitude"] is None or loc["longitude"] is None):
        raise ValueError("Cannot instantiate propagation model without source latitude/longitude")
    if require_start_time and start_time is None:
        raise ValueError("Cannot instantiate propagation model without start_time")

    instantiated_effect_models: List[Dict[str, Any]] = []
    for template in incident_model.get("effect_models", []):
        if not isinstance(template, dict):
            continue
        model_name = str(template.get("model_name") or "")
        effect = str(template.get("effect") or "")
        params = dict(template.get("template_parameters") or {})
        params["source_latitude"] = loc["latitude"]
        params["source_longitude"] = loc["longitude"]
        params["start_time"] = start_time

        # Optional dynamic context binding for anisotropy direction.
        if model_name == "field_anisotropic_kernel":
            dynamic_direction = hypothesis.get("wind_direction_degrees") or hypothesis.get("direction_degrees")
            if dynamic_direction is not None:
                params["direction_degrees"] = normalize_direction_degrees(dynamic_direction)

        instantiated_effect_models.append(
            {
                "effect": effect,
                "model_family": template.get("model_family"),
                "model_name": model_name,
                "output_semantics": template.get("output_semantics", f"C_{effect}(g,t|h_j) in [0,1]"),
                "parameters": params,
                "confidence_level": template.get("confidence_level", "medium"),
                "confidence_score": template.get("confidence_score", LEVEL_TO_SCORE["medium"]),
                "rationale": template.get("rationale"),
                "source_template_schema_version": incident_model.get("schema_version"),
            }
        )

    return {
        "schema_version": "propagation_model_instance.v1",
        "created_at": now_utc_iso(),
        "incident_id": get_incident_id(hypothesis),
        "incident_type": incident_type,
        "source_hypothesis": {
            "location": loc,
            "start_time": start_time,
        },
        "effect_models": instantiated_effect_models,
        "template_incident_type": incident_model.get("incident_type"),
        "input_hypothesis": hypothesis,
    }


# ---------------------------------------------------------------------------
# Example/default main
# ---------------------------------------------------------------------------


def main() -> int:
    # ------------------------------------------------------------------
    # Development settings: edit these values directly.
    # ------------------------------------------------------------------
    SCRIPT_DIR = Path(__file__).resolve().parent

    # Vocabulary files. Keep these aligned with observation_model.py.
    EFFECTS_PATH = SCRIPT_DIR / "observation_effects.txt"
    INCIDENTS_PATH = SCRIPT_DIR / "filtered_incidents.txt"

    # Save one reusable JSON file per incident type here.
    OUTPUT_DIR = Path("detection/prop_models")

    # Reuse an existing file like detection/prop_models/wildfire_propagation_model.json.
    # Set FORCE_REGENERATE=True only when you intentionally want to replace it.
    REUSE_EXISTING = True
    FORCE_REGENERATE = False

    # Limit each incident type to at most K_M effect propagation models.
    MAX_EFFECT_MODELS = 3

    # Backend:
    #   "langchain" -> use config.json + ChatOpenAI
    #   "heuristic" -> deterministic fallback, no API call
    MODEL_BACKEND = "langchain"

    # Keep this True during development so the file can still emit a usable
    # propagation model when config.json/API access is unavailable. Set False if
    # you want missing LLM configuration to fail hard.
    FALLBACK_TO_HEURISTIC_IF_LLM_UNAVAILABLE = True

    # Same LLM initialization style as your simulator/full_pipeline code.
    CONFIG_PATH = Path("./config.json")
    LANGCHAIN_MODEL = "gpt-5.4"
    LANGCHAIN_TEMPERATURE = 0.0

    # Input hypothesis source. Set HYPOTHESES_PATH to a .json/.jsonl file when
    # connecting this to your incident-hypothesis generator. If None, the example
    # hypothesis below is used.
    HYPOTHESES_PATH: Optional[Path] = None

    EXAMPLE_HYPOTHESIS = {
        "incident_id": "Wildfire_cc042cce_incident_0",
        "incident_type": "wildfire",
        "source": {
            "latitude": 34.06609015,
            "longitude": -118.76681192,
            "start_time": "2025-08-31T18:00:00Z",
        },
        "observed_effects": [
            {
                "name": "possible_smoke_or_haze",
                "level": "high",
                "score": 1.0,
                "evidence": "Multiple air-quality and text reports indicate smoke/haze.",
            },
            {
                "name": "visible_flames_or_fire",
                "level": "medium",
                "score": 0.6,
                "evidence": "Incident class and reports indicate active fire behavior.",
            },
            {
                "name": "road_blockage_or_barricade",
                "level": "medium",
                "score": 0.6,
                "evidence": "Traffic/news reports indicate road closures near the incident.",
            },
            {
                "name": "stopped_or_slow_traffic",
                "level": "medium",
                "score": 0.6,
                "evidence": "Traffic speeds are reduced near closure areas.",
            },
        ],
        "context": {
            "region": "Santa Monica Mountains",
            "notes": "Use wind direction when available for smoke; use road network for closures/congestion.",
        },
    }

    allowed_effects = load_vocabulary(EFFECTS_PATH)
    allowed_incidents = load_vocabulary(INCIDENTS_PATH)
    hypotheses = load_hypotheses(HYPOTHESES_PATH, EXAMPLE_HYPOTHESIS)

    llm: Optional[Any] = None
    model_name = "heuristic"
    effective_backend = MODEL_BACKEND
    if MODEL_BACKEND == "langchain":
        try:
            llm = build_langchain_chatopenai(
                config_path=CONFIG_PATH,
                model=LANGCHAIN_MODEL,
                temperature=LANGCHAIN_TEMPERATURE,
            )
            model_name = LANGCHAIN_MODEL
        except Exception as exc:
            if not FALLBACK_TO_HEURISTIC_IF_LLM_UNAVAILABLE:
                raise
            log(f"LLM unavailable ({exc}); falling back to heuristic propagation constructor.")
            effective_backend = "heuristic"
            model_name = "heuristic"

    paths = construct_and_save_incident_models(
        hypotheses,
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        max_effect_models=MAX_EFFECT_MODELS,
        model_backend=effective_backend,
        llm=llm,
        model_name=model_name,
        output_dir=OUTPUT_DIR,
        reuse_existing=REUSE_EXISTING,
        force_regenerate=FORCE_REGENERATE,
    )

    log(f"Prepared {len(paths)} reusable incident propagation model template(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
