#!/usr/bin/env python3
from __future__ import annotations

import copy
from typing import Any, Dict

GENERIC_INCIDENT_TYPE = "generic incident"


def transform_observation_for_generic_propagation(observation_output: Dict[str, Any]) -> Dict[str, Any]:
    """Force downstream proposal/evaluation/clustering to use one generic incident type.

    The observation model still runs normally and produces effects/evidence. This
    transform replaces possible_incidents with a single generic incident whose
    score is the maximum of the original incident/effect scores, so the regular
    full pipeline uses a generic source prior, generic propagation template, and
    generic clustering model keyed by "generic incident".
    """
    out = copy.deepcopy(observation_output)
    effect_scores = [float(e.get("score", 0.0)) for e in out.get("observed_effects", []) if isinstance(e, dict)]
    incident_scores = [float(i.get("score", 0.0)) for i in out.get("possible_incidents", []) if isinstance(i, dict)]
    score = max(effect_scores + incident_scores + [0.0])
    if score > 0:
        level = "high" if score >= 0.85 else "medium" if score >= 0.4 else "low"
        evidence_bits = []
        for item in out.get("possible_incidents", []):
            if isinstance(item, dict) and item.get("name"):
                evidence_bits.append(str(item.get("name")))
        out["possible_incidents"] = [{
            "name": GENERIC_INCIDENT_TYPE,
            "level": level,
            "score": score,
            "evidence": "Generic propagation baseline collapses observation-model candidate incidents into one generic incident type. Original candidates: " + ", ".join(evidence_bits[:8]),
        }]
    else:
        out["possible_incidents"] = []
    model = out.setdefault("model", {})
    if isinstance(model, dict):
        model["generic_propagation_baseline_transform"] = True
    return out


def apply_generic_pipeline_overrides(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Return override values for full_pipeline.py generic propagation mode."""
    overrides = dict(settings)
    overrides.update({
        "allowed_incidents": [GENERIC_INCIDENT_TYPE],
        "allowed_prediction_incidents": [GENERIC_INCIDENT_TYPE],
    })
    return overrides
