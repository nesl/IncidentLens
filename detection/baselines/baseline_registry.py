#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional

from .hotspot_scan import HotspotScanBaseline
from .satscan_background import SaTScanBackgroundBaseline
from .hawkes_event_detector import HawkesEventDetectorBaseline


BASELINE_REGISTRY = {
    "hotspot_scan": HotspotScanBaseline,
    "satscan_background": SaTScanBackgroundBaseline,
    "hawkes_event_detector": HawkesEventDetectorBaseline,
}


def make_baseline(name: str, **kwargs: Any) -> Any:
    try:
        cls = BASELINE_REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(BASELINE_REGISTRY))
        raise ValueError(f"Unknown baseline '{name}'. Known baselines: {known}") from exc
    return cls(**kwargs)


def make_baselines(config: Mapping[str, Any]) -> List[Any]:
    """Instantiate baselines from a generic pipeline config.

    Supported config shape:

        {
          "source_constraints": "generic_incident_source_constraints.json",
          "baselines": [
            {"name": "hotspot_scan", "enabled": true, "params": {...}},
            {"name": "satscan_background", "enabled": true, "params": {...}},
            {"name": "hawkes_event_detector", "enabled": true, "params": {...}}
          ]
        }

    The top-level source_constraints value is passed to the new background-aware
    baselines unless they already specify source_constraints in params.
    """
    source_constraints = config.get("source_constraints")
    baselines: List[Any] = []
    for item in config.get("baselines", []):
        if isinstance(item, str):
            name = item
            params: Dict[str, Any] = {}
            enabled = True
        else:
            name = str(item.get("name"))
            params = dict(item.get("params") or {})
            enabled = bool(item.get("enabled", True))
        if not enabled:
            continue
        if name in {"satscan_background", "hawkes_event_detector"} and "source_constraints" not in params:
            params["source_constraints"] = source_constraints
        baselines.append(make_baseline(name, **params))
    return baselines


class BaselinePipeline:
    """Minimal runner adapter for streaming observation outputs."""

    def __init__(self, baselines: Iterable[Any]) -> None:
        self.baselines = list(baselines)
        self.predictions: Dict[str, Dict[str, Any]] = {}
        self.last_summaries: List[Dict[str, Any]] = []

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "BaselinePipeline":
        return cls(make_baselines(config))

    def update(self, observation_output: Dict[str, Any]) -> Dict[str, Any]:
        summaries: List[Dict[str, Any]] = []
        predictions: Dict[str, Dict[str, Any]] = {}
        for baseline in self.baselines:
            summary = baseline.update(observation_output)
            summaries.append(summary)
            predictions.update(getattr(baseline, "predictions", {}) or {})
        self.predictions = predictions
        self.last_summaries = summaries
        return {
            "ran": True,
            "baseline_summaries": summaries,
            "num_predictions": len(predictions),
            "predictions": predictions,
        }
