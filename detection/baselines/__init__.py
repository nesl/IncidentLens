#!/usr/bin/env python3
from __future__ import annotations

from typing import Any, Dict, Optional

from .direct_observation import DirectObservationBaseline
from .hotspot_scan import HotspotScanBaseline
from .late_fusion_voting import LateFusionVotingBaseline
from .space_time_clustering import SpaceTimeClusteringBaseline
from .text_only_clustering import TextOnlyClusteringBaseline

OBSERVATION_BASELINE_NAMES = {
    "direct_observation",
    "space_time_clustering",
    "late_fusion_voting",
    "hotspot_scan",
    "text_only_clustering",
}
ALL_BASELINE_NAMES = OBSERVATION_BASELINE_NAMES | {"generic_propagation", "incidentlens"}


def create_baseline_tracker(name: str, config: Optional[Dict[str, Any]] = None) -> Any:
    config = dict(config or {})
    if name == "direct_observation":
        return DirectObservationBaseline(**config)
    if name == "space_time_clustering":
        return SpaceTimeClusteringBaseline(**config)
    if name == "late_fusion_voting":
        return LateFusionVotingBaseline(**config)
    if name == "hotspot_scan":
        return HotspotScanBaseline(**config)
    if name == "text_only_clustering":
        return TextOnlyClusteringBaseline(**config)
    raise ValueError(f"No streaming observation baseline tracker for {name!r}")


def baseline_observation_transform(name: str):
    if name == "generic_propagation":
        from .generic_propagation import transform_observation_for_generic_propagation
        return transform_observation_for_generic_propagation
    return None
