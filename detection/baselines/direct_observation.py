#!/usr/bin/env python3
from __future__ import annotations

import time
from typing import Any, Dict

from .common import StreamingBaselineBase, prediction_from_tokens


class DirectObservationBaseline(StreamingBaselineBase):
    """Treat each sufficiently strong semantic observation as an incident."""

    def __init__(self, *, radius_km: float = 1.0, timeout_hours: float = 6.0, token_min_score: float = 0.12) -> None:
        super().__init__(
            baseline_name="direct_observation",
            default_radius_km=radius_km,
            default_timeout_hours=timeout_hours,
            token_min_score=token_min_score,
        )

    def update(self, observation_output: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        new_tokens = self._remember(observation_output)
        created = 0
        for token in new_tokens:
            pred = prediction_from_tokens(
                baseline_name=self.baseline_name,
                method="direct_observation",
                incident_type=str(token["incident_type"]),
                tokens=[token],
                radius_km=self.default_radius_km,
                timeout_hours=self.default_timeout_hours,
                rationale=(
                    "Direct-observation baseline: a semantic observation above threshold is emitted "
                    "as an incident centered at the observed sensor/report location with a fixed buffer and timeout."
                ),
            )
            self.predictions[str(pred["prediction_id"])] = pred
            created += 1
        self._record_timing("baseline_update", time.perf_counter() - start)
        return {
            "baseline_name": self.baseline_name,
            "ran": True,
            "new_tokens": len(new_tokens),
            "new_predictions": created,
            "num_predictions": len(self.predictions),
        }
