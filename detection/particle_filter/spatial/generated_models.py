"""Generated spatial model functions.

Model functions should have this signature:
    def spatial_model_<event>(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float

Return a score in [0.0, 1.0] representing event spread/activation pressure from
src_cell to dst_cell.
"""

from __future__ import annotations
import math
from typing import Any

try:
    from detection.particle_filter.spatial.generated_connectivity import *
    from detection.particle_filter.spatial.generated_susceptibility import *
except Exception:
    pass


def _clamp01(x: float) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except Exception:
        return 0.0




def spatial_model_wildfire(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float:
    # Calculate connectivity between source and destination cells
    connectivity = wildfire_spread_connectivity(src_cell, dst_cell, context)

    # Calculate susceptibility of the destination cell
    susceptibility = wildfire_susceptibility(dst_cell, context)

    # Combine connectivity and susceptibility to model wildfire spread
    wildfire_risk = connectivity * susceptibility

    # Clamp the result to [0.0, 1.0]
    return _clamp01(wildfire_risk)


def spatial_model_other_event(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float:
    # Calculate connectivity between source and destination cells
    connectivity = other_event_connectivity(src_cell, dst_cell, context)

    # Calculate susceptibility of the destination cell
    susceptibility = other_event_susceptibility(dst_cell, context)

    # Combine connectivity and susceptibility to model the spread of the other event
    event_risk = connectivity * susceptibility

    # Clamp the result to [0.0, 1.0]
    return _clamp01(event_risk)
