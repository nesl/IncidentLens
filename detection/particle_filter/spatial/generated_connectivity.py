"""Generated connectivity functions.

Connectivity functions should have this signature:
    def fn(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float

Return a score in [0.0, 1.0] representing how strongly an event can propagate
from src_cell to dst_cell.
"""

from __future__ import annotations
import math
from typing import Any


def _clamp01(x: float) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except Exception:
        return 0.0


def _layer(cell: dict, layer_name: str) -> dict:
    return ((cell or {}).get("layers") or {}).get(layer_name, {}) or {}


def _data(cell: dict, layer_name: str) -> dict:
    layer = _layer(cell, layer_name)
    return (layer.get("data") if isinstance(layer, dict) else {}) or {}


def _num(data: dict, keys: list[str], default: float = 0.0) -> float:
    for key in keys:
        value = (data or {}).get(key)
        if value is not None:
            try:
                return float(value)
            except Exception:
                pass
    return float(default)




def wildfire_spread_connectivity(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float:
    # Extract relevant data from source and destination cells
    src_weather = src_cell.get('layers', {}).get('weather', {}).get('data', {})
    dst_weather = dst_cell.get('layers', {}).get('weather', {}).get('data', {})
    src_elevation = src_cell.get('layers', {}).get('elevation_meters', {}).get('data', {}).get('elevation_meters', 0)
    dst_elevation = dst_cell.get('layers', {}).get('elevation_meters', {}).get('data', {}).get('elevation_meters', 0)
    src_roads = src_cell.get('layers', {}).get('roads', {}).get('data', {}).get('Primary Roads', 0)
    dst_roads = dst_cell.get('layers', {}).get('roads', {}).get('data', {}).get('Primary Roads', 0)

    # Calculate wind influence
    wind_speed = src_weather.get('data_wind_mps', 0)
    wind_influence = min(wind_speed / 20.0, 1.0)  # Normalize wind speed influence

    # Calculate elevation influence
    elevation_diff = abs(dst_elevation - src_elevation)
    elevation_influence = max(1.0 - (elevation_diff / 1000.0), 0.0)  # Higher difference reduces spread

    # Calculate road influence
    road_influence = 0.5 if src_roads > 0 or dst_roads > 0 else 1.0  # Roads act as barriers

    # Combine influences
    spread_probability = wind_influence * elevation_influence * road_influence

    # Clamp the result to [0.0, 1.0]
    return _clamp01(spread_probability)


def other_event_connectivity(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float:
    # Extract relevant data from source and destination cells
    src_weather = src_cell.get('layers', {}).get('weather', {}).get('data', {})
    dst_weather = dst_cell.get('layers', {}).get('weather', {}).get('data', {})
    src_elevation = src_cell.get('layers', {}).get('elevation_meters', {}).get('data', {}).get('elevation_meters', 0)
    dst_elevation = dst_cell.get('layers', {}).get('elevation_meters', {}).get('data', {}).get('elevation_meters', 0)
    src_roads = src_cell.get('layers', {}).get('roads', {}).get('data', {}).get('Primary Roads', 0)
    dst_roads = dst_cell.get('layers', {}).get('roads', {}).get('data', {}).get('Primary Roads', 0)

    # Calculate wind influence
    wind_speed = src_weather.get('data_wind_mps', 0)
    wind_influence = min(wind_speed / 20.0, 1.0)  # Normalize wind speed influence

    # Calculate elevation influence
    elevation_diff = abs(dst_elevation - src_elevation)
    elevation_influence = max(1.0 - (elevation_diff / 1000.0), 0.0)  # Higher difference reduces spread

    # Calculate road influence
    road_influence = 0.5 if src_roads > 0 or dst_roads > 0 else 1.0  # Roads act as barriers

    # Combine influences
    spread_probability = wind_influence * elevation_influence * road_influence

    # Clamp the result to [0.0, 1.0]
    return _clamp01(spread_probability)
