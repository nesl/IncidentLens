"""Generated susceptibility functions.

Susceptibility functions should have this signature:
    def fn(cell: dict, context: dict | None = None) -> float

Return a score in [0.0, 1.0] representing how susceptible a single cell is to
an event type.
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




def wildfire_susceptibility(cell: dict, context: dict | None = None) -> float:
    # Extract relevant data from the cell
    population_density = cell.get('layers', {}).get('population', {}).get('data', {}).get('population', 0)
    building_presence = cell.get('layers', {}).get('buildings', {}).get('data', {}).get('Fire and Emergency Medical Service (EMS) Stations', 0)
    weather_data = cell.get('layers', {}).get('weather', {}).get('data', {})
    humidity = weather_data.get('data_humidity', 100)

    # Calculate population influence
    population_influence = min(population_density / 1000.0, 1.0)  # Normalize population density influence

    # Calculate building influence
    building_influence = 0.5 if building_presence > 0 else 1.0  # Presence of EMS stations reduces susceptibility

    # Calculate humidity influence
    humidity_influence = max(1.0 - (humidity / 100.0), 0.0)  # Higher humidity reduces susceptibility

    # Combine influences
    susceptibility = population_influence * building_influence * humidity_influence

    # Clamp the result to [0.0, 1.0]
    return _clamp01(susceptibility)


def other_event_susceptibility(cell: dict, context: dict | None = None) -> float:
    # Extract relevant data from the cell
    population_density = cell.get('layers', {}).get('population', {}).get('data', {}).get('population', 0)
    building_presence = cell.get('layers', {}).get('buildings', {}).get('data', {}).get('Fire and Emergency Medical Service (EMS) Stations', 0)
    weather_data = cell.get('layers', {}).get('weather', {}).get('data', {})
    humidity = weather_data.get('data_humidity', 100)

    # Calculate population influence
    population_influence = min(population_density / 1000.0, 1.0)  # Normalize population density influence

    # Calculate building influence
    building_influence = 0.5 if building_presence > 0 else 1.0  # Presence of EMS stations reduces susceptibility

    # Calculate humidity influence
    humidity_influence = max(1.0 - (humidity / 100.0), 0.0)  # Higher humidity reduces susceptibility

    # Combine influences
    susceptibility = population_influence * building_influence * humidity_influence

    # Clamp the result to [0.0, 1.0]
    return _clamp01(susceptibility)
