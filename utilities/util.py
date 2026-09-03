"""Configuration loading shared by IncidentLens modules."""

from __future__ import annotations

import json
from pathlib import Path


def get_config(filepath: str | Path | None = None) -> dict:
    """Load the ignored local JSON config."""
    resolved = Path(filepath or "./config.json")
    with resolved.open("r", encoding="utf-8") as infile:
        return json.load(infile)
