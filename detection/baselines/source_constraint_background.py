#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .common import safe_float


def load_source_constraints(path_or_obj: Optional[Any]) -> Dict[str, Any]:
    """Load the generic source-constraint JSON used to bias background intensity.

    Accepts None, a dict-like object, or a filesystem path. Returning an empty
    constraint model is intentional: the baselines degrade to uniform background
    rather than failing when constraints are unavailable.
    """
    if path_or_obj is None:
        return {"absolute_constraints": [], "weighted_preferences": []}
    if isinstance(path_or_obj, Mapping):
        return dict(path_or_obj)
    path = Path(str(path_or_obj))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_path(obj: Mapping[str, Any], dotted_path: str, default: Any = None) -> Any:
    """Fetch a dotted path from several likely feature containers.

    Tokens produced by different observation pipelines often put static layers
    under different keys. This helper first tries the token itself, then common
    nested containers such as static_layers/features/metadata.
    """
    containers: List[Any] = [
        obj,
        obj.get("static_layers"),
        obj.get("source_features"),
        obj.get("cell_features"),
        obj.get("features"),
        obj.get("metadata"),
    ]
    parts = [p for p in dotted_path.split(".") if p]
    for container in containers:
        cur = container
        ok = True
        for part in parts:
            if not isinstance(cur, Mapping) or part not in cur:
                ok = False
                break
            cur = cur[part]
        if ok:
            return cur
    return default


def truthy_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) > 0.0
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "none", "null", "no"}
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    return bool(value)


class SourceConstraintBackgroundModel:
    """Small static-layer background model for scan/Hawkes baselines.

    It implements the semantics in the source-constraint files:
    - absolute constraints are hard filters when the relevant layer exists;
    - weighted_preferences are soft [0,1]-style boosts to expected background.

    The returned background factor is multiplicative and centered near 1.0.
    A higher factor means the location is a more expected source location, so
    an observed local cluster receives a larger expected count and is harder to
    call anomalous.
    """

    def __init__(self, constraints: Optional[Any] = None, *, min_factor: float = 0.05) -> None:
        self.constraints = load_source_constraints(constraints)
        self.absolute_constraints = list(self.constraints.get("absolute_constraints") or [])
        self.weighted_preferences = list(self.constraints.get("weighted_preferences") or [])
        self.min_factor = float(min_factor)
        self._higher_feature_max: Dict[str, float] = {}

    def fit(self, tokens: Iterable[Mapping[str, Any]]) -> "SourceConstraintBackgroundModel":
        """Collect per-feature scales for 'higher' preferences from current memory."""
        maxima: Dict[str, float] = {}
        for pref in self.weighted_preferences:
            if str(pref.get("direction", "")).lower() != "higher":
                continue
            feature_path = str(pref.get("feature_path", ""))
            if not feature_path:
                continue
            max_val = 0.0
            for tok in tokens:
                val = get_path(tok, feature_path)
                x = safe_float(val, 0.0)
                if math.isfinite(x):
                    max_val = max(max_val, x)
            maxima[feature_path] = max(max_val, 1.0)
        self._higher_feature_max = maxima
        return self

    def allowed(self, token: Mapping[str, Any]) -> bool:
        """Evaluate simple absolute constraints if present.

        The uploaded generic constraint model currently has no hard constraints,
        but this supports common operators for future incident-specific files.
        Unknown/unsupported constraints are treated as pass-through to avoid
        accidentally dropping all observations.
        """
        for constraint in self.absolute_constraints:
            if not isinstance(constraint, Mapping):
                continue
            feature_path = str(constraint.get("feature_path", ""))
            if not feature_path:
                continue
            value = get_path(token, feature_path, None)
            if value is None:
                # Hard filter only when layer exists.
                continue
            op = str(constraint.get("operator", constraint.get("direction", "present"))).lower()
            threshold = constraint.get("threshold", constraint.get("value"))
            if op in {"present", "exists"} and not truthy_present(value):
                return False
            if op in {"absent", "not_present"} and truthy_present(value):
                return False
            if threshold is not None:
                x = safe_float(value, float("nan"))
                t = safe_float(threshold, float("nan"))
                if math.isfinite(x) and math.isfinite(t):
                    if op in {"higher", "gt", ">"} and not (x > t):
                        return False
                    if op in {"gte", ">="} and not (x >= t):
                        return False
                    if op in {"lower", "lt", "<"} and not (x < t):
                        return False
                    if op in {"lte", "<="} and not (x <= t):
                        return False
        return True

    def preference_unit(self, token: Mapping[str, Any], pref: Mapping[str, Any]) -> float:
        direction = str(pref.get("direction", "present")).lower()
        feature_path = str(pref.get("feature_path", ""))
        value = get_path(token, feature_path, None)
        if direction == "present":
            return 1.0 if truthy_present(value) else 0.0
        if direction == "absent":
            return 0.0 if truthy_present(value) else 1.0
        if direction == "higher":
            x = max(0.0, safe_float(value, 0.0))
            denom = max(1.0, self._higher_feature_max.get(feature_path, 1.0))
            # Log scaling keeps large population values from dominating.
            return min(1.0, math.log1p(x) / max(1e-9, math.log1p(denom)))
        if direction == "lower":
            x = max(0.0, safe_float(value, 0.0))
            denom = max(1.0, self._higher_feature_max.get(feature_path, 1.0))
            return 1.0 - min(1.0, math.log1p(x) / max(1e-9, math.log1p(denom)))
        return 0.0

    def factor(self, token: Mapping[str, Any]) -> float:
        if not self.allowed(token):
            return self.min_factor
        factor = 1.0
        for pref in self.weighted_preferences:
            if not isinstance(pref, Mapping):
                continue
            w = max(0.0, safe_float(pref.get("weight"), 0.0))
            if w <= 0:
                continue
            u = max(0.0, min(1.0, self.preference_unit(token, pref)))
            factor *= 1.0 + w * u
        return max(self.min_factor, factor)
