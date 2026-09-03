#!/usr/bin/env python3
"""Observation model for normalized multimodal sensor REPORTs.

This file consumes one REPORT at a time from `observation_report_parser_folder.py`
and emits a sparse set of observed effects and possible incidents.

The model is vocabulary-constrained:
  - effects must come from observation_effects.txt
  - incidents must come from filtered_incidents.txt

Default mode is `heuristic`, which is useful for local development and tests.
For actual inference, switch MODEL_BACKEND in main() to "openai" and set your
text/vision model names. The OpenAI-compatible backend uses an LLM for text and
numeric reports and a VLM for image reports.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import mimetypes
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Sequence, Tuple

Level = Literal["low", "medium", "high"]

LEVEL_TO_SCORE: Dict[Level, float] = {
    "low": 0.2,
    "medium": 0.6,
    "high": 1.0,
}

SCORE_TO_LEVEL: List[Tuple[float, Level]] = [
    (0.85, "high"),
    (0.4, "medium"),
    (0.0, "low"),
]
# Thresholds for converting arbitrary numeric scores back into discrete levels.
# Kept as an alias for newer pipeline code while preserving SCORE_TO_LEVEL.
SCORE_TO_LEVEL_THRESHOLDS = SCORE_TO_LEVEL

VALID_LEVELS = set(LEVEL_TO_SCORE)

# Metadata keys that are useful as sensor context and do not reveal the simulator's
# ground-truth incident label. Avoid passing incident_id or data_file to the LLM,
# because the filename/ID can leak the answer in synthetic data.
SAFE_METADATA_KEYS = {
    "modality",
    "step",
    "row_index",
    "direction",
    "direction_bearing_degrees",
    "direction_compass",
    "direct_observation_target",
}


@dataclass(frozen=True)
class ObservationLabel:
    """One sparse effect/incident label for a report."""

    name: str
    level: Level
    score: float
    evidence: str = ""

    def to_dict(self) -> Dict[str, Any]:
        value: Dict[str, Any] = {
            "name": self.name,
            "level": self.level,
            "score": self.score,
        }
        if self.evidence:
            value["evidence"] = self.evidence
        return value


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def load_vocabulary(path: str | Path) -> List[str]:
    """Load one label per line, ignoring blank lines and comments."""
    path = Path(path)
    labels: List[str] = []
    with path.open("r", encoding="utf-8") as infile:
        for line in infile:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            labels.append(stripped)
    return labels


def iter_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    """Yield JSON objects from a JSONL file."""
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


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    """Write rows to JSONL and return row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as outfile:
        for row in rows:
            outfile.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


# ---------------------------------------------------------------------------
# Observation-output cache
# ---------------------------------------------------------------------------

INTERNAL_REPORT_KEYS = {"_anomaly_preprocessing", "_hypothesis_context"}

# Keep the cache to the clean interface consumed by downstream hypothesis code.
# Downstream fields such as hypothesis_evaluation/proposal are intentionally not
# cached because they depend on the active particle set at replay time.
CACHED_OBSERVATION_OUTPUT_KEYS = {
    "report_id",
    "report_date",
    "sensor_id",
    "sensor_name",
    "sensor_type",
    "location",
    "observed_effects",
    "possible_incidents",
    "model",
    "location_inference",
    "provenance",
}


def _json_safe(value: Any) -> Any:
    """Convert Paths/datetimes/tuples/etc. into stable JSON-compatible values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(child) for child in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def stable_json_dumps(value: Any) -> str:
    return json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(stable_json_dumps(value).encode("utf-8")).hexdigest()


def _safe_cache_component(value: Any, *, default: str = "unknown") -> str:
    """Return a filesystem-safe cache path component."""
    text = str(value or default).strip().lower()
    text = re.sub(r"[^a-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    return text or default


def _is_yyyymmdd(value: Any) -> bool:
    text = str(value or "").strip()
    return len(text) == 8 and text.isdigit()


def _parse_report_date_to_yyyymmdd(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            # Try compact real-data date strings found in folder names.
            compact = re.sub(r"[^0-9]", "", text)
            if len(compact) >= 8 and compact[:4].startswith("20"):
                candidate = compact[:8]
                return candidate if _is_yyyymmdd(candidate) else None
            return None
    return dt.strftime("%Y%m%d")


def is_real_data_report(report: Dict[str, Any]) -> bool:
    """Return True for reports emitted by real_emitter.py."""
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    report_id = str(report.get("report_id") or "")
    return bool(
        metadata.get("real_data") is True
        or str(metadata.get("real_data") or "").lower() == "true"
        or metadata.get("source_file") is not None
        or report_id.startswith("real_")
    )


def real_data_source_name(report: Dict[str, Any]) -> str:
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    return _safe_cache_component(
        report.get("sensor_type")
        or metadata.get("source")
        or metadata.get("data_source")
        or "unknown_source",
        default="unknown_source",
    )


def real_data_date_str(report: Dict[str, Any]) -> str:
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    for value in [metadata.get("date_str"), metadata.get("date"), report.get("report_date")]:
        if _is_yyyymmdd(value):
            return str(value)
        parsed = _parse_report_date_to_yyyymmdd(value)
        if parsed:
            return parsed
    return "unknown_date"


def route_real_data_cache_dir(base_dir: str | Path, report: Optional[Dict[str, Any]]) -> Path:
    """Route real-emitter cache files to real_data/<source>/<YYYYMMDD>/.

    If ``base_dir`` is already the real_data root and the report came from
    real_emitter.py, return ``base_dir/source/date``.  Otherwise leave the cache
    directory unchanged, preserving synthetic incident-specific cache behavior.
    """
    base = Path(base_dir)
    if report is not None and base.name == "real_data" and is_real_data_report(report):
        return base / real_data_source_name(report) / real_data_date_str(report)
    return base



def _coerce_path_alias_pair(value: Any) -> Optional[Tuple[str, str]]:
    """Normalize one path-alias declaration into (old_prefix, new_prefix)."""
    if isinstance(value, dict):
        old = value.get("from") or value.get("old") or value.get("src") or value.get("source")
        new = value.get("to") or value.get("new") or value.get("dst") or value.get("target")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        old, new = value
    else:
        return None
    old_text = str(old or "").rstrip("/")
    new_text = str(new or "").rstrip("/")
    if not old_text or not new_text or old_text == new_text:
        return None
    return old_text, new_text


def normalize_path_aliases(path_aliases: Optional[Sequence[Any]]) -> List[Tuple[str, str]]:
    """Return bidirectional path-prefix aliases used for portable cache lookup.

    A cache produced on another machine can have absolute paths embedded in the
    hashed report identity/config.  Each alias pair is treated as equivalent in
    both directions, so a current report rooted at A can probe keys that would
    have been produced when the same report was rooted at B, and vice versa.
    """
    aliases: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for item in path_aliases or []:
        pair = _coerce_path_alias_pair(item)
        if pair is None:
            continue
        for candidate in (pair, (pair[1], pair[0])):
            if candidate not in seen:
                aliases.append(candidate)
                seen.add(candidate)
    return aliases


def _rewrite_string_prefix(value: str, old_prefix: str, new_prefix: str) -> str:
    old_prefix = str(old_prefix).rstrip("/")
    new_prefix = str(new_prefix).rstrip("/")
    if not old_prefix or value == old_prefix:
        return new_prefix if value == old_prefix else value
    if value.startswith(old_prefix + "/"):
        return new_prefix + value[len(old_prefix):]
    return value


def rewrite_path_prefixes(value: Any, old_prefix: str, new_prefix: str) -> Any:
    """Recursively rewrite path-like string prefixes inside JSON-like values."""
    if isinstance(value, str):
        return _rewrite_string_prefix(value, old_prefix, new_prefix)
    if isinstance(value, Path):
        return Path(_rewrite_string_prefix(str(value), old_prefix, new_prefix))
    if isinstance(value, dict):
        return {key: rewrite_path_prefixes(child, old_prefix, new_prefix) for key, child in value.items()}
    if isinstance(value, list):
        return [rewrite_path_prefixes(child, old_prefix, new_prefix) for child in value]
    if isinstance(value, tuple):
        return tuple(rewrite_path_prefixes(child, old_prefix, new_prefix) for child in value)
    return value


def cache_key_variants(
    report: Dict[str, Any],
    *,
    namespace: str,
    config: Optional[Dict[str, Any]] = None,
    path_aliases: Optional[Sequence[Any]] = None,
) -> List[Dict[str, Any]]:
    """Return cache-key candidates for the current report plus path aliases.

    The first item is always the normal key for the report as received. Later
    items are equivalent keys computed after rewriting known absolute parent
    paths.  This lets a copied cache remain usable when simulator/cache parents
    differ across machines.
    """
    variants: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def add_variant(alias: Optional[Tuple[str, str]], alias_index: int) -> None:
        if alias is None:
            variant_report = report
            variant_config = config or {}
            alias_label = "current"
        else:
            old_prefix, new_prefix = alias
            variant_report = rewrite_path_prefixes(report, old_prefix, new_prefix)
            variant_config = rewrite_path_prefixes(config or {}, old_prefix, new_prefix)
            alias_label = f"{old_prefix} -> {new_prefix}"

        key = observation_cache_key(variant_report, namespace=namespace, config=variant_config)
        if key in seen:
            return
        seen.add(key)
        variants.append(
            {
                "key": key,
                "alias": alias_label,
                "alias_index": alias_index,
                "report_identity": report_cache_identity(variant_report),
                "config": _json_safe(variant_config),
            }
        )

    add_variant(None, 0)
    for idx, alias in enumerate(normalize_path_aliases(path_aliases), start=1):
        add_variant(alias, idx)
    return variants


def report_cache_identity(report: Dict[str, Any]) -> Dict[str, Any]:
    """Build a stable identity for a normalized REPORT.

    The emitter now includes simulator run provenance in metadata. Those fields
    make the cache robust when different generated runs happen to reuse the same
    timestamp/sensor/location. The report content is also included so older
    reports without provenance can still be cached safely.
    """
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    data = report.get("data") if isinstance(report.get("data"), dict) else {}
    location = report.get("location") if isinstance(report.get("location"), dict) else report.get("location")

    provenance_keys = [
        # Synthetic-emitter provenance.
        "simulator_run_folder",
        "simulator_run_folder_resolved",
        "observations_file",
        "observations_file_resolved",
        "observations_filename",
        "raw_observation_index",
        "data_file",
        "incident_id",
        "step",
        "row_index",
        # Real-emitter provenance.
        "real_data",
        "date_str",
        "source_file",
        "source_row_index",
        "source_file_index",
        "report_timestamp_source",
    ]
    provenance = {key: metadata.get(key) for key in provenance_keys if metadata.get(key) is not None}

    # Include the full non-internal report as a content fingerprint. This keeps
    # the cache correct even when report IDs collide across synthetic runs.
    report_content = {
        key: value
        for key, value in report.items()
        if key not in INTERNAL_REPORT_KEYS and not str(key).startswith("_")
    }

    return {
        "report_id": report.get("report_id"),
        "report_date": report.get("report_date"),
        "sensor_id": report.get("sensor_id"),
        "sensor_type": report.get("sensor_type"),
        "location": location,
        "image_filepath": data.get("image_filepath"),
        "provenance": provenance,
        "report_content_sha256": sha256_json(report_content),
    }


def observation_output_provenance(report: Dict[str, Any]) -> Dict[str, Any]:
    """Provenance copied into observation-model output for debugging/replay."""
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    keys = [
        # Synthetic-emitter provenance.
        "simulator_run_folder",
        "simulator_run_folder_resolved",
        "observations_file",
        "observations_file_resolved",
        "observations_filename",
        "raw_observation_index",
        "data_file",
        "incident_id",
        "modality",
        "step",
        "row_index",
        # Real-emitter provenance.
        "real_data",
        "date_str",
        "source_file",
        "source_row_index",
        "source_file_index",
        "report_timestamp_source",
    ]
    provenance = {key: metadata.get(key) for key in keys if metadata.get(key) is not None}
    if report.get("report_id") is not None:
        provenance["report_id"] = report.get("report_id")
    return provenance


def observation_cache_key(
    report: Dict[str, Any],
    *,
    namespace: str = "observation_model.v1",
    config: Optional[Dict[str, Any]] = None,
) -> str:
    payload = {
        "namespace": namespace,
        "report_identity": report_cache_identity(report),
        "config": config or {},
    }
    return sha256_json(payload)


def clean_observation_output_for_cache(output: Dict[str, Any]) -> Dict[str, Any]:
    """Strip downstream mutable fields before storing observation output."""
    clean = {
        key: copy.deepcopy(value)
        for key, value in output.items()
        if key in CACHED_OBSERVATION_OUTPUT_KEYS
    }
    model = clean.get("model")
    if isinstance(model, dict):
        model = copy.deepcopy(model)
        # The current run should record whether it hit or missed; do not persist
        # an old cache status inside the cached payload.
        model.pop("cache", None)
        clean["model"] = model
    return clean


def _cache_string(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _cache_path_basename(value: Any) -> str:
    text = _cache_string(value)
    if not text:
        return ""
    try:
        return Path(text).name
    except Exception:
        return text.rsplit("/", 1)[-1]


def _cache_provenance_from_report(report: Dict[str, Any]) -> Dict[str, Any]:
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    data = report.get("data") if isinstance(report.get("data"), dict) else {}
    return {
        "report_id": report.get("report_id"),
        "report_date": report.get("report_date"),
        "sensor_id": report.get("sensor_id"),
        "sensor_type": report.get("sensor_type"),
        # Synthetic provenance.
        "incident_id": metadata.get("incident_id"),
        "step": metadata.get("step"),
        "row_index": metadata.get("row_index"),
        "raw_observation_index": metadata.get("raw_observation_index"),
        "data_file": metadata.get("data_file"),
        "observations_file": metadata.get("observations_file"),
        "observations_filename": metadata.get("observations_filename"),
        "image_filepath": data.get("image_filepath"),
        # Real-data provenance.
        "real_data": metadata.get("real_data"),
        "date_str": metadata.get("date_str") or real_data_date_str(report),
        "source_file": metadata.get("source_file"),
        "source_row_index": metadata.get("source_row_index"),
        "source_file_index": metadata.get("source_file_index"),
        "report_timestamp_source": metadata.get("report_timestamp_source"),
    }


def _cache_provenance_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    output = record.get("observation_output") if isinstance(record.get("observation_output"), dict) else {}
    output_prov = output.get("provenance") if isinstance(output.get("provenance"), dict) else {}
    identity = record.get("report_identity") if isinstance(record.get("report_identity"), dict) else {}
    identity_prov = identity.get("provenance") if isinstance(identity.get("provenance"), dict) else {}

    def first(*values: Any) -> Any:
        for value in values:
            if value is not None and value != "":
                return value
        return None

    return {
        "report_id": first(output.get("report_id"), output_prov.get("report_id"), identity.get("report_id")),
        "report_date": first(output.get("report_date"), identity.get("report_date")),
        "sensor_id": first(output.get("sensor_id"), identity.get("sensor_id")),
        "sensor_type": first(output.get("sensor_type"), identity.get("sensor_type")),
        # Synthetic provenance.
        "incident_id": first(output_prov.get("incident_id"), identity_prov.get("incident_id")),
        "step": first(output_prov.get("step"), identity_prov.get("step")),
        "row_index": first(output_prov.get("row_index"), identity_prov.get("row_index")),
        "raw_observation_index": first(output_prov.get("raw_observation_index"), identity_prov.get("raw_observation_index")),
        "data_file": first(output_prov.get("data_file"), identity_prov.get("data_file")),
        "observations_file": first(output_prov.get("observations_file"), identity_prov.get("observations_file")),
        "observations_filename": first(output_prov.get("observations_filename"), identity_prov.get("observations_filename")),
        "image_filepath": identity.get("image_filepath"),
        # Real-data provenance.
        "real_data": first(output_prov.get("real_data"), identity_prov.get("real_data")),
        "date_str": first(output_prov.get("date_str"), identity_prov.get("date_str")),
        "source_file": first(output_prov.get("source_file"), identity_prov.get("source_file")),
        "source_row_index": first(output_prov.get("source_row_index"), identity_prov.get("source_row_index")),
        "source_file_index": first(output_prov.get("source_file_index"), identity_prov.get("source_file_index")),
        "report_timestamp_source": first(output_prov.get("report_timestamp_source"), identity_prov.get("report_timestamp_source")),
    }


def cache_provenance_match_keys(provenance: Dict[str, Any]) -> set[str]:
    """High-precision keys for fallback cache lookup inside one incident folder.

    These keys intentionally combine fields such as incident_id, step, row index,
    and data-file basename so that a fallback match is portable across machine
    parent paths but still unlikely to collide within one simulator run.
    """
    keys: set[str] = set()
    report_id = _cache_string(provenance.get("report_id"))
    incident_id = _cache_string(provenance.get("incident_id"))
    step = _cache_string(provenance.get("step"))
    row_index = _cache_string(provenance.get("row_index"))
    raw_index = _cache_string(provenance.get("raw_observation_index"))
    data_file = _cache_string(provenance.get("data_file"))
    data_base = _cache_path_basename(data_file)
    image_file = _cache_string(provenance.get("image_filepath"))
    image_base = _cache_path_basename(image_file)
    observations_file = _cache_string(provenance.get("observations_file"))
    observations_base = _cache_path_basename(observations_file)
    sensor_id = _cache_string(provenance.get("sensor_id"))
    sensor_type = _cache_string(provenance.get("sensor_type"))
    report_date = _cache_string(provenance.get("report_date"))
    date_str = _cache_string(provenance.get("date_str"))
    source_file = _cache_string(provenance.get("source_file"))
    source_base = _cache_path_basename(source_file)
    source_row_index = _cache_string(provenance.get("source_row_index"))
    source_file_index = _cache_string(provenance.get("source_file_index"))

    if report_id:
        keys.add(f"report_id::{report_id}")
    if incident_id and raw_index:
        keys.add(f"incident_raw::{incident_id}|{raw_index}")
    if incident_id and observations_base and raw_index:
        keys.add(f"obsfile_raw::{incident_id}|{observations_base}|{raw_index}")
    if incident_id and step and row_index and data_file:
        keys.add(f"data_exact::{incident_id}|{step}|{row_index}|{data_file}")
    if incident_id and step and row_index and data_base:
        keys.add(f"data_base::{incident_id}|{step}|{row_index}|{data_base}")
    if incident_id and step and image_base:
        keys.add(f"image_base::{incident_id}|{step}|{image_base}")
    if incident_id and step and sensor_id and report_date:
        keys.add(f"sensor_time::{incident_id}|{step}|{sensor_id}|{report_date}")
    if incident_id and step and sensor_type and row_index and data_base:
        keys.add(f"source_row::{incident_id}|{step}|{sensor_type}|{row_index}|{data_base}")

    # Real-emitter cache keys. These are scoped to real_data/<source>/<date>/
    # folders by ObservationModelCache, so source/date collisions are already
    # constrained before these keys are used.
    if sensor_type and date_str and source_base and source_row_index:
        keys.add(f"real_source_row::{sensor_type}|{date_str}|{source_base}|{source_row_index}")
    if sensor_type and date_str and source_base and source_file_index:
        keys.add(f"real_source_file_index::{sensor_type}|{date_str}|{source_base}|{source_file_index}")
    if sensor_type and date_str and sensor_id and report_date:
        keys.add(f"real_sensor_time::{sensor_type}|{date_str}|{sensor_id}|{report_date}")
    if sensor_type and date_str and source_base:
        keys.add(f"real_source_file::{sensor_type}|{date_str}|{source_base}")
    return keys


def cache_provenance_match_score(current: Dict[str, Any], cached: Dict[str, Any]) -> int:
    """Return a conservative match score for two provenance dictionaries."""
    score = 0
    for key, weight in [
        ("report_id", 12),
        ("incident_id", 4),
        ("step", 3),
        ("row_index", 3),
        ("raw_observation_index", 5),
        ("sensor_id", 2),
        ("sensor_type", 1),
        ("report_date", 1),
        ("date_str", 3),
        ("source_row_index", 5),
        ("source_file_index", 4),
        ("real_data", 1),
    ]:
        a = _cache_string(current.get(key))
        b = _cache_string(cached.get(key))
        if a and b and a == b:
            score += weight
    for key, weight in [("data_file", 6), ("source_file", 7), ("image_filepath", 4), ("observations_file", 2)]:
        a = _cache_string(current.get(key))
        b = _cache_string(cached.get(key))
        if a and b and a == b:
            score += weight
        elif _cache_path_basename(a) and _cache_path_basename(a) == _cache_path_basename(b):
            score += max(1, weight - 2)
    return score


class ObservationModelCache:
    """Disk cache for observation-model outputs.

    The cache stores exactly the object that the hypothesis stages consume after
    observation_model.py: report identity, location, observed_effects,
    possible_incidents, and model diagnostics.

    full_pipeline.py normally instantiates one cache per incident run, e.g.
    detection/cache/observation_model/by_incident/batch_incident_runs/wildfire1/.
    Inside that folder, each <cache_key>.json corresponds to one normalized
    REPORT / one observation-model output, and index.jsonl plus
    observation_model_outputs.jsonl provide an incident-level debug view.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        enabled: bool = True,
        read: bool = True,
        write: bool = True,
        namespace: str = "observation_model.v1",
        path_aliases: Optional[Sequence[Any]] = None,
        extra_cache_dirs: Optional[Sequence[str | Path]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = bool(enabled)
        self.read = bool(read)
        self.write = bool(write)
        self.namespace = str(namespace)
        self.path_aliases = normalize_path_aliases(path_aliases)
        self.extra_cache_dirs = [Path(path) for path in (extra_cache_dirs or [])]
        self._provenance_index: Dict[str, Dict[str, List[Path]]] = {}
        if self.enabled and (self.read or self.write):
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def primary_cache_dir_for_report(self, report: Optional[Dict[str, Any]] = None) -> Path:
        return route_real_data_cache_dir(self.cache_dir, report)

    def path_for_key(
        self,
        key: str,
        *,
        cache_dir: Optional[str | Path] = None,
        report: Optional[Dict[str, Any]] = None,
    ) -> Path:
        base = Path(cache_dir) if cache_dir is not None else self.primary_cache_dir_for_report(report)
        return base / f"{key}.json"

    def cache_dirs_for_lookup(self, report: Optional[Dict[str, Any]] = None) -> List[Path]:
        dirs: List[Path] = []
        seen: set[str] = set()
        for path in [self.cache_dir, *self.extra_cache_dirs]:
            routed = route_real_data_cache_dir(path, report)
            text = str(routed)
            if text in seen:
                continue
            seen.add(text)
            dirs.append(routed)
        return dirs

    def key_for_report(self, report: Dict[str, Any], *, config: Optional[Dict[str, Any]] = None) -> str:
        return observation_cache_key(report, namespace=self.namespace, config=config)

    def key_variants_for_report(self, report: Dict[str, Any], *, config: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        return cache_key_variants(report, namespace=self.namespace, config=config, path_aliases=self.path_aliases)

    def _output_from_cache_record(
        self,
        record: Dict[str, Any],
        *,
        path: Path,
        cache_dir: Path,
        status: str,
        extra_cache_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        output = record.get("observation_output")
        if not isinstance(output, dict):
            return None
        output = clean_observation_output_for_cache(output)
        model = output.setdefault("model", {})
        if isinstance(model, dict):
            cache_info = {
                "enabled": True,
                "status": status,
                "cache_key": record.get("cache_key") or path.stem,
                "cache_path": str(path),
                "cache_dir": str(cache_dir),
                "primary_cache_dir": str(self.cache_dir),
                "namespace": record.get("namespace") or self.namespace,
                "created_at": record.get("created_at"),
            }
            if extra_cache_info:
                cache_info.update(extra_cache_info)
            model["cache"] = cache_info
        return output

    def _provenance_index_for_dir(self, cache_dir: Path) -> Dict[str, List[Path]]:
        """Build/read a per-incident-folder provenance index over cache JSON files."""
        cache_dir = Path(cache_dir)
        key = str(cache_dir)
        if key in self._provenance_index:
            return self._provenance_index[key]

        index: Dict[str, List[Path]] = {}
        if not cache_dir.exists() or not cache_dir.is_dir():
            self._provenance_index[key] = index
            return index

        for path in cache_dir.glob("*.json"):
            # Cache records are hash-named files. Skip common non-record files.
            if path.name in {"index.json", "summary.json", "metadata.json"}:
                continue
            try:
                with path.open("r", encoding="utf-8") as infile:
                    record = json.load(infile)
                if not isinstance(record, dict) or not isinstance(record.get("observation_output"), dict):
                    continue
                for match_key in cache_provenance_match_keys(_cache_provenance_from_record(record)):
                    index.setdefault(match_key, []).append(path)
            except Exception:
                continue
        self._provenance_index[key] = index
        return index

    def _get_by_provenance_scan(self, report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Fallback lookup: scan this incident folder's cache records by provenance.

        This is intentionally restricted to self.cache_dir and extra_cache_dirs,
        which full_pipeline sets to the same incident subfolder, e.g.
        detection/cache/.../batch_incident_runs/wildfire1.
        """
        current_provenance = _cache_provenance_from_report(report)
        current_keys = cache_provenance_match_keys(current_provenance)
        if not current_keys:
            return None

        best: Optional[Tuple[int, Path, Path, Dict[str, Any], List[str]]] = None
        seen_paths: set[str] = set()
        for cache_dir in self.cache_dirs_for_lookup(report):
            index = self._provenance_index_for_dir(cache_dir)
            candidate_paths: List[Path] = []
            matched_keys_by_path: Dict[str, List[str]] = {}
            for match_key in current_keys:
                for path in index.get(match_key, []):
                    text_path = str(path)
                    matched_keys_by_path.setdefault(text_path, []).append(match_key)
                    if text_path not in seen_paths:
                        candidate_paths.append(path)
                        seen_paths.add(text_path)

            for path in candidate_paths:
                try:
                    with path.open("r", encoding="utf-8") as infile:
                        record = json.load(infile)
                    if not isinstance(record, dict):
                        continue
                    cached_provenance = _cache_provenance_from_record(record)
                    score = cache_provenance_match_score(current_provenance, cached_provenance)
                    matched_keys = matched_keys_by_path.get(str(path), [])
                    # Require a strong synthetic-run match. A report_id match alone is
                    # enough; otherwise require incident + row/data/raw-index evidence.
                    if score < 8 and not any(
                        k.startswith("report_id::") or k.startswith("real_")
                        for k in matched_keys
                    ):
                        continue
                    if best is None or score > best[0]:
                        best = (score, path, Path(cache_dir), record, matched_keys)
                except Exception:
                    continue

        if best is None:
            return None
        score, path, cache_dir, record, matched_keys = best
        return self._output_from_cache_record(
            record,
            path=path,
            cache_dir=cache_dir,
            status="hit_provenance",
            extra_cache_info={
                "lookup_mode": "provenance_scan",
                "provenance_match_score": score,
                "provenance_match_keys": sorted(matched_keys)[:8],
            },
        )

    def get(self, report: Dict[str, Any], *, config: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if not (self.enabled and self.read):
            return None

        variants = self.key_variants_for_report(report, config=config)
        for variant in variants:
            key = str(variant["key"])
            for cache_dir in self.cache_dirs_for_lookup(report):
                path = self.path_for_key(key, cache_dir=cache_dir)
                if not path.exists():
                    continue
                try:
                    with path.open("r", encoding="utf-8") as infile:
                        record = json.load(infile)
                    output = record.get("observation_output")
                    if not isinstance(output, dict):
                        continue
                    is_alias_hit = variant.get("alias") != "current" or Path(cache_dir) != self.primary_cache_dir_for_report(report)
                    return self._output_from_cache_record(
                        record,
                        path=path,
                        cache_dir=Path(cache_dir),
                        status="hit_alias" if is_alias_hit else "hit",
                        extra_cache_info={
                            "lookup_alias": variant.get("alias"),
                            "lookup_alias_index": variant.get("alias_index"),
                            "num_key_variants_checked": len(variants),
                        },
                    )
                except Exception:
                    # Cache failures should never break streaming inference or cause the
                    # heavy model to be skipped. Treat a bad/corrupt cache record as a
                    # miss and let the caller recompute the observation output.
                    continue
        provenance_hit = self._get_by_provenance_scan(report)
        if provenance_hit is not None:
            return provenance_hit
        return None

    def put(
        self,
        report: Dict[str, Any],
        observation_output: Dict[str, Any],
        *,
        config: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        if not (self.enabled and self.write):
            return None
        key = self.key_for_report(report, config=config)
        cache_dir = self.primary_cache_dir_for_report(report)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for_key(key, cache_dir=cache_dir)
        record = {
            "schema_version": "observation_model_cache.v1",
            "cache_key": key,
            "namespace": self.namespace,
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "report_identity": report_cache_identity(report),
            "config": _json_safe(config or {}),
            "cache_layout": "real_data_by_source_date" if cache_dir != self.cache_dir and is_real_data_report(report) else "flat_or_incident",
            "real_data_cache": {
                "enabled": bool(is_real_data_report(report)),
                "source": real_data_source_name(report) if is_real_data_report(report) else None,
                "date_str": real_data_date_str(report) if is_real_data_report(report) else None,
            },
            "observation_output": clean_observation_output_for_cache(observation_output),
        }
        tmp_path = path.with_suffix(".tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as outfile:
                json.dump(record, outfile, ensure_ascii=False, indent=2, sort_keys=True)
                outfile.write("\n")
            tmp_path.replace(path)
            self._provenance_index.pop(str(cache_dir), None)

            clean_output = record["observation_output"]
            provenance = observation_output_provenance(report)
            observed_effect_names = [
                str(item.get("name"))
                for item in clean_output.get("observed_effects") or []
                if isinstance(item, dict) and item.get("name")
            ]
            possible_incident_names = [
                str(item.get("name"))
                for item in clean_output.get("possible_incidents") or []
                if isinstance(item, dict) and item.get("name")
            ]
            index_row = {
                "cache_key": key,
                "created_at": record["created_at"],
                "cache_path": str(path),
                "cache_dir": str(cache_dir),
                "namespace": self.namespace,
                "report_id": report.get("report_id"),
                "report_date": report.get("report_date"),
                "sensor_id": report.get("sensor_id"),
                "sensor_name": report.get("sensor_name"),
                "sensor_type": report.get("sensor_type"),
                "raw_observation_index": provenance.get("raw_observation_index"),
                "incident_id": provenance.get("incident_id"),
                "step": provenance.get("step"),
                "row_index": provenance.get("row_index"),
                "data_file": provenance.get("data_file"),
                "observed_effects": observed_effect_names,
                "possible_incidents": possible_incident_names,
            }
            index_row = {k: v for k, v in index_row.items() if v is not None}
            with (cache_dir / "index.jsonl").open("a", encoding="utf-8") as index_file:
                index_file.write(json.dumps(index_row, ensure_ascii=False) + "\n")
            # Human/debug-friendly ordered stream of cached observation outputs
            # for this incident-specific cache folder. The canonical cache record
            # remains the per-report <cache_key>.json above.
            with (cache_dir / "observation_model_outputs.jsonl").open("a", encoding="utf-8") as output_file:
                output_file.write(json.dumps(clean_output, ensure_ascii=False) + "\n")
            return key
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
            return None


# ---------------------------------------------------------------------------
# Report preparation
# ---------------------------------------------------------------------------


def is_image_report(report: Dict[str, Any]) -> bool:
    sensor_type = str(report.get("sensor_type") or "").lower()
    modality = str((report.get("metadata") or {}).get("modality") or "").lower()
    data = report.get("data") or {}
    return modality == "image" or sensor_type in {"cctv", "camera", "image"} or "image_filepath" in data


def compact_report_for_model(report: Dict[str, Any], *, include_image_path: bool = False) -> Dict[str, Any]:
    """Remove simulator-only leakage before sending a report to an LLM/VLM.

    Synthetic files often encode the true incident type in filenames or IDs.
    The observation model should infer from the sensor content, not from fields
    like `incident_id`, `report_id`, or `data_file`.
    """
    data = dict(report.get("data") or {})
    if not include_image_path:
        data.pop("image_filepath", None)

    metadata = report.get("metadata") or {}
    safe_metadata = {key: metadata[key] for key in SAFE_METADATA_KEYS if key in metadata}

    return {
        "report_date": report.get("report_date"),
        "sensor_type": report.get("sensor_type"),
        "sensor_name": report.get("sensor_name"),
        "location": report.get("location"),
        "data": data,
        "metadata": safe_metadata,
    }


def safe_text_blob(report: Dict[str, Any]) -> str:
    """Flatten only non-leaky report content into searchable text for heuristics."""
    compact = compact_report_for_model(report, include_image_path=False)
    return json.dumps(compact, ensure_ascii=False, sort_keys=True).lower()


# ---------------------------------------------------------------------------
# Text-source location inference
# ---------------------------------------------------------------------------

TEXT_LOCATION_SENSOR_TYPES = {
    "twitter",
    "x",
    "x.com",
    "social",
    "social_media",
    "citizen",
    "citizen_report",
    "news",
}

LOCATION_HINT_KEYS = {
    "location",
    "location_name",
    "place",
    "place_name",
    "region",
    "area",
    "neighborhood",
    "city",
    "address",
    "road",
    "street",
}


def location_has_lat_lon(location: Any) -> bool:
    if not isinstance(location, dict):
        return False
    lat = location.get("latitude", location.get("lat"))
    lon = location.get("longitude", location.get("lon"))
    try:
        return lat is not None and lon is not None and float(lat) == float(lat) and float(lon) == float(lon)
    except (TypeError, ValueError):
        return False


def is_text_location_source(report: Dict[str, Any]) -> bool:
    sensor_type = str(report.get("sensor_type") or "").strip().lower()
    modality = str((report.get("metadata") or {}).get("modality") or "").strip().lower()
    return sensor_type in TEXT_LOCATION_SENSOR_TYPES or modality in {"text", "social", "citizen"}


def _walk_text_fields(value: Any) -> Iterator[Tuple[str, str]]:
    """Yield (key, text) pairs from nested report data without using leaky IDs/paths."""
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            key_lower = key_text.lower()
            if key_lower in {"incident_id", "report_id", "data_file", "image_filepath", "filepath", "filename"}:
                continue
            yield from _walk_text_fields_with_key(key_text, child)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_text_fields(item)


def _walk_text_fields_with_key(key: str, value: Any) -> Iterator[Tuple[str, str]]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            yield key, stripped
    elif isinstance(value, dict):
        for child_key, child in value.items():
            yield from _walk_text_fields_with_key(str(child_key), child)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_text_fields_with_key(key, item)


def location_text_context(report: Dict[str, Any]) -> str:
    compact = compact_report_for_model(report, include_image_path=False)
    pieces: List[str] = []
    for key, value in _walk_text_fields(compact):
        if key.lower() in LOCATION_HINT_KEYS:
            pieces.insert(0, f"{key}: {value}")
        else:
            pieces.append(f"{key}: {value}")
    return "\n".join(pieces[:80])


def location_extraction_prompt(report: Dict[str, Any]) -> str:
    compact = compact_report_for_model(report, include_image_path=False)
    return f"""
You are extracting a geographic reference from one text/citizen/social-media REPORT.
Return the most specific place, road, neighborhood, park, campus, city, or named region that the report says the observation is about.

Rules:
- Use only report text/data/sensor_name fields, not report_id, incident_id, filenames, or data_file paths.
- Prefer a named region/place over a vague direction.
- If the report already has latitude/longitude, return null; geocoding is unnecessary.
- If no place is mentioned, return null.

REPORT:
{json.dumps(compact, ensure_ascii=False, indent=2, sort_keys=True)}

Return only valid JSON with this exact shape:
{{
  "location_name": "place name or null",
  "confidence": "low|medium|high",
  "evidence": "short quote or reason"
}}
""".strip()


def normalize_location_candidate(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    name = raw.get("location_name") or raw.get("place") or raw.get("region") or raw.get("name")
    if name is None:
        return None
    name = str(name).strip()
    if not name or name.lower() in {"null", "none", "unknown", "n/a"}:
        return None
    confidence = str(raw.get("confidence") or "low").strip().lower()
    if confidence not in {"low", "medium", "high"}:
        confidence = "low"
    return {
        "location_name": name,
        "confidence": confidence,
        "evidence": str(raw.get("evidence") or raw.get("reason") or ""),
        "method": raw.get("method") or "model_or_heuristic_text_location_extraction",
    }


def heuristic_text_location_candidate(report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Cheap fallback: use explicit location fields, then simple preposition patterns."""
    compact = compact_report_for_model(report, include_image_path=False)

    for key, value in _walk_text_fields(compact):
        if key.lower() in LOCATION_HINT_KEYS:
            text = value.strip()
            if text and not re.match(r"^-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?$", text):
                return {
                    "location_name": text,
                    "confidence": "medium",
                    "evidence": f"Explicit location field {key!r}.",
                    "method": "heuristic_location_field",
                }

    text = location_text_context(report)
    if not text:
        return None

    # Capture short named-place phrases after common location prepositions.
    patterns = [
        r"\b(?:near|around|at|in|by|outside|inside)\s+([A-Z][A-Za-z0-9&.'\- ]{2,80}?)(?:[.,;!?:\n]|$)",
        r"\b(?:near|around|at|in|by|outside|inside)\s+([a-z][A-Za-z0-9&.'\- ]{2,80}?)(?:[.,;!?:\n]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        name = match.group(1).strip(" -")
        # Avoid returning a full sentence fragment.
        name = re.split(r"\b(?:with|where|after|because|due to|reports?|says?)\b", name, maxsplit=1)[0].strip()
        words = name.split()
        if 1 <= len(words) <= 8:
            return {
                "location_name": name,
                "confidence": "low",
                "evidence": f"Matched location phrase: {match.group(0)[:120]}",
                "method": "heuristic_preposition_pattern",
            }
    return None


def import_geo_manager_class() -> Optional[Any]:
    try:
        from detection.geo_manager import GeoManager  # type: ignore
        return GeoManager
    except Exception:
        try:
            from geo_manager import GeoManager  # type: ignore
            return GeoManager
        except Exception:
            return None


def centroid_from_geo_region(location_name: str) -> Optional[Dict[str, Any]]:
    GeoManager = import_geo_manager_class()
    if GeoManager is None:
        return None
    try:
        geo_manager = GeoManager()
        record = geo_manager.get_geo_region(location_name)
    except Exception:
        return None
    if not isinstance(record, dict) or record.get("status") != "ok":
        return None
    geom = record.get("geometry")
    if geom is None:
        return None
    try:
        centroid = geom.centroid
        return {
            "latitude": float(centroid.y),
            "longitude": float(centroid.x),
            "inferred": True,
            "inference_method": "geo_manager_region_centroid",
            "location_name": location_name,
            "geo_source": record.get("source"),
            "geo_method": record.get("method"),
            "geometry_type": record.get("geometry_type"),
        }
    except Exception:
        return None


def infer_text_report_location(
    report: Dict[str, Any],
    *,
    openai_backend: Optional[Any] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Infer lat/lon for Twitter/citizen/news text reports lacking coordinates.

    Returns (location, metadata). If no region can be extracted or geocoded, both
    values are None. The returned location uses the centroid of the region from
    GeoManager, as requested.
    """
    if location_has_lat_lon(report.get("location")):
        return report.get("location"), None
    if not is_text_location_source(report):
        return None, None

    candidate: Optional[Dict[str, Any]] = None
    if openai_backend is not None and hasattr(openai_backend, "infer_text_location"):
        try:
            candidate = normalize_location_candidate(openai_backend.infer_text_location(report))
        except Exception:
            candidate = None

    if candidate is None:
        candidate = heuristic_text_location_candidate(report)

    if candidate is None:
        return None, {
            "status": "no_location_candidate",
            "reason": "Text/social/citizen report did not contain an explicit or extractable place name.",
        }

    location = centroid_from_geo_region(candidate["location_name"])
    if location is None:
        return None, {"attempted_location": candidate, "status": "geocode_failed"}

    metadata = {
        "status": "ok",
        "candidate": candidate,
        "centroid_location": location,
    }
    return location, metadata


def resolve_observation_location(
    report: Dict[str, Any],
    *,
    openai_backend: Optional[Any] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Return explicit report location, or an inferred centroid for text sources."""
    explicit = report.get("location")
    if location_has_lat_lon(explicit):
        return explicit, None
    return infer_text_report_location(report, openai_backend=openai_backend)


# ---------------------------------------------------------------------------
# Normalization and validation
# ---------------------------------------------------------------------------


def normalize_level(value: Any, default: Level = "low") -> Level:
    level = str(value or default).strip().lower()
    if level in VALID_LEVELS:
        return level  # type: ignore[return-value]
    return default


def score_to_level(score: float) -> Level:
    for threshold, level in SCORE_TO_LEVEL:
        if score >= threshold:
            return level
    return "low"


def normalize_raw_label(raw: Dict[str, Any], allowed: set[str]) -> Optional[ObservationLabel]:
    name = raw.get("name") or raw.get("label") or raw.get("effect") or raw.get("incident")
    if not isinstance(name, str):
        return None
    name = name.strip()
    if name not in allowed:
        return None

    if "level" in raw:
        level = normalize_level(raw.get("level"))
        score = LEVEL_TO_SCORE[level]
    else:
        try:
            numeric_score = float(raw.get("score", LEVEL_TO_SCORE["low"]))
        except (TypeError, ValueError):
            numeric_score = LEVEL_TO_SCORE["low"]
        numeric_score = max(0.0, min(1.0, numeric_score))
        level = score_to_level(numeric_score)
        score = LEVEL_TO_SCORE[level]

    evidence = str(raw.get("evidence") or raw.get("rationale") or raw.get("reason") or "")
    return ObservationLabel(name=name, level=level, score=score, evidence=evidence)


def dedupe_keep_highest(labels: Sequence[ObservationLabel]) -> List[ObservationLabel]:
    best_by_name: Dict[str, ObservationLabel] = {}
    for label in labels:
        old = best_by_name.get(label.name)
        if old is None or label.score > old.score:
            best_by_name[label.name] = label
    return sorted(best_by_name.values(), key=lambda item: (-item.score, item.name))




EFFECT_IMPLIED_INCIDENT_PRIORS: Dict[str, List[Tuple[str, Level, str]]] = {
    "possible_smoke_or_haze": [
        ("wildfire", "medium", "Smoke/haze is consistent with a wildfire source."),
        ("urban fire", "medium", "Smoke/haze is consistent with an urban fire source."),
        ("fire", "medium", "Smoke/haze is consistent with a fire source."),
        ("hazardous material release", "low", "Airborne haze can also be consistent with a hazardous material release."),
    ],
    "visible_flames_or_fire": [
        ("urban fire", "high", "Visible flames/fire are direct fire evidence."),
        ("fire", "high", "Visible flames/fire are direct fire evidence."),
        ("wildfire", "medium", "Visible flames/fire can be consistent with wildfire in vegetated areas."),
    ],
    "standing_or_flowing_water": [
        ("flood", "high", "Standing or flowing water is direct flood evidence."),
    ],
    "stopped_or_slow_traffic": [
        ("road closure", "medium", "Slow/stopped traffic is consistent with a road closure or blockage."),
        ("road vehicle accident", "medium", "Slow/stopped traffic is consistent with a vehicle incident."),
        ("severe storm damage", "low", "Severe storm damage can disrupt traffic."),
    ],
    "high_vehicle_density": [
        ("road closure", "medium", "High vehicle density is consistent with a traffic disruption."),
        ("road vehicle accident", "low", "High vehicle density can be consistent with a vehicle incident."),
    ],
    "road_blockage_or_barricade": [
        ("road closure", "high", "A blockage/barricade is direct road closure evidence."),
        ("road vehicle accident", "medium", "Road blockages can result from vehicle incidents."),
        ("civil protest", "low", "Barricades or blocked roads can occur around protests."),
        ("demonstration", "low", "Barricades or blocked roads can occur around demonstrations."),
    ],
    "high_pedestrian_density": [
        ("civil protest", "medium", "High pedestrian density is consistent with a protest or gathering."),
        ("demonstration", "medium", "High pedestrian density is consistent with a demonstration or gathering."),
    ],
    "visible_damage_or_debris": [
        ("road vehicle accident", "medium", "Visible damage/debris can be caused by a vehicle incident."),
        ("earthquake damage", "medium", "Visible damage/debris can be caused by earthquake damage."),
        ("severe storm damage", "medium", "Visible damage/debris can be caused by storm damage."),
        ("terrorist attack", "low", "Damage/debris can be consistent with an attack when supported by other evidence."),
    ],
    "emergency_vehicle_presence": [
        ("urban fire", "low", "Emergency vehicles can support a fire hypothesis."),
        ("road vehicle accident", "low", "Emergency vehicles can support a vehicle-incident hypothesis."),
        ("active shooter situation", "low", "Emergency vehicles can support a public-safety incident hypothesis."),
    ],
}


def augment_incidents_from_effects(
    effects: Sequence[ObservationLabel],
    incidents: Sequence[ObservationLabel],
    *,
    allowed_incidents: Sequence[str],
    only_when_empty: bool = True,
) -> List[ObservationLabel]:
    """Add weak incident candidates for effect-only sensor reports.

    Source-hypothesis proposal requires an incident type. Numeric sensors such as
    air-quality and traffic sensors often produce effects without explicitly naming
    an incident. This bridge lets those effects seed plausible incident classes
    while keeping the evidence weaker than an explicit text/VLM incident label.
    """
    if only_when_empty and incidents:
        return list(incidents)

    allowed = set(allowed_incidents)
    by_name: Dict[str, ObservationLabel] = {item.name: item for item in incidents}

    for effect in effects:
        priors = EFFECT_IMPLIED_INCIDENT_PRIORS.get(effect.name, [])
        for incident_name, base_level, rationale in priors:
            if incident_name not in allowed:
                continue
            # Do not let an effect-only inference become stronger than the effect.
            level: Level = base_level
            if effect.score <= LEVEL_TO_SCORE["low"]:
                level = "low"
            elif effect.score < LEVEL_TO_SCORE["high"] and base_level == "high":
                level = "medium"
            candidate = ObservationLabel(
                name=incident_name,
                level=level,
                score=LEVEL_TO_SCORE[level],
                evidence=f"Effect-only inference from {effect.name}: {rationale}",
            )
            old = by_name.get(incident_name)
            if old is None or candidate.score > old.score:
                by_name[incident_name] = candidate

    return dedupe_keep_highest(list(by_name.values()))


def image_heuristic_diagnostic(report: Dict[str, Any], model_name: str, effects: Sequence[ObservationLabel], incidents: Sequence[ObservationLabel]) -> Optional[Dict[str, Any]]:
    if model_name != "heuristic" or not is_image_report(report) or effects or incidents:
        return None
    return {
        "status": "image_not_classified_in_heuristic_mode",
        "reason": (
            "Heuristic mode does not inspect image pixels and intentionally does not infer "
            "effects/incidents from synthetic image filenames. Use MODEL_BACKEND='openai' "
            "or MODEL_BACKEND='langchain' for CCTV/image reports."
        ),
    }

def validate_model_payload(
    payload: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
) -> Tuple[List[ObservationLabel], List[ObservationLabel]]:
    effect_set = set(allowed_effects)
    incident_set = set(allowed_incidents)

    raw_effects = payload.get("observed_effects") or payload.get("effects") or []
    raw_incidents = payload.get("possible_incidents") or payload.get("incidents") or []

    if not isinstance(raw_effects, list):
        raw_effects = []
    if not isinstance(raw_incidents, list):
        raw_incidents = []

    effects: List[ObservationLabel] = []
    incidents: List[ObservationLabel] = []

    for raw in raw_effects:
        if isinstance(raw, dict):
            label = normalize_raw_label(raw, effect_set)
            if label is not None:
                effects.append(label)

    for raw in raw_incidents:
        if isinstance(raw, dict):
            label = normalize_raw_label(raw, incident_set)
            if label is not None:
                incidents.append(label)

    return dedupe_keep_highest(effects), dedupe_keep_highest(incidents)


# ---------------------------------------------------------------------------
# Local heuristic model for development and sanity checks
# ---------------------------------------------------------------------------


def add_label(
    labels: Dict[str, ObservationLabel],
    allowed: set[str],
    name: str,
    level: Level,
    evidence: str,
) -> None:
    if name not in allowed:
        return
    candidate = ObservationLabel(
        name=name,
        level=level,
        score=LEVEL_TO_SCORE[level],
        evidence=evidence,
    )
    old = labels.get(name)
    if old is None or candidate.score > old.score:
        labels[name] = candidate


def any_pattern(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def numeric_value(data: Dict[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        value = data.get(key)
        try:
            if value is not None and value != "":
                return float(value)
        except (TypeError, ValueError):
            continue
    return None


def heuristic_observation_model(
    report: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
) -> Tuple[List[ObservationLabel], List[ObservationLabel]]:
    """Fast deterministic model for development.

    This is intentionally conservative and mostly keyword/threshold based. It is
    not intended to replace an LLM/VLM; it lets the rest of the pipeline run
    without API calls.
    """
    effect_set = set(allowed_effects)
    incident_set = set(allowed_incidents)
    effects: Dict[str, ObservationLabel] = {}
    incidents: Dict[str, ObservationLabel] = {}

    data = report.get("data") or {}
    if not isinstance(data, dict):
        data = {}
    text = safe_text_blob(report)
    sensor_type = str(report.get("sensor_type") or "").lower()

    # Do not guess image content from synthetic image filenames. In heuristic
    # mode, image-only reports need a VLM to produce meaningful visual labels.
    if is_image_report(report):
        return [], []

    # Air quality: PM2.5/AQI spikes are visual/physical evidence of smoke or haze,
    # but do not by themselves prove wildfire without supporting text.
    aqi = numeric_value(data, "aqi")
    pm25 = numeric_value(data, "pm25", "pm2_5", "pm2.5")
    pm10 = numeric_value(data, "pm10")

    if aqi is not None or pm25 is not None or pm10 is not None:
        if (aqi is not None and aqi >= 200) or (pm25 is not None and pm25 >= 150):
            add_label(effects, effect_set, "possible_smoke_or_haze", "high", "Very elevated AQI/PM values.")
        elif (aqi is not None and aqi >= 100) or (pm25 is not None and pm25 >= 55):
            add_label(effects, effect_set, "possible_smoke_or_haze", "medium", "Elevated AQI/PM values.")

    # Traffic speed / occupancy effects.
    speed = numeric_value(data, "data_avg_speed", "avg_speed", "speed_mph")
    occupancy = numeric_value(data, "data_avg_occupancy", "avg_occupancy", "occupancy")
    if speed is not None:
        if speed <= 15:
            add_label(effects, effect_set, "stopped_or_slow_traffic", "high", f"Very low traffic speed: {speed}.")
        elif speed <= 30:
            add_label(effects, effect_set, "stopped_or_slow_traffic", "medium", f"Reduced traffic speed: {speed}.")
    if occupancy is not None:
        if occupancy >= 0.75:
            add_label(effects, effect_set, "high_vehicle_density", "high", f"High lane occupancy: {occupancy}.")
        elif occupancy >= 0.45:
            add_label(effects, effect_set, "high_vehicle_density", "medium", f"Elevated lane occupancy: {occupancy}.")

    # General keyword effects.
    if any_pattern(text, [r"\bsmoke\b", r"\bhaze\b", r"poor air quality", r"unhealthy air"]):
        add_label(effects, effect_set, "possible_smoke_or_haze", "high", "Report mentions smoke, haze, or poor air quality.")
    if any_pattern(text, [r"\bflames?\b", r"\bvisible fire\b", r"\bblaze\b", r"\bburning\b"]):
        add_label(effects, effect_set, "visible_flames_or_fire", "high", "Report mentions flames, blaze, or burning.")
    if any_pattern(text, [r"\bflood\b", r"\bflooding\b", r"standing water", r"flowing water", r"water covering"]):
        add_label(effects, effect_set, "standing_or_flowing_water", "high", "Report mentions flooding or water accumulation.")
    if any_pattern(text, [r"road closed", r"road closure", r"closed road", r"\bclosure\b", r"barricade", r"blocked road", r"blocked lane"]):
        add_label(effects, effect_set, "road_blockage_or_barricade", "high", "Report mentions a road closure, blockage, or barricade.")
    if any_pattern(text, [r"\bdebris\b", r"\bdamage\b", r"destroyed", r"collapsed", r"wreckage", r"crash", r"collision"]):
        add_label(effects, effect_set, "visible_damage_or_debris", "medium", "Report mentions damage, debris, crash, or destruction.")
    if any_pattern(text, [r"emergency vehicle", r"fire truck", r"firefighters?", r"police", r"ambulance", r"responders?"]):
        add_label(effects, effect_set, "emergency_vehicle_presence", "medium", "Report mentions responders or emergency vehicles.")
    if any_pattern(text, [r"crowd", r"large group", r"march", r"protesters?", r"demonstrators?"]):
        add_label(effects, effect_set, "high_pedestrian_density", "medium", "Report mentions crowds, marchers, or demonstrators.")
    if any_pattern(text, [r"heavy traffic", r"traffic congestion", r"gridlock", r"jammed"]):
        add_label(effects, effect_set, "high_vehicle_density", "high", "Report mentions heavy traffic or congestion.")
        add_label(effects, effect_set, "stopped_or_slow_traffic", "medium", "Congestion implies slow traffic.")

    # Incident hypotheses. These are deliberately sparse and evidence-driven.
    if any_pattern(text, [r"\bwildfire\b", r"brush fire", r"forest fire"]):
        add_label(incidents, incident_set, "wildfire", "high", "Report explicitly mentions wildfire/brush fire.")
        add_label(incidents, incident_set, "fire", "medium", "Wildfire is a fire-related incident.")
    elif "possible_smoke_or_haze" in effects and any_pattern(text, [r"hot and dry", r"dry conditions", r"westerly wind", r"red flag"]):
        add_label(incidents, incident_set, "wildfire", "medium", "Smoke/haze plus hot, dry, windy conditions.")
        add_label(incidents, incident_set, "fire", "low", "Smoke/haze may indicate fire.")
    elif "visible_flames_or_fire" in effects or any_pattern(text, [r"\bfire\b"]):
        add_label(incidents, incident_set, "fire", "high", "Report explicitly indicates fire.")

    if any_pattern(text, [r"road closed", r"road closure", r"closed due to", r"blocked road", r"blocked lane"]):
        add_label(incidents, incident_set, "road closure", "high", "Report explicitly mentions road closure/blockage.")
    elif "stopped_or_slow_traffic" in effects and "high_vehicle_density" in effects:
        add_label(incidents, incident_set, "road closure", "low", "Slow dense traffic can be consistent with a closure.")
        add_label(incidents, incident_set, "road vehicle accident", "low", "Slow dense traffic can be consistent with a vehicle incident.")

    if any_pattern(text, [r"\bflood\b", r"\bflooding\b", r"flash flood"]):
        add_label(incidents, incident_set, "flood", "high", "Report explicitly mentions flood/flooding.")
    if any_pattern(text, [r"collision", r"car crash", r"vehicle accident", r"multi-vehicle", r"crash"]):
        add_label(incidents, incident_set, "road vehicle accident", "high", "Report mentions crash/collision.")
    if any_pattern(text, [r"active shooter", r"gunman", r"shots fired", r"shooting"]):
        add_label(incidents, incident_set, "active shooter situation", "high", "Report mentions active shooter or shooting.")
        add_label(incidents, incident_set, "dangerous person threat", "medium", "Shooter/gunman implies dangerous person threat.")
    if any_pattern(text, [r"bomb threat", r"suspicious package", r"explosive device"]):
        add_label(incidents, incident_set, "bomb threat", "high", "Report mentions bomb threat or explosive device.")
    if any_pattern(text, [r"dangerous person", r"armed suspect", r"wanted suspect", r"threatening person"]):
        add_label(incidents, incident_set, "dangerous person threat", "high", "Report mentions dangerous or armed person.")
    if any_pattern(text, [r"civil protest", r"protesters?", r"march", r"rally", r"demonstration"]):
        level: Level = "high" if any_pattern(text, [r"civil protest", r"demonstration"]) else "medium"
        add_label(incidents, incident_set, "civil protest", level, "Report mentions protest/rally/march.")
        add_label(incidents, incident_set, "demonstration", level, "Report mentions demonstration/protest activity.")
    if any_pattern(text, [r"school closed", r"school closure", r"classes canceled", r"campus closed"]):
        add_label(incidents, incident_set, "school closing", "high", "Report mentions school closure or canceled classes.")
    if any_pattern(text, [r"terrorist", r"terrorism", r"terror attack"]):
        add_label(incidents, incident_set, "terrorist incident", "high", "Report mentions terrorism/terrorist incident.")
    if any_pattern(text, [r"industrial accident", r"chemical spill", r"factory fire", r"refinery", r"warehouse explosion"]):
        add_label(incidents, incident_set, "industrial crime", "medium", "Report mentions industrial facility/crime/accident indicators.")
    if any_pattern(text, [r"burglary", r"break-in", r"home invasion", r"robbery at home"]):
        add_label(incidents, incident_set, "home crime", "high", "Report mentions burglary, break-in, or home invasion.")

    return dedupe_keep_highest(list(effects.values())), dedupe_keep_highest(list(incidents.values()))


# ---------------------------------------------------------------------------
# LLM/VLM prompting and OpenAI-compatible backend
# ---------------------------------------------------------------------------


def observation_model_prompt(
    report: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    image_mode: bool = False,
) -> str:
    """Prompt text shared by LLM and VLM calls."""
    compact = compact_report_for_model(report, include_image_path=False)
    modality_note = (
        "You are also given the image content. Use visible evidence in the image, "
        "not the image filename, as the primary evidence."
        if image_mode
        else "Use only the text/numeric fields in the report."
    )

    return f"""
You are an observation model for simulated multimodal urban incident sensing.
You receive exactly one REPORT from exactly one sensor/source.

Task:
1. Identify observable effects directly indicated by this single report.
2. Identify possible incident types that this single report could indicate.

Allowed observed_effects labels:
{json.dumps(list(allowed_effects), ensure_ascii=False)}

Allowed possible_incidents labels:
{json.dumps(list(allowed_incidents), ensure_ascii=False)}

Levels and numeric meaning:
- low: weak but plausible evidence, score 0.2
- medium: plausible/indirect evidence, score 0.6
- high: strong/direct evidence, score 1.0

Rules:
- Return a sparse result. Omit irrelevant effects/incidents.
- Use only the allowed labels exactly as written.
- Be conservative. It is valid to return empty lists.
- Do not infer from report_id, incident_id, filenames, or data_file paths.
- {modality_note}
- Do not output labels just because they are generally associated with an incident; output them only when this report indicates them.

REPORT:
{json.dumps(compact, ensure_ascii=False, indent=2, sort_keys=True)}

Return only valid JSON with this exact shape:
{{
  "observed_effects": [
    {{"name": "effect_label", "level": "low|medium|high", "evidence": "short evidence"}}
  ],
  "possible_incidents": [
    {{"name": "incident_label", "level": "low|medium|high", "evidence": "short evidence"}}
  ]
}}
""".strip()


def extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from model output, including fenced JSON."""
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


def image_to_data_url(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {path}")
    mime_type = mimetypes.guess_type(str(path))[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"




def model_uses_fixed_temperature(model_name: str) -> bool:
    """Return True for OpenAI models that reject custom temperature values.

    GPT-5 and o-series/reasoning-style models currently use a fixed default
    temperature. For those models, the OpenAI API can reject explicit
    temperature values such as 0.0, so callers should omit the parameter.
    """
    name = str(model_name or "").strip().lower()
    return (
        name.startswith("gpt-5")
        or name.startswith("o1")
        or name.startswith("o3")
        or name.startswith("o4")
        or name.startswith("o5")
    )

class OpenAICompatibleBackend:
    """Small OpenAI-compatible backend for LLM/VLM inference.

    Requires the `openai` Python package and an API key configured in your
    environment. This code uses chat-completions-style messages because many
    local and hosted providers support that format.
    """

    def __init__(
        self,
        *,
        text_model: str,
        vision_model: str,
        temperature: Optional[float] = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI backend requires `pip install openai`, or use MODEL_BACKEND='heuristic'."
            ) from exc

        self.client = OpenAI()
        self.text_model = text_model
        self.vision_model = vision_model
        self.temperature = temperature

    def _chat_completion_kwargs(self, *, model: str) -> Dict[str, Any]:
        """Return optional Chat Completions kwargs supported by this model."""
        kwargs: Dict[str, Any] = {}
        if self.temperature is not None and not model_uses_fixed_temperature(model):
            kwargs["temperature"] = self.temperature
        return kwargs

    def classify_text_report(
        self,
        report: Dict[str, Any],
        *,
        allowed_effects: Sequence[str],
        allowed_incidents: Sequence[str],
    ) -> Dict[str, Any]:
        prompt = observation_model_prompt(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            image_mode=False,
        )
        response = self.client.chat.completions.create(
            model=self.text_model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            **self._chat_completion_kwargs(model=self.text_model),
        )
        content = response.choices[0].message.content or "{}"
        return extract_json_object(content)

    def infer_text_location(self, report: Dict[str, Any]) -> Dict[str, Any]:
        prompt = location_extraction_prompt(report)
        response = self.client.chat.completions.create(
            model=self.text_model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            **self._chat_completion_kwargs(model=self.text_model),
        )
        content = response.choices[0].message.content or "{}"
        return extract_json_object(content)

    def classify_image_report(
        self,
        report: Dict[str, Any],
        *,
        allowed_effects: Sequence[str],
        allowed_incidents: Sequence[str],
    ) -> Dict[str, Any]:
        image_path = (report.get("data") or {}).get("image_filepath")
        if not image_path:
            # No image bytes available. Fall back to text context only.
            return self.classify_text_report(
                report,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )

        prompt = observation_model_prompt(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            image_mode=True,
        )
        response = self.client.chat.completions.create(
            model=self.vision_model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Return only valid JSON."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
                    ],
                },
            ],
            **self._chat_completion_kwargs(model=self.vision_model),
        )
        content = response.choices[0].message.content or "{}"
        return extract_json_object(content)



class LangChainChatBackend:
    """LangChain ChatOpenAI-compatible backend for LLM/VLM inference.

    `full_pipeline.py` builds the `ChatOpenAI` object using the user's usual
    config.json pattern and passes it here. This class only handles prompt/message
    formatting and JSON parsing.
    """

    def __init__(self, *, llm: Any, model_name: str = "langchain") -> None:
        self.llm = llm
        self.model_name = model_name

    @staticmethod
    def _message_content(response: Any) -> str:
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        # Some multimodal/chat providers can return structured content blocks.
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        return str(content or "{}")

    def classify_text_report(
        self,
        report: Dict[str, Any],
        *,
        allowed_effects: Sequence[str],
        allowed_incidents: Sequence[str],
    ) -> Dict[str, Any]:
        prompt = observation_model_prompt(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            image_mode=False,
        )
        try:
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

            response = self.llm.invoke([
                SystemMessage(content="Return only valid JSON."),
                HumanMessage(content=prompt),
            ])
        except ImportError:
            # Fallback for chat-like objects that accept OpenAI-style dict messages.
            response = self.llm.invoke([
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ])
        return extract_json_object(self._message_content(response))

    def infer_text_location(self, report: Dict[str, Any]) -> Dict[str, Any]:
        prompt = location_extraction_prompt(report)
        try:
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

            response = self.llm.invoke([
                SystemMessage(content="Return only valid JSON."),
                HumanMessage(content=prompt),
            ])
        except ImportError:
            response = self.llm.invoke([
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ])
        return extract_json_object(self._message_content(response))

    def classify_image_report(
        self,
        report: Dict[str, Any],
        *,
        allowed_effects: Sequence[str],
        allowed_incidents: Sequence[str],
    ) -> Dict[str, Any]:
        image_path = (report.get("data") or {}).get("image_filepath")
        if not image_path:
            return self.classify_text_report(
                report,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )

        prompt = observation_model_prompt(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            image_mode=True,
        )
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
        ]
        try:
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore

            response = self.llm.invoke([
                SystemMessage(content="Return only valid JSON."),
                HumanMessage(content=content),
            ])
        except ImportError:
            response = self.llm.invoke([
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": content},
            ])
        return extract_json_object(self._message_content(response))

# ---------------------------------------------------------------------------
# End-to-end observation model
# ---------------------------------------------------------------------------


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _summarize_anomaly_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Keep compact anomaly-gate diagnostics in the observation-model output."""
    anomaly = payload.get("anomaly") if isinstance(payload, dict) else None
    if not isinstance(anomaly, dict):
        anomaly = {}
    return {
        "score": _safe_float(anomaly.get("score"), 0.0),
        "modality": anomaly.get("modality"),
        "effect_candidates": len(payload.get("observed_effects") or []),
        "incident_candidates": len(payload.get("possible_incidents") or []),
        "diagnostics": anomaly.get("diagnostics") or {},
    }


def _clear_anomaly_metadata(report: Dict[str, Any]) -> None:
    # Avoid carrying stale diagnostics if the same report object is reused.
    report.pop("_anomaly_preprocessing", None)



def _parse_datetime_utc(value: Any) -> Optional[datetime]:
    """Parse a report/particle timestamp into UTC, returning None on failure."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _report_location_tuple(report: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    loc = report.get("location")
    if not isinstance(loc, dict):
        return None
    lat = loc.get("latitude", loc.get("lat"))
    lon = loc.get("longitude", loc.get("lon"))
    try:
        if lat is None or lon is None:
            return None
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
    return 2.0 * radius_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_lon = math.radians(lon2 - lon1)
    x = math.sin(d_lon) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(d_lon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def _hours_between(later: datetime, earlier: datetime) -> float:
    return (later.astimezone(timezone.utc) - earlier.astimezone(timezone.utc)).total_seconds() / 3600.0


def _params_float(params: Dict[str, Any], key: str, default: float) -> float:
    try:
        value = params.get(key, default)
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _particle_to_dict(particle: Any) -> Dict[str, Any]:
    if isinstance(particle, dict):
        return particle
    to_dict = getattr(particle, "to_dict", None)
    if callable(to_dict):
        try:
            value = to_dict()
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    result: Dict[str, Any] = {}
    for key in [
        "particle_id",
        "incident_type",
        "source_region",
        "start_time",
        "effect_models",
        "weight",
        "created_from_report_id",
        "observation_time",
    ]:
        if hasattr(particle, key):
            result[key] = getattr(particle, key)
    return result


def _hypothesis_predicted_coverage(
    effect_model: Dict[str, Any],
    *,
    observation_latitude: float,
    observation_longitude: float,
    observation_time_dt: datetime,
    default_cell_km: float = 0.25,
) -> float:
    """Lightweight copy of hypothesis_evaluation.predicted_coverage.

    This is used only as a pre-observation routing signal: if a new report falls
    inside the predicted support of any active source hypothesis, the anomaly
    gate is bypassed and the heavier observation model is run.
    """
    params = effect_model.get("parameters") if isinstance(effect_model.get("parameters"), dict) else {}
    try:
        src_lat = float(params["source_latitude"])
        src_lon = float(params["source_longitude"])
    except (KeyError, TypeError, ValueError):
        return 0.0

    start_dt = _parse_datetime_utc(params.get("start_time"))
    if start_dt is None:
        return 0.0

    dt_hours = _hours_between(observation_time_dt, start_dt)
    if dt_hours < 0:
        return 0.0

    distance_km = _haversine_km(src_lat, src_lon, observation_latitude, observation_longitude)
    cell_km = max(0.05, _params_float(params, "cell_km", default_cell_km))
    model_name = str(effect_model.get("model_name") or "")
    family = str(effect_model.get("model_family") or "")

    if model_name == "field_anisotropic_kernel":
        initial_radius = _params_float(params, "initial_radius_km", 0.5)
        speed = _params_float(params, "spread_speed_kmph", 3.0)
        decay_length = max(0.1, _params_float(params, "decay_length_km", 8.0))
        time_decay = max(0.1, _params_float(params, "time_decay_hours", 6.0))
        peak = max(0.0, min(1.0, _params_float(params, "peak_intensity", 0.9)))
        anisotropy = max(1.0, _params_float(params, "anisotropy_ratio", 1.0))
        direction = params.get("direction_degrees")
        directional_gain = 1.0
        try:
            if direction is not None:
                bearing = _bearing_degrees(src_lat, src_lon, observation_latitude, observation_longitude)
                diff = abs((bearing - float(direction) + 180.0) % 360.0 - 180.0)
                directional_gain = 1.0 + (anisotropy - 1.0) * max(0.0, math.cos(math.radians(diff)))
        except (TypeError, ValueError):
            directional_gain = 1.0
        radius = initial_radius + max(0.0, speed) * dt_hours * directional_gain
        spatial = math.exp(-max(0.0, distance_km - radius) / decay_length)
        temporal = math.exp(-max(0.0, dt_hours) / time_decay)
        return max(0.0, min(1.0, peak * spatial * temporal))

    if model_name == "field_radial_decay" or family == "field":
        initial_radius = _params_float(params, "initial_radius_km", _params_float(params, "radius_km", 0.5))
        speed = _params_float(params, "spread_speed_kmph", 0.75)
        decay_length = max(0.1, _params_float(params, "decay_length_km", 2.0))
        time_decay = max(0.1, _params_float(params, "time_decay_hours", 6.0))
        peak = max(0.0, min(1.0, _params_float(params, "peak_intensity", 0.85)))
        radius = initial_radius + max(0.0, speed) * dt_hours
        spatial = math.exp(-max(0.0, distance_km - radius) / decay_length)
        temporal = math.exp(-max(0.0, dt_hours) / time_decay)
        return max(0.0, min(1.0, peak * spatial * temporal))

    if model_name in {"network_road_diffusion", "network_pedestrian_diffusion"} or family == "network":
        speed = max(0.1, _params_float(params, "diffusion_speed_kmph", 10.0))
        hop_decay = max(0.0, min(1.0, _params_float(params, "hop_decay", 0.65)))
        max_hops = max(1.0, _params_float(params, "max_hops", 8.0))
        time_decay = max(0.1, _params_float(params, "time_decay_hours", 4.0))
        peak = max(0.0, min(1.0, _params_float(params, "peak_intensity", 0.85)))
        support_radius = max(speed * dt_hours, cell_km * max_hops, cell_km)
        if distance_km > support_radius:
            spatial = math.exp(-(distance_km - support_radius) / max(cell_km, 0.1)) * (hop_decay ** max_hops)
        else:
            spatial = hop_decay ** (distance_km / max(cell_km, 0.1))
        temporal = math.exp(-max(0.0, dt_hours) / time_decay)
        return max(0.0, min(1.0, peak * spatial * temporal))

    # local_static_presence or unknown: treat as a localized support region.
    radius = max(0.0, _params_float(params, "radius_km", 0.5))
    peak = max(0.0, min(1.0, _params_float(params, "peak_intensity", 0.8)))
    time_decay = max(0.1, _params_float(params, "time_decay_hours", 6.0))
    spatial = 1.0 if distance_km <= radius else math.exp(-(distance_km - radius) / max(cell_km, 0.1))
    temporal = math.exp(-max(0.0, dt_hours) / time_decay)
    return max(0.0, min(1.0, peak * spatial * temporal))


def hypothesis_context_for_report(
    report: Dict[str, Any],
    *,
    active_hypotheses: Optional[Sequence[Any]],
    min_coverage_for_bypass: float = 0.05,
    max_hypotheses_to_check: int = 100,
    default_cell_km: float = 0.25,
    openai_backend: Optional[Any] = None,
    use_resolved_location: bool = False,
) -> Dict[str, Any]:
    """Return whether a report falls inside any active hypothesis support.

    The result is intentionally diagnostic-friendly because it controls whether
    anomaly preprocessing is allowed to suppress an expensive LLM/VLM call.
    """
    hypotheses = list(active_hypotheses or [])
    if not hypotheses:
        return {
            "enabled": True,
            "matched": False,
            "reason": "no_active_hypotheses",
            "checked_particles": 0,
            "matched_particles": [],
        }

    location = _report_location_tuple(report)
    location_source = "explicit_report_location"
    if location is None and use_resolved_location:
        try:
            resolved_location, _ = resolve_observation_location(report, openai_backend=openai_backend)
            if isinstance(resolved_location, dict):
                report["location"] = resolved_location
                location = _report_location_tuple(report)
                location_source = "resolved_report_location"
        except Exception:
            location = None

    if location is None:
        return {
            "enabled": True,
            "matched": False,
            "reason": "report_has_no_lat_lon_location",
            "checked_particles": 0,
            "matched_particles": [],
        }

    obs_dt = _parse_datetime_utc(report.get("report_date") or report.get("time"))
    if obs_dt is None:
        return {
            "enabled": True,
            "matched": False,
            "reason": "report_has_no_parseable_time",
            "checked_particles": 0,
            "matched_particles": [],
        }

    obs_lat, obs_lon = location
    checked_particles = 0
    checked_effect_models = 0
    matches: List[Dict[str, Any]] = []
    max_coverage = 0.0

    for particle in hypotheses[: max(0, int(max_hypotheses_to_check))]:
        particle_dict = _particle_to_dict(particle)
        checked_particles += 1
        best_for_particle: Optional[Dict[str, Any]] = None
        for effect_model in particle_dict.get("effect_models") or []:
            if not isinstance(effect_model, dict):
                continue
            checked_effect_models += 1
            coverage = _hypothesis_predicted_coverage(
                effect_model,
                observation_latitude=obs_lat,
                observation_longitude=obs_lon,
                observation_time_dt=obs_dt,
                default_cell_km=default_cell_km,
            )
            max_coverage = max(max_coverage, coverage)
            if coverage < float(min_coverage_for_bypass):
                continue
            item = {
                "particle_id": particle_dict.get("particle_id"),
                "incident_type": particle_dict.get("incident_type"),
                "effect": effect_model.get("effect"),
                "coverage": round(float(coverage), 4),
                "weight": round(_safe_float(particle_dict.get("weight"), 0.0), 6),
                "start_time": particle_dict.get("start_time"),
                "source_region": particle_dict.get("source_region"),
            }
            if best_for_particle is None or float(item["coverage"]) > float(best_for_particle["coverage"]):
                best_for_particle = item
        if best_for_particle is not None:
            matches.append(best_for_particle)

    matches.sort(key=lambda item: float(item.get("coverage", 0.0)), reverse=True)
    return {
        "enabled": True,
        "matched": bool(matches),
        "reason": "inside_active_hypothesis_support" if matches else "outside_active_hypothesis_support",
        "location_source": location_source,
        "observation_location": {"latitude": obs_lat, "longitude": obs_lon},
        "observation_time": obs_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "min_coverage_for_bypass": float(min_coverage_for_bypass),
        "max_coverage": round(float(max_coverage), 4),
        "checked_particles": checked_particles,
        "checked_effect_models": checked_effect_models,
        "matched_particles": matches[:5],
    }


def classify_report(
    report: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    model_backend: str = "heuristic",
    openai_backend: Optional[Any] = None,
    anomaly_detector: Optional[Any] = None,
    enable_anomaly_preprocessing: bool = False,
    anomaly_min_score_for_heavy_model: float = 0.25,
    anomaly_min_effect_score: float = 0.30,
    anomaly_min_incident_score: float = 0.30,
    anomaly_skip_low_relevance: bool = True,
    anomaly_merge_candidates: bool = True,
    active_hypotheses: Optional[Sequence[Any]] = None,
    enable_hypothesis_aware_observation: bool = False,
    hypothesis_coverage_threshold: float = 0.05,
    hypothesis_max_particles_to_check: int = 100,
    hypothesis_default_cell_km: float = 0.25,
    hypothesis_use_resolved_location: bool = False,
) -> Tuple[List[ObservationLabel], List[ObservationLabel], str]:
    """Classify one normalized report into sparse effects/incidents.

    Shared annotations are authoritative and bypass local observation models.

    When `enable_anomaly_preprocessing` is true, a persistent
    `MultimodalAnomalyDetector` first scores the report. Low-relevance reports
    can skip the expensive OpenAI/LangChain observation call entirely, while
    relevant reports pass through to the heavier observation model and then have
    anomaly-derived candidates merged back in. If hypothesis-aware observation
    is enabled and the report falls inside an active hypothesis propagation
    support region, the anomaly gate is bypassed so potentially useful updates
    are not filtered out.
    """
    _clear_anomaly_metadata(report)
    report.pop("_hypothesis_context", None)

    heavy_backend = model_backend in {"openai", "langchain"}
    force_heavy_due_to_hypothesis = False
    if enable_hypothesis_aware_observation:
        context = hypothesis_context_for_report(
            report,
            active_hypotheses=active_hypotheses,
            min_coverage_for_bypass=hypothesis_coverage_threshold,
            max_hypotheses_to_check=hypothesis_max_particles_to_check,
            default_cell_km=hypothesis_default_cell_km,
            openai_backend=openai_backend,
            use_resolved_location=hypothesis_use_resolved_location,
        )
        report["_hypothesis_context"] = context
        force_heavy_due_to_hypothesis = bool(context.get("matched")) and heavy_backend

    shared_annotations = None
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    data = report.get("data") if isinstance(report.get("data"), dict) else {}
    candidate_annotations = metadata.get("annotations") or data.get("annotations")
    if isinstance(candidate_annotations, dict):
        shared_annotations = candidate_annotations

    if shared_annotations is not None:
        enrichment = shared_annotations.get("enrichment")
        status = enrichment.get("status") if isinstance(enrichment, dict) else None
        if status in {"completed", "skipped_by_anomaly"}:
            if status == "skipped_by_anomaly" and force_heavy_due_to_hypothesis:
                common_observation = report.get("_common_observation")
                if common_observation is None:
                    raise ValueError(
                        "hypothesis-aware forced enrichment requires the original common observation"
                    )
                client = report.get("_shared_enrichment_client")
                if client is None:
                    from processing.enrichment import EnrichmentClient
                    client = EnrichmentClient("http://127.0.0.1:8770")
                enriched = client.enrich(common_observation, force=True)
                shared_annotations = enriched.value.get("annotations") or {}
                report["_common_observation"] = enriched
                data["annotations"] = shared_annotations
                metadata["annotations"] = shared_annotations
                status = (shared_annotations.get("enrichment") or {}).get("status")

            payload = {
                "observed_effects": shared_annotations.get("effects") or [],
                "possible_incidents": shared_annotations.get("incidents") or [],
            }
            effects, incidents = validate_model_payload(
                payload,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )
            report["_anomaly_preprocessing"] = {
                "enabled": True,
                "status": "shared",
                "decision": (
                    "forced_shared_enrichment_due_to_active_hypothesis"
                    if force_heavy_due_to_hypothesis else "reused_shared_enrichment"
                ),
                "shared_enrichment_status": status,
                "anomaly": shared_annotations.get("anomaly") or {},
            }
            incidents = augment_incidents_from_effects(
                effects, incidents, allowed_incidents=allowed_incidents,
            )
            return effects, incidents, "shared_enrichment"

    anomaly_effects: List[ObservationLabel] = []
    anomaly_incidents: List[ObservationLabel] = []
    anomaly_summary: Optional[Dict[str, Any]] = None

    if enable_anomaly_preprocessing and force_heavy_due_to_hypothesis:
        context = report.get("_hypothesis_context") if isinstance(report.get("_hypothesis_context"), dict) else {}
        report["_anomaly_preprocessing"] = {
            "enabled": True,
            "status": "bypassed",
            "mode": "hypothesis_aware_pre_filter_then_merge",
            "decision": "bypassed_anomaly_filter_due_to_active_hypothesis",
            "reason": context.get("reason", "inside_active_hypothesis_support"),
            "max_hypothesis_coverage": context.get("max_coverage"),
            "matched_particles": context.get("matched_particles", []),
        }

    if enable_anomaly_preprocessing and not force_heavy_due_to_hypothesis:
        if anomaly_detector is None:
            raise ValueError(
                "anomaly_detector must be provided when enable_anomaly_preprocessing=True"
            )
        try:
            anomaly_result = anomaly_detector.detect_report(report)
            anomaly_payload = anomaly_result.to_observation_model_payload(
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
                min_effect_score=anomaly_min_effect_score,
                min_incident_score=anomaly_min_incident_score,
            )
            anomaly_effects, anomaly_incidents = validate_model_payload(
                anomaly_payload,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )
            anomaly_summary = _summarize_anomaly_payload(anomaly_payload)
            anomaly_score = _safe_float(anomaly_summary.get("score"), 0.0)
            has_candidates = bool(anomaly_effects or anomaly_incidents)
            passes_gate = has_candidates or anomaly_score >= anomaly_min_score_for_heavy_model

            report["_anomaly_preprocessing"] = {
                "enabled": True,
                "status": "ok",
                "mode": "pre_filter_then_merge",
                "score": round(anomaly_score, 4),
                "min_score_for_heavy_model": anomaly_min_score_for_heavy_model,
                "min_effect_score": anomaly_min_effect_score,
                "min_incident_score": anomaly_min_incident_score,
                "effect_candidates": len(anomaly_effects),
                "incident_candidates": len(anomaly_incidents),
                "diagnostics": anomaly_summary.get("diagnostics", {}),
                "decision": "passed_to_observation_model" if passes_gate else "candidate_low_relevance",
            }

            if heavy_backend and anomaly_skip_low_relevance and not passes_gate:
                report["_anomaly_preprocessing"]["decision"] = "skipped_heavy_observation_model"
                # Keep any weak anomaly candidates that survived the configured
                # payload thresholds; usually this will be empty.
                anomaly_incidents = augment_incidents_from_effects(
                    anomaly_effects,
                    anomaly_incidents,
                    allowed_incidents=allowed_incidents,
                )
                return anomaly_effects, anomaly_incidents, f"{model_backend}:skipped_by_anomaly_filter"
        except Exception as exc:
            # The anomaly layer should reduce latency/cost, not make the pipeline
            # brittle. If it fails, fall back to the configured observation model.
            report["_anomaly_preprocessing"] = {
                "enabled": True,
                "status": "error",
                "error": str(exc),
                "decision": "fallback_to_observation_model",
            }

    if model_backend == "heuristic":
        effects, incidents = heuristic_observation_model(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
        )
        used = "heuristic"

    elif model_backend == "openai":
        if openai_backend is None:
            raise ValueError("openai_backend must be provided when model_backend='openai'")
        if is_image_report(report):
            raw_payload = openai_backend.classify_image_report(
                report,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )
            used = f"openai:{openai_backend.vision_model}"
        else:
            raw_payload = openai_backend.classify_text_report(
                report,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )
            used = f"openai:{openai_backend.text_model}"
        effects, incidents = validate_model_payload(
            raw_payload,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
        )

    elif model_backend == "langchain":
        if openai_backend is None:
            raise ValueError("openai_backend must be provided when model_backend='langchain'")
        if is_image_report(report):
            raw_payload = openai_backend.classify_image_report(
                report,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )
        else:
            raw_payload = openai_backend.classify_text_report(
                report,
                allowed_effects=allowed_effects,
                allowed_incidents=allowed_incidents,
            )
        effects, incidents = validate_model_payload(
            raw_payload,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
        )
        used = f"langchain:{getattr(openai_backend, 'model_name', 'unknown')}"

    else:
        raise ValueError(f"Unsupported model_backend: {model_backend}")

    if enable_anomaly_preprocessing and anomaly_merge_candidates:
        effects = dedupe_keep_highest(list(effects) + anomaly_effects)
        incidents = dedupe_keep_highest(list(incidents) + anomaly_incidents)
        if "_anomaly_preprocessing" in report and isinstance(report["_anomaly_preprocessing"], dict):
            report["_anomaly_preprocessing"]["merged_into_observation_output"] = True

    incidents = augment_incidents_from_effects(
        effects,
        incidents,
        allowed_incidents=allowed_incidents,
    )
    return effects, incidents, used


def make_observation_model_output(
    report: Dict[str, Any],
    effects: Sequence[ObservationLabel],
    incidents: Sequence[ObservationLabel],
    *,
    model_name: str,
    openai_backend: Optional[Any] = None,
) -> Dict[str, Any]:
    """Create final per-report observation-model structure.

    If a Twitter/citizen/news-style text report lacks lat/lon, this attempts to
    extract a named region from the report text and geocode it through GeoManager.
    The output location is then the centroid of that region, so downstream
    hypothesis proposal does not skip the observation for having no coordinates.
    """
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    data = report.get("data") if isinstance(report.get("data"), dict) else {}
    annotations = metadata.get("annotations") or data.get("annotations")
    if isinstance(annotations, dict) and isinstance(annotations.get("enrichment"), dict):
        annotated_location = annotations.get("location")
        report_location = report.get("location") if isinstance(report.get("location"), dict) else {}
        resolved_location = dict(report_location)
        if isinstance(annotated_location, dict):
            resolved_location.update({
                key: value for key, value in annotated_location.items()
                if value is not None
            })
        # Text-only geocoding annotations must not erase coordinates supplied
        # by the collector.
        resolved_location.setdefault("latitude", report_location.get("latitude"))
        resolved_location.setdefault("longitude", report_location.get("longitude"))
        location_inference = None
    else:
        resolved_location, location_inference = resolve_observation_location(
            report,
            openai_backend=openai_backend,
        )
    output = {
        "report_id": report.get("report_id"),
        "report_date": report.get("report_date"),
        "sensor_id": report.get("sensor_id"),
        "sensor_name": report.get("sensor_name"),
        "sensor_type": report.get("sensor_type"),
        "location": resolved_location or report.get("location"),
        "observed_effects": [effect.to_dict() for effect in effects],
        "possible_incidents": [incident.to_dict() for incident in incidents],
        "model": {
            "name": model_name,
            "level_to_score": LEVEL_TO_SCORE,
            "sparse_output": True,
        },
    }
    if isinstance(annotations, dict) and isinstance(annotations.get("enrichment"), dict):
        output["annotations"] = copy.deepcopy(annotations)
    provenance = observation_output_provenance(report)
    if provenance:
        output["provenance"] = provenance

    diagnostic = image_heuristic_diagnostic(report, model_name, effects, incidents)
    if diagnostic is not None:
        output["model"]["diagnostic"] = diagnostic
    anomaly_preprocessing = report.get("_anomaly_preprocessing")
    if isinstance(anomaly_preprocessing, dict):
        output["model"]["anomaly_preprocessing"] = anomaly_preprocessing
    hypothesis_context = report.get("_hypothesis_context")
    if isinstance(hypothesis_context, dict):
        output["model"]["hypothesis_context"] = hypothesis_context
    if location_inference is not None:
        output["location_inference"] = location_inference
    return output


def iter_observation_model_outputs(
    reports: Iterable[Dict[str, Any]],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    model_backend: str = "heuristic",
    openai_backend: Optional[OpenAICompatibleBackend] = None,
    anomaly_detector: Optional[Any] = None,
    enable_anomaly_preprocessing: bool = False,
    anomaly_min_score_for_heavy_model: float = 0.25,
    anomaly_min_effect_score: float = 0.30,
    anomaly_min_incident_score: float = 0.30,
    anomaly_skip_low_relevance: bool = True,
    anomaly_merge_candidates: bool = True,
    active_hypotheses: Optional[Sequence[Any]] = None,
    enable_hypothesis_aware_observation: bool = False,
    hypothesis_coverage_threshold: float = 0.05,
    hypothesis_max_particles_to_check: int = 100,
    hypothesis_default_cell_km: float = 0.25,
    hypothesis_use_resolved_location: bool = False,
) -> Iterator[Dict[str, Any]]:
    for report in reports:
        effects, incidents, used_model_name = classify_report(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            model_backend=model_backend,
            openai_backend=openai_backend,
            anomaly_detector=anomaly_detector,
            enable_anomaly_preprocessing=enable_anomaly_preprocessing,
            anomaly_min_score_for_heavy_model=anomaly_min_score_for_heavy_model,
            anomaly_min_effect_score=anomaly_min_effect_score,
            anomaly_min_incident_score=anomaly_min_incident_score,
            anomaly_skip_low_relevance=anomaly_skip_low_relevance,
            anomaly_merge_candidates=anomaly_merge_candidates,
            active_hypotheses=active_hypotheses,
            enable_hypothesis_aware_observation=enable_hypothesis_aware_observation,
            hypothesis_coverage_threshold=hypothesis_coverage_threshold,
            hypothesis_max_particles_to_check=hypothesis_max_particles_to_check,
            hypothesis_default_cell_km=hypothesis_default_cell_km,
            hypothesis_use_resolved_location=hypothesis_use_resolved_location,
        )
        yield make_observation_model_output(
            report,
            effects,
            incidents,
            model_name=used_model_name,
            openai_backend=openai_backend,
        )


def load_reports_from_parser_or_file(
    *,
    use_parser: bool,
    reports_jsonl_path: str | Path,
    input_folder: str | Path,
    observations_filename: str,
    assume_same_depth: bool,
) -> Iterable[Dict[str, Any]]:
    """Either consume saved report JSONL or call the parser directly."""
    if not use_parser:
        return iter_jsonl(reports_jsonl_path)

    # Import lazily so this file can also be used with precomputed report JSONL.
    parser_module_path = Path(__file__).resolve().parent
    if str(parser_module_path) not in sys.path:
        sys.path.insert(0, str(parser_module_path))

    from observation_report_parser_folder import iter_reports  # type: ignore

    return iter_reports(
        input_folder,
        observations_filename=observations_filename,
        assume_same_depth=assume_same_depth,
    )


def main() -> int:
    # ---------------------------------------------------------------------
    # Development settings: edit these values directly instead of using CLI.
    # ---------------------------------------------------------------------

    SCRIPT_DIR = Path(__file__).resolve().parent

    # Option A: read already-normalized reports from a JSONL file.
    USE_PARSER_DIRECTLY = False
    REPORTS_JSONL_PATH = Path("simulator/generated/test_folder/reports.jsonl")

    # Option B: call observation_report_parser_folder.iter_reports directly.
    INPUT_FOLDER = Path("simulator/generated/test_folder")
    OBSERVATIONS_FILENAME = "observations.txt"
    ASSUME_DATA_FILES_ARE_SAME_DEPTH = True

    # Vocabularies.
    EFFECTS_PATH = SCRIPT_DIR / "observation_effects.txt"
    INCIDENTS_PATH = SCRIPT_DIR / "filtered_incidents.txt"

    # Output.
    OUTPUT_PATH = Path("simulator/generated/test_folder/observation_model_outputs.jsonl")
    PRINT_OUTPUTS = True

    # Model backend: "heuristic" for local testing, "openai" for LLM/VLM calls.
    MODEL_BACKEND = "heuristic"
    OPENAI_TEXT_MODEL = "gpt-5-mini"
    OPENAI_VISION_MODEL = "gpt-5-mini"
    OPENAI_TEMPERATURE = None

    allowed_effects = load_vocabulary(EFFECTS_PATH)
    allowed_incidents = load_vocabulary(INCIDENTS_PATH)

    openai_backend: Optional[OpenAICompatibleBackend] = None
    if MODEL_BACKEND == "openai":
        openai_backend = OpenAICompatibleBackend(
            text_model=OPENAI_TEXT_MODEL,
            vision_model=OPENAI_VISION_MODEL,
            temperature=OPENAI_TEMPERATURE,
        )

    reports = load_reports_from_parser_or_file(
        use_parser=USE_PARSER_DIRECTLY,
        reports_jsonl_path=REPORTS_JSONL_PATH,
        input_folder=INPUT_FOLDER,
        observations_filename=OBSERVATIONS_FILENAME,
        assume_same_depth=ASSUME_DATA_FILES_ARE_SAME_DEPTH,
    )

    outputs = iter_observation_model_outputs(
        reports,
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        model_backend=MODEL_BACKEND,
        openai_backend=openai_backend,
    )

    if PRINT_OUTPUTS:
        # Materialize once so we can both print and write.
        rows = list(outputs)
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
        count = write_jsonl(OUTPUT_PATH, rows)
    else:
        count = write_jsonl(OUTPUT_PATH, outputs)

    print(f"\nWrote {count} observation-model outputs to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
