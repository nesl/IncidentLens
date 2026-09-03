"""IncidentLens's internal report shape and shared-observation adapter."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Any, Dict, Mapping

from urban_observation_model import Observation, SCHEMA_VERSION
from utilities.util import get_config


REQUIRED_FIELDS = ("report_id", "report_date", "sensor_id", "sensor_type", "location", "data")
INTERNAL_REPORT_VERSION = "1.0"


class ReportValidationError(ValueError):
    pass


def _valid_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def validate_report(report: Mapping[str, Any]) -> None:
    if not isinstance(report, Mapping):
        raise ReportValidationError("report must be a JSON object")
    missing = [name for name in REQUIRED_FIELDS if report.get(name) is None]
    if missing:
        raise ReportValidationError("report is missing: " + ", ".join(missing))
    if not str(report["report_id"]).strip():
        raise ReportValidationError("report_id must be non-empty")
    if not str(report["sensor_id"]).strip() or not str(report["sensor_type"]).strip():
        raise ReportValidationError("sensor_id and sensor_type must be non-empty")
    if not _valid_timestamp(report["report_date"]):
        raise ReportValidationError("report_date must be an ISO-8601 timestamp")
    location = report["location"]
    if not isinstance(location, Mapping):
        raise ReportValidationError("location must be an object")
    for name, low, high in (("latitude", -90, 90), ("longitude", -180, 180)):
        value = location.get(name)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ReportValidationError(f"location.{name} must be numeric or null") from exc
        if not low <= number <= high:
            raise ReportValidationError(f"location.{name} is outside [{low}, {high}]")
    if not isinstance(report["data"], Mapping):
        raise ReportValidationError("data must be an object")


def normalize_report(report: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = deepcopy(dict(report))
    normalized.setdefault("schema_version", INTERNAL_REPORT_VERSION)
    validate_report(normalized)
    return normalized


def to_report(observation: Observation, *, enrichment_client: Any = None) -> dict:
    """Mechanically map an authoritative shared observation for the detector."""
    value = observation.value
    annotations = value.get("annotations") or {}
    enrichment = annotations.get("enrichment") or {}
    if enrichment.get("status") not in {"completed", "skipped_by_anomaly"}:
        raise ReportValidationError(
            f"observation {observation.id} has no authoritative shared enrichment"
        )
    annotated_location = annotations.get("location")
    annotated_location = annotated_location if isinstance(annotated_location, dict) else {}
    data = dict(value["data"])
    data["annotations"] = dict(annotations)
    if observation.files:
        data["inline_files"] = [
            {"name": item.name, "media_type": item.media_type, "size": item.size,
             "sha256": item.sha256, "content": item.content}
            for item in observation.files
        ]
    report = normalize_report({
        "report_id": value["id"],
        "report_date": value["time"],
        "sensor_id": value["sensor"],
        "sensor_name": value["sensor"],
        "sensor_type": value["source"],
        "location": {
            "latitude": annotated_location.get("latitude", value.get("latitude")),
            "longitude": annotated_location.get("longitude", value.get("longitude")),
        },
        "data": data,
        "metadata": {
            "common_schema_version": value["schema_version"],
            "raw": value.get("raw", {}),
            "annotations": dict(annotations),
        },
    })
    # Private in-process context required by the active-hypothesis force path.
    report["_common_observation"] = observation
    if enrichment_client is not None:
        report["_shared_enrichment_client"] = enrichment_client
    return report


def normalize_input_report(value: Mapping[str, Any]) -> dict:
    """Validate and adapt the shared external observation model."""
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ReportValidationError(
            f"expected schema_version {SCHEMA_VERSION!r}; got {value.get('schema_version')!r}"
        )
    from processing.enrichment import EnrichmentClient

    processing = get_config().get("processing", {})
    client = EnrichmentClient(processing.get("enrichment_url", "http://127.0.0.1:8770"))
    return to_report(Observation.from_dict(dict(value)), enrichment_client=client)
