#!/usr/bin/env python3
"""Full streaming pipeline: emitter -> observation model -> hypotheses.

Run this file first. Then run `synthetic_emitter.py` with SEND_TO_SOCKET=True.

Data flow
---------

    synthetic_emitter.py
        -> one normalized REPORT over TCP as newline-delimited JSON
        -> full_pipeline.py
        -> observation_model.py
        -> observation_model output
        -> hypothesis_evaluation.py updates existing particles
        -> hypothesis_proposal.py proposes new particles
        -> active particles are saved and visualized on the grid server

The TCP protocol supports backpressure. After each REPORT, this process sends an
ACK only after the observation model, hypothesis evaluation, proposal, pruning,
and map update have all finished.

For easier development, edit settings directly inside `main()`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import shutil
import socket
import sqlite3
import sys
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from utilities.util import get_config as get_config_util  # type: ignore
from observation_contract import normalize_report


try:  # package execution: python -m detection.full_pipeline
    from detection.observation_model import (  # type: ignore
        LEVEL_TO_SCORE,
        EFFECT_IMPLIED_INCIDENT_PRIORS,
        OpenAICompatibleBackend,
        ObservationModelCache,
        classify_report,
        extract_json_object,
        image_to_data_url,
        is_image_report,
        load_vocabulary,
        make_observation_model_output,
        observation_model_prompt,
        location_extraction_prompt,
    )
    try:
        from detection.observation_model import SCORE_TO_LEVEL_THRESHOLDS  # type: ignore
    except Exception:
        from detection.observation_model import SCORE_TO_LEVEL as SCORE_TO_LEVEL_THRESHOLDS  # type: ignore
except Exception:  # script/local execution
    from observation_model import (  # type: ignore
        LEVEL_TO_SCORE,
        EFFECT_IMPLIED_INCIDENT_PRIORS,
        OpenAICompatibleBackend,
        ObservationModelCache,
        classify_report,
        extract_json_object,
        image_to_data_url,
        is_image_report,
        load_vocabulary,
        make_observation_model_output,
        observation_model_prompt,
        location_extraction_prompt,
    )
    try:
        from observation_model import SCORE_TO_LEVEL_THRESHOLDS  # type: ignore
    except Exception:
        from observation_model import SCORE_TO_LEVEL as SCORE_TO_LEVEL_THRESHOLDS  # type: ignore

try:
    from detection.anomaly_detection import MultimodalAnomalyDetector  # type: ignore
except Exception:
    from anomaly_detection import MultimodalAnomalyDetector  # type: ignore


try:
    from detection.hypothesis_proposal import (  # type: ignore
        DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES,
        HypothesisManager,
        append_jsonl,
        is_support_only_proposal_source,
        load_grid_config_from_server_or_file,
    )
except Exception:
    from hypothesis_proposal import (  # type: ignore
        DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES,
        HypothesisManager,
        append_jsonl,
        is_support_only_proposal_source,
        load_grid_config_from_server_or_file,
    )

try:
    from detection.hypothesis_evaluation import (  # type: ignore
        HypothesisEvaluator,
        write_evaluation_summary_jsonl,
    )
except Exception:
    from hypothesis_evaluation import (  # type: ignore
        HypothesisEvaluator,
        write_evaluation_summary_jsonl,
    )

try:
    from detection.incident_clustering import (  # type: ignore
        IncidentClusterTracker,
        highlight_candidate_incidents,
    )
except Exception:
    from incident_clustering import (  # type: ignore
        IncidentClusterTracker,
        highlight_candidate_incidents,
    )

try:
    from detection.incident_prediction import (  # type: ignore
        IncidentPredictionTracker,
        append_jsonl as append_prediction_jsonl,
        highlight_incident_predictions,
    )
except Exception:
    from incident_prediction import (  # type: ignore
        IncidentPredictionTracker,
        append_jsonl as append_prediction_jsonl,
        highlight_incident_predictions,
    )

try:
    from detection.incident_composition import (  # type: ignore
        IncidentCompositionTracker,
        append_jsonl as append_composition_jsonl,
        highlight_incident_compositions,
    )
except Exception:
    from incident_composition import (  # type: ignore
        IncidentCompositionTracker,
        append_jsonl as append_composition_jsonl,
        highlight_incident_compositions,
    )

try:
    from detection.baselines import (  # type: ignore
        OBSERVATION_BASELINE_NAMES,
        baseline_observation_transform,
        create_baseline_tracker,
    )
except Exception:
    try:
        from baselines import (  # type: ignore
            OBSERVATION_BASELINE_NAMES,
            baseline_observation_transform,
            create_baseline_tracker,
        )
    except Exception:
        OBSERVATION_BASELINE_NAMES = set()  # type: ignore
        baseline_observation_transform = None  # type: ignore
        create_baseline_tracker = None  # type: ignore

# Optional sidecar registry for the added background-aware observation-stream
# baselines.  This lets full_pipeline.py run satscan_background and
# hawkes_event_detector even before detection/baselines/__init__.py has been
# updated to include them in create_baseline_tracker.
try:
    from detection.baselines.baseline_registry import (  # type: ignore
        BASELINE_REGISTRY as BACKGROUND_BASELINE_REGISTRY,
        make_baseline as make_background_baseline_tracker,
    )
except Exception:
    try:
        from baselines.baseline_registry import (  # type: ignore
            BASELINE_REGISTRY as BACKGROUND_BASELINE_REGISTRY,
            make_baseline as make_background_baseline_tracker,
        )
    except Exception:
        BACKGROUND_BASELINE_REGISTRY = {}  # type: ignore
        make_background_baseline_tracker = None  # type: ignore


def create_observation_stream_baseline_tracker(name: str, config: Optional[Dict[str, Any]] = None) -> Any:
    """Instantiate an observation-stream baseline from either available registry."""
    baseline_config = dict(config or {})

    if create_baseline_tracker is not None:
        try:
            return create_baseline_tracker(name, baseline_config)
        except ValueError:
            if name not in set(BACKGROUND_BASELINE_REGISTRY or {}):
                raise

    if make_background_baseline_tracker is not None and name in set(BACKGROUND_BASELINE_REGISTRY or {}):
        return make_background_baseline_tracker(name, **baseline_config)

    known = set(OBSERVATION_BASELINE_NAMES or set()) | set(BACKGROUND_BASELINE_REGISTRY or {})
    if create_baseline_tracker is None and make_background_baseline_tracker is None:
        raise RuntimeError(
            "Baseline modules are unavailable. Copy the baselines/ package next to "
            "full_pipeline.py or into detection/baselines/."
        )
    raise ValueError(f"Unknown observation-stream baseline: {name}. Known baselines: {sorted(known)}")


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _add_timing(timings: Dict[str, float], name: str, start_time: float) -> None:
    """Accumulate elapsed seconds for a named pipeline stage."""
    timings[name] = float(timings.get(name, 0.0)) + (time.perf_counter() - start_time)


def _ms(value: Any) -> float:
    try:
        return round(float(value) * 1000.0, 2)
    except (TypeError, ValueError):
        return 0.0


def compact_timing_summary(timings: Optional[Dict[str, Any]]) -> str:
    """Human-readable one-line timing summary for stderr logs."""
    if not isinstance(timings, dict) or not timings:
        return "timing=unavailable"
    ordered_keys = [
        "total_process_one_report",
        "observation_cache_lookup",
        "observation_model_classify",
        "observation_cache_write",
        "hypothesis_evaluation",
        "hypothesis_proposal_birth",
        "hypothesis_lazy_negative_retrieval",
        "hypothesis_retrospective_scoring",
        "hypothesis_prune_maintain",
        "incident_clustering_update",
        "incident_prediction_update",
        "incident_composition_update",
        "visualization_total",
    ]
    parts = []
    for key in ordered_keys:
        if key in timings:
            short = {
                "total_process_one_report": "total",
                "observation_cache_lookup": "cache",
                "observation_model_classify": "obs",
                "observation_cache_write": "cache_write",
                "hypothesis_evaluation": "eval",
                "hypothesis_proposal_birth": "birth",
                "hypothesis_lazy_negative_retrieval": "lazy_neg",
                "hypothesis_retrospective_scoring": "retro",
                "hypothesis_prune_maintain": "prune",
                "incident_clustering_update": "cluster",
                "incident_prediction_update": "predict",
                "incident_composition_update": "compose",
                "visualization_total": "viz",
            }.get(key, key)
            parts.append(f"{short}={_ms(timings.get(key))}ms")
    remaining = [
        (key, float(value))
        for key, value in timings.items()
        if key not in ordered_keys and isinstance(value, (int, float))
    ]
    remaining.sort(key=lambda item: item[1], reverse=True)
    for key, value in remaining[:3]:
        parts.append(f"{key}={_ms(value)}ms")
    return "timing: " + ", ".join(parts)





def safe_visualization_call(stage_name: str, fn: Any, *args: Any, **kwargs: Any) -> Tuple[Optional[Any], Optional[Exception]]:
    """Run a visualization call without letting map/server failures abort detection.

    The grid server is a debugging/display side channel.  During long batch
    experiments it can be slower than the detector or temporarily overloaded;
    those failures should be logged but should not cause a non-ok ACK to the
    emitter or invalidate the experiment.
    """
    try:
        return fn(*args, **kwargs), None
    except Exception as exc:
        log(f"WARNING: visualization stage {stage_name} failed; continuing without map update: {exc}")
        return None, exc


def grid_server_display_overlays_enabled(grid_server: Optional[Any]) -> bool:
    """Return whether the grid server wants dynamic display overlays.

    The visualization server can be run with display overlays disabled while
    still serving map priors/static context layers through /grid/get_cells.
    In that mode the pipeline must keep the grid_server object for source-prior
    behavior, but should not spend time sending dynamic drawing requests.
    """
    if grid_server is None or not hasattr(grid_server, "get_config"):
        return True
    try:
        config = grid_server.get_config()
    except Exception as exc:
        log(
            "WARNING: could not query grid server display_overlays_enabled flag; "
            f"assuming overlays are enabled. error={exc}"
        )
        return True
    if not isinstance(config, dict):
        return True
    return bool(config.get("display_overlays_enabled", True))


def display_grid_server_for_overlays(
    grid_server: Optional[Any],
    *,
    display_overlays_enabled: bool,
) -> Optional[Any]:
    """Return grid_server only when dynamic overlay calls should be emitted."""
    return grid_server if (grid_server is not None and display_overlays_enabled) else None

def parse_observation_datetime(value: Any) -> Optional[datetime]:
    """Parse a report timestamp and normalize it to UTC for cadence checks."""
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
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)




def observation_output_is_real_data(output: Dict[str, Any]) -> bool:
    provenance = output.get("provenance") if isinstance(output.get("provenance"), dict) else {}
    report_id = str(output.get("report_id") or "")
    return bool(
        provenance.get("real_data") is True
        or str(provenance.get("real_data") or "").lower() == "true"
        or provenance.get("source_file") is not None
        or report_id.startswith("real_")
    )


def observation_output_is_clean_negative(output: Dict[str, Any]) -> bool:
    """Return True when a cached observation output is an explicit no-detection."""
    if not isinstance(output, dict):
        return False
    return not (output.get("observed_effects") or []) and not (output.get("possible_incidents") or [])


def observation_output_date_str(output: Dict[str, Any]) -> Optional[str]:
    provenance = output.get("provenance") if isinstance(output.get("provenance"), dict) else {}
    for value in [provenance.get("date_str"), output.get("date_str"), output.get("report_date")]:
        if value:
            digits = re.sub(r"[^0-9]", "", str(value))
            if len(digits) >= 8 and digits[:4].startswith("20"):
                return digits[:8]
    dt = parse_observation_datetime(output.get("report_date"))
    return dt.strftime("%Y%m%d") if dt is not None else None


class LazyNegativeObservationCacheRetriever:
    """Retrieve a bounded set of cached negative real-data observations.

    Real-data positive-only replay skips semantically empty reports in the online
    socket stream.  IncidentLens still needs some normal/negative evidence for
    propagation scoring, so this helper lazily pulls clean negatives from the
    observation cache only when new particles are born.

    The heavy relevance filtering is performed by HypothesisEvaluator using the
    particle propagation models.  This class just loads negative cache records in
    the current lookback time window and keeps an LRU cache of source/date files.
    """

    def __init__(
        self,
        cache_root: str | Path,
        *,
        sources: Optional[Sequence[str]] = None,
        max_cached_source_dates: int = 12,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.sources = [str(x) for x in sources] if sources else None
        self.max_cached_source_dates = max(1, int(max_cached_source_dates))
        self._cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._lru: List[Tuple[str, str]] = []

    def _source_names(self) -> List[str]:
        if self.sources:
            return list(self.sources)
        if not self.cache_root.exists():
            return []
        try:
            return sorted([p.name for p in self.cache_root.iterdir() if p.is_dir()])
        except Exception:
            return []

    def _touch(self, key: Tuple[str, str]) -> None:
        if key in self._lru:
            self._lru.remove(key)
        self._lru.append(key)
        while len(self._lru) > self.max_cached_source_dates:
            old = self._lru.pop(0)
            self._cache.pop(old, None)

    @staticmethod
    def _output_from_cache_record(record: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(record, dict):
            return None
        if isinstance(record.get("observation_output"), dict):
            return record.get("observation_output")
        # observation_model_outputs.jsonl stores the clean output object directly.
        if "report_id" in record and "observed_effects" in record and "possible_incidents" in record:
            return record
        return None

    def _load_outputs_from_jsonl(self, path: Path) -> Optional[List[Dict[str, Any]]]:
        if not path.exists():
            return None
        outputs_by_id: Dict[str, Dict[str, Any]] = {}
        outputs_without_id: List[Dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8", errors="replace") as infile:
                for line in infile:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    output = self._output_from_cache_record(record)
                    if not isinstance(output, dict) or not observation_output_is_clean_negative(output):
                        continue
                    if parse_observation_datetime(output.get("report_date")) is None:
                        continue
                    if not isinstance(output.get("location"), dict):
                        continue
                    report_id = str(output.get("report_id") or "")
                    if report_id:
                        outputs_by_id[report_id] = output
                    else:
                        outputs_without_id.append(output)
            return list(outputs_by_id.values()) + outputs_without_id
        except Exception as exc:
            log(f"WARNING: lazy negative retriever could not read {path}: {exc}")
            return None

    def _load_outputs_from_json_records(self, folder: Path) -> List[Dict[str, Any]]:
        outputs: List[Dict[str, Any]] = []
        if not folder.exists():
            return outputs
        try:
            paths = sorted(p for p in folder.glob("*.json") if p.is_file())
        except Exception:
            return outputs
        for path in paths:
            try:
                with path.open("r", encoding="utf-8", errors="replace") as infile:
                    record = json.load(infile)
                output = self._output_from_cache_record(record)
                if not isinstance(output, dict) or not observation_output_is_clean_negative(output):
                    continue
                if parse_observation_datetime(output.get("report_date")) is None:
                    continue
                if not isinstance(output.get("location"), dict):
                    continue
                outputs.append(output)
            except Exception:
                continue
        return outputs

    def _load_source_date(self, source: str, date_str: str) -> List[Dict[str, Any]]:
        key = (str(source), str(date_str))
        if key in self._cache:
            self._touch(key)
            return self._cache[key]

        folder = self.cache_root / str(source) / str(date_str)
        outputs = self._load_outputs_from_jsonl(folder / "observation_model_outputs.jsonl")
        if outputs is None:
            outputs = self._load_outputs_from_json_records(folder)

        outputs.sort(key=lambda item: parse_observation_datetime(item.get("report_date")) or datetime.max.replace(tzinfo=timezone.utc))
        self._cache[key] = outputs
        self._touch(key)
        return outputs

    @staticmethod
    def _date_strings_for_window(current_dt: datetime, lookback_hours: float) -> List[str]:
        start_dt = current_dt - timedelta(hours=max(0.0, float(lookback_hours)))
        dates: List[str] = []
        cursor = start_dt.date()
        end_date = current_dt.date()
        while cursor <= end_date:
            dates.append(cursor.strftime("%Y%m%d"))
            cursor = cursor + timedelta(days=1)
        return dates

    def retrieve_candidates(
        self,
        *,
        current_observation: Dict[str, Any],
        lookback_hours: float,
        max_candidates: int = 20000,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        current_dt = parse_observation_datetime(current_observation.get("report_date"))
        if current_dt is None:
            return [], {"enabled": True, "candidate_observations": 0, "reason": "current_observation_missing_time"}
        cutoff_dt = current_dt - timedelta(hours=max(0.0, float(lookback_hours)))
        source_names = self._source_names()
        date_strings = self._date_strings_for_window(current_dt, lookback_hours)

        candidates: List[Dict[str, Any]] = []
        loaded_counts: Dict[str, int] = {}
        for date_str in date_strings:
            for source in source_names:
                outputs = self._load_source_date(source, date_str)
                loaded_counts[f"{source}/{date_str}"] = len(outputs)
                for output in outputs:
                    obs_dt = parse_observation_datetime(output.get("report_date"))
                    if obs_dt is None or obs_dt < cutoff_dt or obs_dt > current_dt:
                        continue
                    candidates.append(output)

        # If a huge cache window is requested, cap deterministically by recency.
        # Relevance/coverage selection happens later in HypothesisEvaluator.
        candidates.sort(key=lambda item: parse_observation_datetime(item.get("report_date")) or current_dt)
        if max_candidates and len(candidates) > int(max_candidates):
            candidates = candidates[-int(max_candidates):]

        return candidates, {
            "enabled": True,
            "cache_root": str(self.cache_root),
            "sources": source_names,
            "dates": date_strings,
            "loaded_negative_counts": loaded_counts,
            "candidate_observations": len(candidates),
            "lookback_hours": float(lookback_hours),
            "max_candidates": int(max_candidates),
        }


def cache_hit_from_status(status: Any) -> str:
    """Return compact cache status for logs."""
    text = str(status or "none")
    return "hit" if text.startswith("hit") else "miss"


def stage_run_label(stage_info: Any) -> str:
    """Return run/skip/disabled label for a stage summary dictionary."""
    if not isinstance(stage_info, dict):
        return "unknown"
    if not stage_info.get("enabled", False):
        return "disabled"
    if stage_info.get("ran", False):
        return "run"
    reason = stage_info.get("skipped_reason")
    return f"skip:{reason}" if reason else "skip"


def _stable_unit_float(*parts: Any) -> float:
    payload = json.dumps([str(part) for part in parts], ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(16 ** 16)


def _score_to_level(score: float) -> str:
    try:
        value = float(score)
    except Exception:
        value = 0.2
    if value >= 0.85:
        return "high"
    if value >= 0.4:
        return "medium"
    return "low"


def _corrupt_observation_output_if_requested(
    report: Dict[str, Any],
    observation_output: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
) -> Dict[str, Any]:
    """Deterministically swap observed effects/incidents for stress tests.

    synthetic_emitter marks reports with metadata.synthetic_corrupt_observation.
    We intentionally apply corruption after cache lookup/classification so cached
    clean observations can still be reused and then stress-perturbed.
    """
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    if not metadata.get("synthetic_corrupt_observation"):
        return observation_output

    allowed_effect_set = set(str(x) for x in allowed_effects)
    allowed_incident_set = set(str(x) for x in allowed_incidents)
    current_effects = observation_output.get("observed_effects") if isinstance(observation_output.get("observed_effects"), list) else []
    current_effect_names = {str(item.get("name")) for item in current_effects if isinstance(item, dict)}
    candidate_effects = [
        effect for effect in sorted(EFFECT_IMPLIED_INCIDENT_PRIORS.keys())
        if effect in allowed_effect_set and effect not in current_effect_names
    ]
    if not candidate_effects:
        candidate_effects = [effect for effect in sorted(allowed_effect_set) if effect not in current_effect_names]
    if not candidate_effects:
        return observation_output

    seed = str(metadata.get("synthetic_corruption_seed") or "0")
    report_key = str(metadata.get("synthetic_corruption_report_key") or report.get("report_id") or "report")
    idx = int(_stable_unit_float(seed, report_key, "effect_swap") * len(candidate_effects)) % len(candidate_effects)
    new_effect = candidate_effects[idx]

    # Preserve a plausible strength, but make the corruption strong enough to alter downstream behavior.
    old_score = 0.6
    if current_effects and isinstance(current_effects[0], dict):
        try:
            old_score = max(0.6, float(current_effects[0].get("score", 0.6)))
        except Exception:
            old_score = 0.6
    level = _score_to_level(old_score)
    score = LEVEL_TO_SCORE.get(level, 0.6)

    new_incidents = []
    for incident_name, base_level, rationale in EFFECT_IMPLIED_INCIDENT_PRIORS.get(new_effect, []):
        if incident_name not in allowed_incident_set:
            continue
        # Keep the incident compatible with the corrupted effect.  Do not make it weaker than medium.
        incident_level = base_level if LEVEL_TO_SCORE.get(base_level, 0.2) >= 0.4 else "medium"
        new_incidents.append({
            "name": incident_name,
            "level": incident_level,
            "score": LEVEL_TO_SCORE.get(incident_level, 0.6),
            "evidence": f"Synthetic corruption: swapped evidence to {new_effect}. {rationale}",
        })
    if not new_incidents and allowed_incident_set:
        incident_list = sorted(allowed_incident_set)
        j = int(_stable_unit_float(seed, report_key, "incident_swap") * len(incident_list)) % len(incident_list)
        new_incidents.append({
            "name": incident_list[j],
            "level": "medium",
            "score": 0.6,
            "evidence": f"Synthetic corruption: assigned incident after swapping observed effect to {new_effect}.",
        })

    corrupted = dict(observation_output)
    corrupted["observed_effects"] = [{
        "name": new_effect,
        "level": level,
        "score": score,
        "evidence": "Synthetic corruption: observed effect label was swapped for scalability/noise stress testing.",
    }]
    corrupted["possible_incidents"] = new_incidents
    model = corrupted.setdefault("model", {})
    if isinstance(model, dict):
        model["synthetic_corruption"] = {
            "enabled": True,
            "seed": seed,
            "report_key": report_key,
            "original_observed_effects": current_effects,
            "original_possible_incidents": observation_output.get("possible_incidents") or [],
            "corrupted_effect": new_effect,
            "num_corrupted_incidents": len(new_incidents),
        }
    return corrupted


GENERIC_INTERNAL_INCIDENT_TYPE = "generic incident"


def _generic_incident_observation_transform(
    observation_output: Dict[str, Any],
    *,
    generic_incident_type: str = GENERIC_INTERNAL_INCIDENT_TYPE,
) -> Dict[str, Any]:
    """Collapse observation possible_incidents to one generic internal label.

    This is used only by the generic_all baseline.  It deliberately preserves
    observed_effects and original incident evidence in model.generic_all_transform
    so the downstream incident prediction LLM can still choose a real final
    incident label from the user-provided incident list.
    """
    if not isinstance(observation_output, dict):
        return observation_output

    out = dict(observation_output)
    original_possible = [
        dict(item) for item in (observation_output.get("possible_incidents") or [])
        if isinstance(item, dict)
    ]

    if original_possible:
        best_score = max(
            LEVEL_TO_SCORE.get(str(item.get("level") or "low").lower(), _result_safe_float(item.get("score"), 0.2))
            for item in original_possible
        )
        best_item = max(
            original_possible,
            key=lambda item: LEVEL_TO_SCORE.get(str(item.get("level") or "low").lower(), _result_safe_float(item.get("score"), 0.2)),
        )
        level = _score_to_level(best_score)
        evidence_bits = []
        for item in original_possible[:6]:
            name = item.get("name")
            evidence = item.get("evidence")
            if name or evidence:
                evidence_bits.append(f"{name}: {evidence}" if evidence else str(name))
        evidence = "; ".join(evidence_bits) or best_item.get("evidence") or "Generic internal incident candidate."
        out["possible_incidents"] = [{
            "name": generic_incident_type,
            "level": level,
            "score": LEVEL_TO_SCORE.get(level, best_score),
            "evidence": (
                "Generic-all internal collapse of observation incident candidates. "
                f"Original candidates: {evidence}"
            ),
        }]
    elif observation_output.get("observed_effects"):
        # Keep births possible even when the observation model emitted effects
        # but no explicit incident label.
        out["possible_incidents"] = [{
            "name": generic_incident_type,
            "level": "medium",
            "score": 0.6,
            "evidence": "Generic-all internal candidate induced from observed effects.",
        }]

    model = out.setdefault("model", {})
    if isinstance(model, dict):
        model["generic_all_transform"] = {
            "enabled": True,
            "generic_incident_type": generic_incident_type,
            "original_possible_incidents": original_possible,
        }
    return out


def _process_rss_mb() -> Optional[float]:
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports kilobytes; macOS reports bytes.  This code normally runs on Linux.
        if rss > 10_000_000:
            return round(rss / (1024.0 * 1024.0), 3)
        return round(rss / 1024.0, 3)
    except Exception:
        return None


def _write_uniform_source_constraint_files(output_dir: str | Path, incident_types: Sequence[str]) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for incident_type in incident_types:
        slug = slugify_path_component(incident_type, default="incident")
        payload = {
            "schema_version": "source_constraint_model.v1",
            "template_scope": "ablation_uniform_source_prior",
            "incident_type": str(incident_type),
            "absolute_constraints": [],
            "weighted_preferences": [],
            "available_static_layers": [],
            "constructor": {"backend": "ablation", "model_name": "uniform_source_prior"},
            "semantics": {
                "absolute_constraints": "No static source constraints for no_source_priors ablation.",
                "weighted_preferences": "Uniform source prior over feasible reverse-envelope cells.",
            },
        }
        path = output / f"{slug}_source_constraints.json"
        if not path.exists():
            _write_json_atomic(path, payload)


def _write_generic_clustering_model_files(output_dir: str | Path, incident_types: Sequence[str]) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    generic_model = {
        "schema_version": "incident_clustering_model.v1",
        "incident_type": "generic",
        "template_scope": "ablation_generic_clustering_stability",
        "distance_model": {"spatial_scale_km": 5.0, "temporal_scale_hours": 6.0, "weight_spatial": 0.65, "weight_temporal": 0.25, "weight_source_overlap": 0.10},
        "large_set_threshold": 25,
        "dbscan": {"eps": 1.0, "min_samples": 2},
        "pairwise_merging": {"compatibility_threshold": 1.0},
        "stability": {
            "hypothesized_mass_threshold": 0.05,
            "active_mass_threshold": 0.18,
            "decay_mass_threshold": 0.04,
            "reject_mass_threshold": 0.005,
            "end_after_inactive_hours": 6.0,
        },
        "constructor": {"backend": "ablation", "model_name": "generic_shared_thresholds"},
    }
    for incident_type in incident_types:
        slug = slugify_path_component(incident_type, default="incident")
        payload = dict(generic_model)
        payload["incident_type"] = str(incident_type)
        path = output / f"{slug}_clustering_model.json"
        if not path.exists():
            _write_json_atomic(path, payload)


def _prediction_to_dict_safe(prediction: Any) -> Dict[str, Any]:
    """Return a dictionary view of a prediction-like object without failing."""
    if isinstance(prediction, dict):
        return prediction
    to_dict = getattr(prediction, "to_dict", None)
    if callable(to_dict):
        try:
            value = to_dict()
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    result: Dict[str, Any] = {}
    for key in [
        "prediction_id",
        "incident_type",
        "level",
        "state",
        "confidence",
        "source_region",
        "affected_region",
        "active_interval",
        "candidate_ids",
        "rationale",
        "llm_assessment",
        "supporting_evidence",
        "composition",
        "updated_at",
    ]:
        if hasattr(prediction, key):
            result[key] = getattr(prediction, key)
    return result


def _short_log_text(value: Any, *, max_len: int = 800) -> str:
    """Compact multi-line prediction rationale/evidence for terminal logs."""
    text = str(value or "").strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def _prediction_label_reasoning(item: Dict[str, Any]) -> str:
    """Extract the best available explanation for the chosen incident label.

    incident_prediction.py stores the stage-2 LLM output in
    llm_assessment["prediction"], while the final emitted record also carries a
    top-level rationale. Prefer the LLM's prediction rationale when available.
    """
    llm_assessment = item.get("llm_assessment")
    if isinstance(llm_assessment, dict):
        prediction_assessment = llm_assessment.get("prediction")
        if isinstance(prediction_assessment, dict):
            for key in ("rationale", "reason", "label_rationale", "explanation"):
                value = prediction_assessment.get(key)
                if value:
                    return _short_log_text(value)
        pruning_assessment = llm_assessment.get("pruning")
        if isinstance(pruning_assessment, dict):
            value = pruning_assessment.get("rationale") or pruning_assessment.get("prune_reason")
            if value:
                return _short_log_text(value)
    return _short_log_text(item.get("rationale") or "No label rationale was recorded on this prediction.")


def _prediction_evidence_summary(item: Dict[str, Any]) -> str:
    """Return a compact evidence summary for a terminal pause message."""
    support = item.get("supporting_evidence")
    if not isinstance(support, dict):
        return ""
    parts: List[str] = []
    nested_support = support.get("supporting_evidence")
    if isinstance(nested_support, dict):
        effects = nested_support.get("effects")
        sensor_types = nested_support.get("sensor_types")
        num_reports = nested_support.get("num_reports")
        if num_reports is not None:
            parts.append(f"reports={num_reports}")
        if sensor_types:
            parts.append(f"sensor_types={sensor_types}")
        if effects:
            parts.append(f"effects={effects}")
    hypothesis_info = support.get("hypothesis_info")
    if isinstance(hypothesis_info, dict):
        if hypothesis_info.get("num_supporting_reports") is not None:
            parts.append(f"supporting_reports={hypothesis_info.get('num_supporting_reports')}")
        if hypothesis_info.get("sensor_types"):
            parts.append(f"sensor_types={hypothesis_info.get('sensor_types')}")
        if hypothesis_info.get("effects"):
            parts.append(f"effects={hypothesis_info.get('effects')}")
    return _short_log_text("; ".join(parts), max_len=500)


def _is_pauseworthy_low_level_prediction(prediction: Any, *, min_confidence: float = 0.0) -> bool:
    """Return True for accepted/non-composite incident predictions worth pausing on."""
    item = _prediction_to_dict_safe(prediction)
    level = str(item.get("level") or getattr(prediction, "level", "") or "low_level")
    state = str(item.get("state") or getattr(prediction, "state", "") or "").lower()
    try:
        confidence = float(item.get("confidence", getattr(prediction, "confidence", 0.0)) or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return (
        level != "high_level"
        and state not in {"", "rejected", "ended"}
        and confidence >= float(min_confidence)
    )


def _pause_for_new_incident_predictions(
    *,
    predictions: Sequence[Any],
    paused_prediction_ids: set[str],
    report_id: Any,
    min_confidence: float,
    pause_message: str,
) -> List[str]:
    """Pause once for each new low-level/non-composite prediction.

    The pause happens before ACK in serve_pipeline, so the emitter naturally
    stops because of the existing backpressure protocol.  In non-interactive
    shells, EOF is treated as a no-op so batch runs do not crash.
    """
    new_predictions: List[Any] = []
    new_ids: List[str] = []
    for prediction in predictions:
        if not _is_pauseworthy_low_level_prediction(prediction, min_confidence=min_confidence):
            continue
        item = _prediction_to_dict_safe(prediction)
        prediction_id = str(item.get("prediction_id") or getattr(prediction, "prediction_id", "") or "")
        if not prediction_id:
            continue
        if prediction_id in paused_prediction_ids:
            continue
        paused_prediction_ids.add(prediction_id)
        new_predictions.append(prediction)
        new_ids.append(prediction_id)

    if not new_predictions:
        return []

    log(
        f"PAUSE: {len(new_predictions)} new low-level incident prediction(s) after report {report_id}. "
        "Low-level prediction source cells have been highlighted in white."
    )
    for prediction in new_predictions[:10]:
        item = _prediction_to_dict_safe(prediction)
        log(
            "  prediction="
            f"{item.get('prediction_id')} "
            f"type={item.get('incident_type')} "
            f"state={item.get('state')} "
            f"confidence={item.get('confidence')}"
        )
        candidate_ids = item.get("candidate_ids") or []
        if candidate_ids:
            log(f"    candidate_ids={candidate_ids}")
        evidence_summary = _prediction_evidence_summary(item)
        if evidence_summary:
            log(f"    evidence_summary={evidence_summary}")
        log(f"    label_reasoning={_prediction_label_reasoning(item)}")
    if len(new_predictions) > 10:
        log(f"  ... {len(new_predictions) - 10} more prediction(s)")

    # try:
    #     input(pause_message)
    # except EOFError:
    #     log("Pause requested, but stdin is not interactive; continuing.")
    # except KeyboardInterrupt:
    #     log("Interrupted while paused; stopping pipeline.")
    #     raise
    return new_ids



def get_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists() and not path.is_absolute():
        fallback = Path(__file__).resolve().parent / path
        if fallback.exists():
            path = fallback
    with path.open("r", encoding="utf-8") as infile:
        value = json.load(infile)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def disable_langsmith_tracing() -> None:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ.pop("LANGSMITH_API_KEY", None)
    os.environ.pop("LANGCHAIN_API_KEY", None)




def model_uses_fixed_temperature(model_name: str) -> bool:
    """Return True for OpenAI models that reject custom temperature values."""
    name = str(model_name or "").strip().lower()
    return (
        name.startswith("gpt-5")
        or name.startswith("o1")
        or name.startswith("o3")
        or name.startswith("o4")
        or name.startswith("o5")
    )


def build_langchain_chatopenai(
    *,
    config_path: str | Path,
    model: str,
    temperature: Optional[float],
) -> Any:
    config = get_config(config_path)
    openai = config.get("openai")
    if not isinstance(openai, dict) or not openai.get("api"):
        raise ValueError(f"Missing config['openai']['api'] in {config_path}")

    disable_langsmith_tracing()
    os.environ["OPENAI_API_KEY"] = str(openai["api"])

    try:
        from langchain_openai import ChatOpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError("LangChain backend requires `pip install langchain-openai langchain-core`.") from exc

    kwargs: Dict[str, Any] = {"model": model}
    if temperature is not None and not model_uses_fixed_temperature(model):
        kwargs["temperature"] = temperature

    return ChatOpenAI(**kwargs)


class LangChainObservationBackend:
    """Adapter with the same methods used by OpenAICompatibleBackend.

    `observation_model.classify_report(..., model_backend="openai")` only needs
    an object with classify_text_report/classify_image_report plus text_model and
    vision_model attributes. This lets the pipeline use your usual ChatOpenAI
    setup without requiring observation_model.py to know about LangChain.
    """

    def __init__(self, *, llm: Any, model_name: str) -> None:
        self.llm = llm
        self.text_model = model_name
        self.vision_model = model_name

    @staticmethod
    def _content_text(response: Any) -> str:
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            pieces = []
            for item in content:
                if isinstance(item, dict):
                    pieces.append(str(item.get("text") or item.get("content") or ""))
                else:
                    pieces.append(str(item))
            return "\n".join(pieces)
        return str(content)

    def classify_text_report(
        self,
        report: Dict[str, Any],
        *,
        allowed_effects: Sequence[str],
        allowed_incidents: Sequence[str],
    ) -> Dict[str, Any]:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
        except ImportError as exc:
            raise RuntimeError("LangChain backend requires `pip install langchain-core`.") from exc

        prompt = observation_model_prompt(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            image_mode=False,
        )
        response = self.llm.invoke([
            SystemMessage(content="Return only valid JSON."),
            HumanMessage(content=prompt),
        ])
        return extract_json_object(self._content_text(response))

    def infer_text_location(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """Extract a named place from a text/citizen/social report for GeoManager geocoding."""
        try:
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
        except ImportError as exc:
            raise RuntimeError("LangChain backend requires `pip install langchain-core`.") from exc

        prompt = location_extraction_prompt(report)
        response = self.llm.invoke([
            SystemMessage(content="Return only valid JSON."),
            HumanMessage(content=prompt),
        ])
        return extract_json_object(self._content_text(response))

    def classify_image_report(
        self,
        report: Dict[str, Any],
        *,
        allowed_effects: Sequence[str],
        allowed_incidents: Sequence[str],
    ) -> Dict[str, Any]:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
        except ImportError as exc:
            raise RuntimeError("LangChain backend requires `pip install langchain-core`.") from exc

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
        response = self.llm.invoke([
            SystemMessage(content="Return only valid JSON."),
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
                ]
            ),
        ])
        return extract_json_object(self._content_text(response))


def build_observation_model_backend(
    *,
    model_backend: str,
    config_path: str | Path,
    langchain_model: str,
    langchain_temperature: Optional[float],
    openai_text_model: str,
    openai_vision_model: str,
    openai_temperature: Optional[float],
) -> Tuple[str, Optional[Any], Optional[Any]]:
    """Return (effective_backend_for_classify_report, backend_object, raw_llm)."""
    if model_backend == "heuristic":
        return "heuristic", None, None

    if model_backend == "openai":
        return "openai", OpenAICompatibleBackend(
            text_model=openai_text_model,
            vision_model=openai_vision_model,
            temperature=openai_temperature,
        ), None

    if model_backend == "langchain":
        llm = build_langchain_chatopenai(
            config_path=config_path,
            model=langchain_model,
            temperature=langchain_temperature,
        )
        # Reuse classify_report's non-heuristic path by passing a compatible backend.
        return "openai", LangChainObservationBackend(llm=llm, model_name=langchain_model), llm

    raise ValueError(f"Unsupported MODEL_BACKEND: {model_backend}")


def send_ack(sock_file: Any, *, ok: bool, report_id: Any = None, error: Optional[str] = None) -> None:
    ok_bool = bool(ok)
    payload: Dict[str, Any] = {
        "type": "ack",
        "ok": ok_bool,
        "status": "ok" if ok_bool else "error",
        "report_id": report_id,
    }
    if error:
        payload["error"] = error
    sock_file.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sock_file.flush()



def slugify_path_component(value: Any, *, default: str = "unknown") -> str:
    text = str(value or default).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or default


def incident_context_from_control(message: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize incident_start metadata from synthetic_emitter.py."""
    incident_folder = message.get("incident_folder_resolved") or message.get("incident_folder")
    folder_path = Path(str(incident_folder)) if incident_folder else None
    incident_name = message.get("incident_name") or (folder_path.name if folder_path else "unknown_incident")
    batch_root_name = message.get("batch_root_name") or (folder_path.parent.name if folder_path else "batch")
    run_index = message.get("run_index")
    try:
        run_index_int = int(run_index)
    except (TypeError, ValueError):
        run_index_int = None
    return {
        **message,
        "incident_name": str(incident_name),
        "batch_root_name": str(batch_root_name),
        "run_index": run_index_int,
        "incident_folder": message.get("incident_folder"),
        "incident_folder_resolved": message.get("incident_folder_resolved") or message.get("incident_folder"),
    }


def run_slug_from_context(context: Dict[str, Any], *, include_index: bool = True) -> str:
    batch_slug = slugify_path_component(context.get("batch_root_name"), default="batch")
    incident_slug = slugify_path_component(context.get("incident_name"), default="incident")
    base = f"{batch_slug}__{incident_slug}"
    run_index = context.get("run_index")
    if include_index and isinstance(run_index, int):
        return f"{run_index:04d}_{base}"
    return base


def cache_subdir_from_context(context: Dict[str, Any]) -> Path:
    """Incident-specific cache subfolder, e.g. batch_incident_runs/wildfire1."""
    batch_slug = slugify_path_component(context.get("batch_root_name"), default="batch")
    incident_slug = slugify_path_component(context.get("incident_name"), default="incident")
    return Path(batch_slug) / incident_slug


def make_incident_paths(base_output_dir: str | Path, context: Dict[str, Any]) -> Dict[str, Path]:
    run_dir = Path(base_output_dir) / run_slug_from_context(context, include_index=True)
    return {
        "run_dir": run_dir,
        "observation_outputs_path": run_dir / "observation_model_outputs.jsonl",
        "particles_output_path": run_dir / "proposed_particles.jsonl",
        "active_set_output_path": run_dir / "active_hypotheses.json",
        "evaluation_output_path": run_dir / "hypothesis_evaluations.jsonl",
        "candidate_incidents_output_path": run_dir / "candidate_incidents_stream.jsonl",
        "candidate_incidents_state_path": run_dir / "candidate_incidents.json",
        "incident_predictions_output_path": run_dir / "incident_predictions_stream.jsonl",
        "incident_predictions_state_path": run_dir / "incident_predictions.json",
        "incident_compositions_output_path": run_dir / "incident_compositions_stream.jsonl",
        "incident_compositions_state_path": run_dir / "incident_compositions.json",
        "pipeline_timings_path": run_dir / "pipeline_timings.jsonl",
        "metadata_path": run_dir / "run_metadata.json",
    }


# ---------------------------------------------------------------------------
# Result-summary export helpers
# ---------------------------------------------------------------------------

RESULT_SCHEMA_VERSION = "incident_results.v1"
RESULT_LOW_LEVEL_FILENAME = "low_level_results.json"
RESULT_HIGH_LEVEL_FILENAME = "high_level_results.json"
RESULT_TIMING_FILENAME = "timing.json"
RESULT_COMPLETION_MARKER_FILENAME = "experiment_complete.json"
RESULT_COMPLETION_FILENAMES = [
    RESULT_LOW_LEVEL_FILENAME,
    RESULT_HIGH_LEVEL_FILENAME,
    RESULT_TIMING_FILENAME,
]


def _json_file_exists_and_valid(path: str | Path) -> bool:
    """Return True when path exists and contains a JSON object.

    The result exporter writes all final evaluation artifacts as JSON objects.
    This intentionally does not require any positive detections because a valid
    completed run may produce zero low-level or high-level incidents.
    """
    path = Path(path)
    if not path.exists() or not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as infile:
            value = json.load(infile)
        return isinstance(value, dict)
    except Exception:
        return False


def result_destination_completion_status(result_dir: str | Path) -> Dict[str, Any]:
    """Describe whether a final result directory already looks completed.

    A run is complete only when the final result JSON files exist and parse
    successfully.  The explicit completion marker is useful metadata, but it is
    not sufficient by itself: zero-report or failed-finalization runs can write a
    marker before all artifacts exist.  Requiring the final JSON files prevents
    --skip-completed from treating such partial runs as complete.
    """
    result_dir = Path(result_dir)
    marker_path = result_dir / RESULT_COMPLETION_MARKER_FILENAME
    marker_valid = _json_file_exists_and_valid(marker_path)

    file_status = {
        name: _json_file_exists_and_valid(result_dir / name)
        for name in RESULT_COMPLETION_FILENAMES
    }
    missing_or_invalid = [name for name, ok in file_status.items() if not ok]
    files_complete = not missing_or_invalid
    return {
        "complete": bool(files_complete),
        "result_dir": str(result_dir),
        "completion_marker": str(marker_path),
        "marker_valid": marker_valid,
        "files_complete": files_complete,
        "file_status": file_status,
        "missing_or_invalid": missing_or_invalid,
    }


def result_destination_has_final_jsons(result_dir: str | Path) -> bool:
    """Return True if final result JSONs/marker show the run is complete."""
    return bool(result_destination_completion_status(result_dir).get("complete"))


def write_result_completion_marker(
    result_dir: str | Path,
    *,
    scope: Optional[Dict[str, Any]] = None,
    baseline_name: str = "incidentlens",
    reports_sent: Any = None,
) -> None:
    """Write a small marker so future runs can skip this completed case."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "completed": True,
        "baseline_name": baseline_name,
        "scope": scope or {},
        "reports_sent": reports_sent,
        "completed_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "final_result_files": RESULT_COMPLETION_FILENAMES,
    }
    _write_json_atomic(result_dir / RESULT_COMPLETION_MARKER_FILENAME, payload)


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if value is None:
        return []
    return [value]


def _safe_result_component(value: Any, *, default: str = "unknown") -> str:
    """Filesystem-safe component that preserves useful incident/date names."""
    text = str(value or default).strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or default


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of dataclasses/objects/sets into JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(_jsonable(v) for v in value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return _jsonable(to_dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return _jsonable(dict(value.__dict__))
        except Exception:
            pass
    return str(value)


def _safe_len(value: Any) -> Optional[int]:
    try:
        return len(value)
    except Exception:
        return None


def _compact_cell_like(value: Any) -> Any:
    """Return a small JSON-safe view of a cell/source-like dictionary/object."""
    if value is None:
        return None
    item = _jsonable(value)
    if not isinstance(item, dict):
        return item
    keep_keys = [
        "cell_id", "i", "j", "latitude", "longitude", "lat", "lon",
        "coverage", "coverage_normalized", "mass", "score", "weight",
        "distance_km", "source_type",
    ]
    out = {k: item.get(k) for k in keep_keys if item.get(k) is not None}
    return out or None


def _compact_particle_record(
    particle: Any,
    *,
    report_id: Any = None,
    report_date: Any = None,
) -> Dict[str, Any]:
    """Return a compact proposed-particle trace record.

    Full HypothesisParticle.to_dict() can contain propagation/source metadata,
    effect models, coverage cells, and support details. Writing that full dict
    for every proposed particle on every observation can create tens of GB of
    JSONL during batch experiments.
    """
    try:
        item = particle.to_dict() if hasattr(particle, "to_dict") else _jsonable(particle)
    except Exception:
        item = _jsonable(particle)
    if not isinstance(item, dict):
        item = {"repr": str(item)}

    source_region = item.get("source_region") if isinstance(item.get("source_region"), dict) else {}
    source_cell = (
        item.get("source_cell")
        or item.get("source")
        or source_region.get("source_cell")
        or source_region.get("cell")
    )
    source_cells = source_region.get("source_cells") or source_region.get("cells")
    effect_models = item.get("effect_models") or item.get("models") or item.get("M_j")
    observations = item.get("observations") or item.get("supporting_observations") or item.get("support")

    record: Dict[str, Any] = {
        "report_id": report_id,
        "report_date": report_date,
        "particle_id": item.get("particle_id") or item.get("id") or item.get("hypothesis_id"),
        "incident_type": item.get("incident_type") or item.get("c_j") or item.get("type"),
        "start_time": item.get("start_time") or item.get("tau") or item.get("tau_j"),
        "weight": item.get("weight") or item.get("w") or item.get("w_j"),
        "score": item.get("score"),
        "source_cell": _compact_cell_like(source_cell),
        "num_source_cells": _safe_len(source_cells),
        "num_effect_models": _safe_len(effect_models),
        "num_supporting_observations": _safe_len(observations),
    }
    if isinstance(source_region, dict):
        area = source_region.get("source_area_coverage") or source_region.get("area_coverage")
        if isinstance(area, dict):
            record["source_area_coverage"] = {
                k: area.get(k)
                for k in ["num_cells", "total_area_km2", "coverage_weighted_area_km2", "cell_area_km2"]
                if area.get(k) is not None
            }
    return {k: v for k, v in record.items() if v is not None}


def _compact_particle_batch_record(
    proposed_particles: Sequence[Any],
    *,
    report_id: Any = None,
    report_date: Any = None,
    max_particle_records: int = 25,
) -> Dict[str, Any]:
    """One compact JSONL row per observation rather than one full row per particle."""
    selected = list(proposed_particles[: max(0, int(max_particle_records))])
    by_type: Dict[str, int] = {}
    for particle in proposed_particles:
        try:
            item = particle.to_dict() if hasattr(particle, "to_dict") else _jsonable(particle)
        except Exception:
            item = _jsonable(particle)
        incident_type = "unknown"
        if isinstance(item, dict):
            incident_type = str(item.get("incident_type") or item.get("c_j") or item.get("type") or "unknown")
        by_type[incident_type] = int(by_type.get(incident_type, 0)) + 1
    return {
        "report_id": report_id,
        "report_date": report_date,
        "num_proposed_particles": len(proposed_particles),
        "proposed_particles_by_type": dict(sorted(by_type.items())),
        "sampled_particles": [
            _compact_particle_record(p, report_id=report_id, report_date=report_date)
            for p in selected
        ],
        "sample_limit": int(max_particle_records),
        "truncated": len(proposed_particles) > len(selected),
    }


def _read_json_object_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as infile:
            value = json.load(infile)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as outfile:
        json.dump(_jsonable(payload), outfile, ensure_ascii=False, indent=2, sort_keys=True)
        outfile.write("\n")
    tmp.replace(path)


def _observation_date_yyyymmdd(report: Dict[str, Any], output: Optional[Dict[str, Any]] = None) -> str:
    output = output or {}
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    out_metadata = output.get("metadata") if isinstance(output.get("metadata"), dict) else {}
    for value in [
        report.get("date_str"),
        output.get("date_str"),
        metadata.get("date_str"),
        out_metadata.get("date_str"),
    ]:
        if value:
            digits = re.sub(r"[^0-9]", "", str(value))
            if len(digits) >= 8:
                return digits[:8]
    dt = parse_observation_datetime(output.get("report_date") or report.get("report_date"))
    if dt is not None:
        return dt.strftime("%Y%m%d")
    return datetime.now(timezone.utc).strftime("%Y%m%d")


def result_output_dir_for_report(
    *,
    results_base_dir: str | Path,
    context: Optional[Dict[str, Any]],
    report: Dict[str, Any],
    output: Optional[Dict[str, Any]] = None,
) -> Path:
    """Return evaluation/results/<run_folder>/<incident_name_or_date>.

    Synthetic runs use the incident folder/name, e.g. wildfire1. Real-data
    streams use the observation date, e.g. 20250106.  The caller chooses
    results_base_dir, typically evaluation/results/<user_supplied_batch_name>.
    """
    base = Path(results_base_dir)
    if context is not None:
        incident_name = context.get("incident_name") or context.get("incident_id") or context.get("incident_folder") or "unknown_incident"
        try:
            incident_name = Path(str(incident_name)).name
        except Exception:
            pass
        return base / _safe_result_component(incident_name, default="unknown_incident")
    return base / _observation_date_yyyymmdd(report, output)


def _cell_lat_lon_points(cells: Any) -> List[Dict[str, Any]]:
    """Extract compact cell point records that are enough to reconstruct hulls later."""
    points: List[Dict[str, Any]] = []
    if not isinstance(cells, list):
        return points
    seen: set[str] = set()
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        try:
            i = int(cell.get("i"))
            j = int(cell.get("j"))
        except (TypeError, ValueError):
            continue
        key = str(cell.get("cell_id") or f"{i}_{j}")
        if key in seen:
            continue
        seen.add(key)
        item: Dict[str, Any] = {"cell_id": key, "i": i, "j": j}
        lat = cell.get("latitude", cell.get("lat"))
        lon = cell.get("longitude", cell.get("lon"))
        try:
            if lat is not None:
                item["latitude"] = float(lat)
            if lon is not None:
                item["longitude"] = float(lon)
        except (TypeError, ValueError):
            pass
        for src_key, dst_key in [
            ("coverage_normalized", "coverage_normalized"),
            ("coverage", "coverage"),
            ("mass", "mass"),
            ("score", "score"),
        ]:
            if cell.get(src_key) is not None:
                try:
                    item[dst_key] = float(cell.get(src_key))
                except (TypeError, ValueError):
                    item[dst_key] = cell.get(src_key)
        points.append(item)
    return points


def _prediction_dict(prediction: Any) -> Dict[str, Any]:
    return _prediction_to_dict_safe(prediction)


def _prediction_report_time(prediction: Dict[str, Any], report_time: Optional[str]) -> Optional[str]:
    return report_time or prediction.get("updated_at")


def _extract_first_hypothesis_time(prediction: Dict[str, Any]) -> Optional[str]:
    support = prediction.get("supporting_evidence") if isinstance(prediction.get("supporting_evidence"), dict) else {}
    temporal = support.get("temporal_summary") if isinstance(support.get("temporal_summary"), dict) else {}
    interval = prediction.get("active_interval") if isinstance(prediction.get("active_interval"), dict) else {}
    for value in [
        temporal.get("estimated_cluster_start_time"),
        temporal.get("earliest_observation_time"),
        interval.get("start"),
        prediction.get("updated_at"),
    ]:
        if value:
            return str(value)
    return None


def _active_interval_with_last_observed_end(active_interval: Any, *, last_observed_time: Optional[str]) -> Dict[str, Any]:
    """Copy an active interval and fill a missing end with the latest seen observation time.

    This is an export-layer convention: if the detector has not explicitly
    closed an incident before the data stream stops, the saved result still has
    a concrete end bound equal to the latest observation processed for that
    incident/date folder.
    """
    interval = dict(active_interval) if isinstance(active_interval, dict) else {}
    if interval.get("end") in (None, "") and last_observed_time:
        interval["end"] = last_observed_time
        interval["end_inferred_from_last_observed"] = True
    elif interval.get("end") not in (None, ""):
        interval["end_inferred_from_last_observed"] = False
    return interval


def _merge_low_level_prediction_result(
    existing: Dict[str, Any],
    prediction: Any,
    *,
    report_time: Optional[str],
) -> Dict[str, Any]:
    item = _prediction_dict(prediction)
    prediction_id = str(item.get("prediction_id") or uuid.uuid4())
    source_region = item.get("source_region") if isinstance(item.get("source_region"), dict) else {}
    affected_region = item.get("affected_region") if isinstance(item.get("affected_region"), dict) else {}
    support = item.get("supporting_evidence") if isinstance(item.get("supporting_evidence"), dict) else {}

    first_seen_time = _prediction_report_time(item, report_time)
    state = str(item.get("state") or "unknown").lower()
    state_times = existing.get("state_times") if isinstance(existing.get("state_times"), dict) else {}
    if state and state != "unknown" and first_seen_time and not state_times.get(state):
        state_times[state] = first_seen_time

    time_first_predicted = existing.get("time_first_incident_predicted") or first_seen_time
    time_first_hypothesis = existing.get("time_first_hypothesis") or _extract_first_hypothesis_time(item)

    source_cells = source_region.get("source_cells") or source_region.get("cells") or support.get("source_cells") or []
    coverage_cells = affected_region.get("cells") or support.get("coverage_cells") or []

    result = dict(existing)
    result.update({
        "prediction_id": prediction_id,
        "incident_type": item.get("incident_type"),
        "level": item.get("level") or "low_level",
        "state": item.get("state"),
        "confidence": item.get("confidence"),
        "candidate_ids": item.get("candidate_ids") or [],
        "time_first_hypothesis": time_first_hypothesis,
        "time_first_incident_predicted": time_first_predicted,
        "time_last_observed": first_seen_time,
        "time_last_updated": first_seen_time,
        "state_times": state_times,
        "active_interval": _active_interval_with_last_observed_end(item.get("active_interval") or {}, last_observed_time=first_seen_time),
        "rationale": item.get("rationale") or _prediction_label_reasoning(item),
        "hypothesis_source_points": _cell_lat_lon_points(source_cells),
        "hypothesis_source_area_coverage": source_region.get("source_area_coverage"),
        "propagated_coverage_points": _cell_lat_lon_points(coverage_cells),
        "propagated_area_coverage": affected_region.get("area_coverage") or support.get("area_coverage"),
        "supporting_evidence_summary": {
            # State of the upstream candidate cluster that produced this prediction.
            # This is intentionally distinct from the final prediction state above.
            "candidate_state": support.get("candidate_state"),
            "cluster_mass": support.get("cluster_mass"),
            "hypothesis_info": support.get("hypothesis_info"),
            "temporal_summary": support.get("temporal_summary"),
            "text_observation_context_used": support.get("text_observation_context_used"),
            "visual_observation_context_used": support.get("visual_observation_context_used"),
        },
    })
    return result


def _composition_dict(record: Any) -> Dict[str, Any]:
    if isinstance(record, dict):
        return record
    to_dict = getattr(record, "to_dict", None)
    if callable(to_dict):
        try:
            value = to_dict()
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    if hasattr(record, "__dict__"):
        try:
            return dict(record.__dict__)
        except Exception:
            pass
    return {}


def _merge_high_level_result(
    existing: Dict[str, Any],
    composite: Any,
    edges: Sequence[Any],
    *,
    report_time: Optional[str],
) -> Dict[str, Any]:
    item = _composition_dict(composite)
    composite_id = str(item.get("composite_id") or item.get("prediction_id") or item.get("id") or uuid.uuid4())
    child_ids = [str(x) for x in _as_list(item.get("child_prediction_ids")) if x is not None]
    links: List[Dict[str, Any]] = []
    for edge in edges:
        edge_item = _composition_dict(edge)
        if str(edge_item.get("parent_composite_id") or "") != composite_id:
            continue
        links.append({
            "child_prediction_id": edge_item.get("child_prediction_id"),
            "relationship": edge_item.get("relationship") or "operational_complex",
            "confidence": edge_item.get("confidence"),
            "rationale": edge_item.get("rationale"),
            "features": edge_item.get("features"),
        })
    composition = item.get("composition") if isinstance(item.get("composition"), dict) else {}
    llm_assessment = item.get("llm_assessment") if isinstance(item.get("llm_assessment"), dict) else {}
    result = dict(existing)
    result.update({
        "composite_id": composite_id,
        "incident_type": item.get("composite_type") or item.get("incident_type"),
        "child_prediction_ids": child_ids,
        "links": links,
        "rationale": item.get("rationale"),
        "composition_reasoning": {
            "state": item.get("state"),
            "confidence": item.get("confidence"),
            "group_id": composition.get("group_id"),
            "symbolic_group_score": composition.get("symbolic_group_score"),
            "relationship": composition.get("relationship"),
            "llm_or_heuristic_decision": {
                "is_composite": llm_assessment.get("is_composite"),
                "confidence": llm_assessment.get("confidence"),
                "rationale": llm_assessment.get("rationale"),
            } if llm_assessment else None,
        },
    })
    return result


def _result_safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _composition_reasoning_summary(incident_composition_tracker: Optional[Any]) -> Dict[str, Any]:
    """Compact diagnostic summary explaining why composition did or did not happen."""
    if incident_composition_tracker is None:
        return {"enabled": False, "reason": "composition_tracker_unavailable"}

    last_update = getattr(incident_composition_tracker, "last_update_summary", {})
    if not isinstance(last_update, dict):
        last_update = {}

    candidate_groups_raw = getattr(incident_composition_tracker, "last_candidate_groups", [])
    candidate_groups: List[Dict[str, Any]] = []
    if isinstance(candidate_groups_raw, list):
        for group in candidate_groups_raw[:10]:
            if not isinstance(group, dict):
                continue
            children = []
            for child in _as_list(group.get("children")):
                if not isinstance(child, dict):
                    continue
                children.append({
                    "prediction_id": child.get("prediction_id"),
                    "incident_type": child.get("incident_type"),
                    "state": child.get("state"),
                    "confidence": child.get("confidence"),
                    "relative_start_hours": child.get("relative_start_hours"),
                    "source_xy_km": child.get("source_xy_km"),
                    "num_coverage_cells": child.get("num_coverage_cells"),
                    "evidence_kinds": child.get("evidence_kinds"),
                })
            pair_features = []
            for feat in _as_list(group.get("pair_features_top"))[:10]:
                if not isinstance(feat, dict):
                    continue
                pair_features.append({
                    "prediction_ids": feat.get("prediction_ids"),
                    "symbolic_pair_score": feat.get("symbolic_pair_score"),
                    "type_compatibility": feat.get("type_compatibility"),
                    "spatial_compatibility": feat.get("spatial_compatibility"),
                    "centroid_distance_km": feat.get("centroid_distance_km"),
                    "coverage_cell_jaccard": feat.get("coverage_cell_jaccard"),
                    "temporal_compatibility": feat.get("temporal_compatibility"),
                    "temporal_gap_hours": feat.get("temporal_gap_hours"),
                    "effect_signature_similarity": feat.get("effect_signature_similarity"),
                    "sensor_signature_similarity": feat.get("sensor_signature_similarity"),
                })
            candidate_groups.append({
                "group_id": group.get("group_id"),
                "child_count": group.get("child_count"),
                "symbolic_group_score": group.get("symbolic_group_score"),
                "children": children,
                "pair_features_top": pair_features,
                "evidence_summary": group.get("evidence_summary"),
                "temporal_summary_relative": group.get("temporal_summary_relative"),
            })

    rejected_groups = []
    for rejected in _as_list(last_update.get("rejected_groups"))[:10]:
        if not isinstance(rejected, dict):
            continue
        decision = rejected.get("decision") if isinstance(rejected.get("decision"), dict) else {}
        rejected_groups.append({
            "group_id": rejected.get("group_id"),
            "reason": rejected.get("reason"),
            "symbolic_group_score": rejected.get("symbolic_group_score"),
            "decision": {
                "is_composite": decision.get("is_composite"),
                "confidence": decision.get("confidence"),
                "rationale": decision.get("rationale"),
            } if decision else None,
        })

    pair_diagnostics = []
    for feat in _as_list(last_update.get("pair_diagnostics_top"))[:10]:
        if not isinstance(feat, dict):
            continue
        pair_diagnostics.append({
            "prediction_ids": feat.get("prediction_ids"),
            "symbolic_pair_score": feat.get("symbolic_pair_score"),
            "type_compatibility": feat.get("type_compatibility"),
            "spatial_compatibility": feat.get("spatial_compatibility"),
            "centroid_distance_km": feat.get("centroid_distance_km"),
            "coverage_cell_jaccard": feat.get("coverage_cell_jaccard"),
            "temporal_compatibility": feat.get("temporal_compatibility"),
            "temporal_gap_hours": feat.get("temporal_gap_hours"),
            "effect_signature_similarity": feat.get("effect_signature_similarity"),
            "sensor_signature_similarity": feat.get("sensor_signature_similarity"),
        })

    summary = {
        "enabled": True,
        "num_input_predictions": last_update.get("num_input_predictions"),
        "num_eligible_predictions": last_update.get("num_eligible_predictions"),
        "num_candidate_groups": last_update.get("num_candidate_groups"),
        "num_composites": last_update.get("num_composites"),
        "eligible_prediction_ids": last_update.get("eligible_prediction_ids"),
        "candidate_groups": candidate_groups,
        "rejected_groups": rejected_groups,
        "pair_diagnostics_top": pair_diagnostics,
        "last_observation_report_id": last_update.get("last_observation_report_id"),
        "last_observation_time": last_update.get("last_observation_time"),
    }
    if not last_update:
        summary["diagnosis"] = "Composition has not run yet, so no composition diagnostics are available."
    elif not candidate_groups:
        summary["diagnosis"] = (
            "No candidate groups were formed. This usually means there were fewer than two "
            "eligible active-or-later low-level predictions, or pair/type grouping did not "
            "create a compatible group."
        )
    elif rejected_groups and not _result_safe_float(last_update.get("num_composites"), 0.0):
        summary["diagnosis"] = (
            "Candidate groups were considered but rejected or fell below the composite confidence threshold."
        )
    return summary


def _update_timing_result(
    existing: Dict[str, Any],
    *,
    report: Dict[str, Any],
    output: Dict[str, Any],
    scope: Dict[str, Any],
) -> Dict[str, Any]:
    timing = output.get("_timing") if isinstance(output.get("_timing"), dict) else {}
    payload = dict(existing) if existing else {}
    payload.setdefault("schema_version", RESULT_SCHEMA_VERSION)
    payload["scope"] = scope
    payload["updated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    payload["num_observations"] = int(payload.get("num_observations") or 0) + 1

    sensor_counts = payload.setdefault("sensor_type_counts", {})
    sensor_type = str(output.get("sensor_type") or report.get("sensor_type") or "unknown")
    sensor_counts[sensor_type] = int(sensor_counts.get(sensor_type) or 0) + 1

    cache = payload.setdefault("cache", {"hits": 0, "misses": 0})
    cache_status = ((output.get("model") or {}).get("cache") or {}).get("status") if isinstance(output.get("model"), dict) else None
    if str(cache_status or "").startswith("hit"):
        cache["hits"] = int(cache.get("hits") or 0) + 1
    else:
        cache["misses"] = int(cache.get("misses") or 0) + 1

    stage_counts = payload.setdefault("stage_status_counts", {})
    for stage_name in ["incident_prediction", "incident_composition"]:
        label = stage_run_label(output.get(stage_name))
        stage_counts.setdefault(stage_name, {})
        stage_counts[stage_name][label] = int(stage_counts[stage_name].get(label) or 0) + 1

    by_component = payload.setdefault("by_component", {})
    for key, value in timing.items():
        if not isinstance(value, (int, float)):
            continue
        stats = by_component.setdefault(key, {"count": 0, "total_seconds": 0.0, "avg_seconds": 0.0, "avg_ms": 0.0})
        stats["count"] = int(stats.get("count") or 0) + 1
        stats["total_seconds"] = round(float(stats.get("total_seconds") or 0.0) + float(value), 6)
        stats["avg_seconds"] = round(stats["total_seconds"] / max(1, stats["count"]), 6)
        stats["avg_ms"] = round(stats["avg_seconds"] * 1000.0, 3)
    return payload


def export_result_summaries(
    *,
    result_dir: Path,
    report: Dict[str, Any],
    output: Dict[str, Any],
    incident_prediction_tracker: Optional[Any],
    incident_composition_tracker: Optional[Any],
    scope: Dict[str, Any],
) -> None:
    """Write low_level_results.json, high_level_results.json, and timing.json."""
    result_dir.mkdir(parents=True, exist_ok=True)
    report_time = str(output.get("report_date") or report.get("report_date") or "") or None

    predictions: List[Any] = []
    if incident_prediction_tracker is not None and hasattr(incident_prediction_tracker, "visible_predictions"):
        try:
            predictions = list(incident_prediction_tracker.visible_predictions())
        except Exception as exc:
            log(f"WARNING: could not read visible predictions for result export: {exc}")
    low_path = result_dir / RESULT_LOW_LEVEL_FILENAME
    low_payload = _read_json_object_if_exists(low_path)
    low_payload.setdefault("schema_version", RESULT_SCHEMA_VERSION)
    low_payload["scope"] = scope
    low_payload["updated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    incidents_by_id = {
        str(item.get("prediction_id")): item
        for item in low_payload.get("low_level_incidents", [])
        if isinstance(item, dict) and item.get("prediction_id")
    }
    for pred in predictions:
        pred_item = _prediction_dict(pred)
        if str(pred_item.get("level") or "low_level") == "high_level":
            continue
        pred_id = str(pred_item.get("prediction_id") or "")
        if not pred_id:
            continue
        incidents_by_id[pred_id] = _merge_low_level_prediction_result(incidents_by_id.get(pred_id, {}), pred, report_time=report_time)
    low_payload["num_low_level_incidents"] = len(incidents_by_id)
    low_payload["low_level_incidents"] = sorted(
        incidents_by_id.values(),
        key=lambda item: (str(item.get("time_first_incident_predicted") or ""), str(item.get("prediction_id") or "")),
    )
    _write_json_atomic(low_path, low_payload)

    composites: List[Any] = []
    edges: List[Any] = []
    if incident_composition_tracker is not None:
        try:
            if hasattr(incident_composition_tracker, "visible_composites"):
                composites = list(incident_composition_tracker.visible_composites())
            elif hasattr(incident_composition_tracker, "composites"):
                value = getattr(incident_composition_tracker, "composites")
                composites = list(value.values()) if isinstance(value, dict) else list(value or [])
        except Exception as exc:
            log(f"WARNING: could not read composites for result export: {exc}")
        try:
            edge_value = getattr(incident_composition_tracker, "edges", {})
            edges = list(edge_value.values()) if isinstance(edge_value, dict) else list(edge_value or [])
        except Exception:
            edges = []
    high_path = result_dir / RESULT_HIGH_LEVEL_FILENAME
    high_payload = _read_json_object_if_exists(high_path)
    high_payload.setdefault("schema_version", RESULT_SCHEMA_VERSION)
    high_payload["scope"] = scope
    high_payload["updated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    high_by_id = {
        str(item.get("composite_id")): item
        for item in high_payload.get("high_level_incidents", [])
        if isinstance(item, dict) and item.get("composite_id")
    }
    for comp in composites:
        comp_item = _composition_dict(comp)
        comp_id = str(comp_item.get("composite_id") or comp_item.get("id") or "")
        if not comp_id:
            continue
        high_by_id[comp_id] = _merge_high_level_result(high_by_id.get(comp_id, {}), comp, edges, report_time=report_time)
    high_payload["num_high_level_incidents"] = len(high_by_id)
    high_payload["high_level_incidents"] = sorted(
        high_by_id.values(),
        key=lambda item: (str(item.get("time_first_composed") or ""), str(item.get("composite_id") or "")),
    )
    high_payload["composition_reasoning"] = _composition_reasoning_summary(incident_composition_tracker)
    _write_json_atomic(high_path, high_payload)

    timing_path = result_dir / RESULT_TIMING_FILENAME
    timing_payload = _read_json_object_if_exists(timing_path)
    timing_payload = _update_timing_result(timing_payload, report=report, output=output, scope=scope)
    _write_json_atomic(timing_path, timing_payload)


def finalize_timing_result(
    *,
    result_dir: Path,
    scope: Dict[str, Any],
    wall_clock_seconds: Optional[float],
    reports_sent: Any = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Record incident-level wall-clock runtime in timing.json.

    Per-report timing is accumulated during normal result export.  This finalizer
    runs on incident_end so timing.json also contains the true wall-clock time
    for the whole incident run, including fixed per-incident overhead and any
    time spent between report ACKs.
    """
    result_dir.mkdir(parents=True, exist_ok=True)
    timing_path = result_dir / RESULT_TIMING_FILENAME
    payload = _read_json_object_if_exists(timing_path)
    payload.setdefault("schema_version", RESULT_SCHEMA_VERSION)
    payload["scope"] = scope
    payload["updated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    if reports_sent is not None:
        try:
            payload["reports_sent"] = int(reports_sent)
        except (TypeError, ValueError):
            payload["reports_sent"] = reports_sent
    if wall_clock_seconds is not None:
        seconds = max(0.0, float(wall_clock_seconds))
        payload["incident_wall_clock_seconds"] = round(seconds, 6)
        try:
            n_reports = int(payload.get("reports_sent") or payload.get("num_observations") or 0)
        except (TypeError, ValueError):
            n_reports = 0
        if n_reports > 0 and seconds > 0:
            payload["incident_wall_clock_reports_per_second"] = round(n_reports / seconds, 6)
            payload["incident_wall_clock_reports_per_minute"] = round(60.0 * n_reports / seconds, 6)
            payload["incident_wall_clock_seconds_per_100_reports"] = round(100.0 * seconds / n_reports, 6)
    if extra:
        payload.setdefault("incident_wall_clock_metadata", {}).update(extra)
    _write_json_atomic(timing_path, payload)


def ensure_empty_result_summaries(
    *,
    result_dir: Path,
    scope: Dict[str, Any],
) -> None:
    """Ensure zero-report runs still have final low/high-level result files.

    export_result_summaries() is normally called after processing at least one
    report.  Coverage-smoke "none" runs intentionally emit zero reports, so the
    per-report export path never runs.  The evaluator still expects valid empty
    low_level_results.json and high_level_results.json files; write them here
    without overwriting existing valid artifacts.
    """
    result_dir.mkdir(parents=True, exist_ok=True)
    updated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    low_path = result_dir / RESULT_LOW_LEVEL_FILENAME
    if not _json_file_exists_and_valid(low_path):
        _write_json_atomic(low_path, {
            "schema_version": RESULT_SCHEMA_VERSION,
            "scope": scope,
            "updated_at": updated_at,
            "num_low_level_incidents": 0,
            "low_level_incidents": [],
        })

    high_path = result_dir / RESULT_HIGH_LEVEL_FILENAME
    if not _json_file_exists_and_valid(high_path):
        _write_json_atomic(high_path, {
            "schema_version": RESULT_SCHEMA_VERSION,
            "scope": scope,
            "updated_at": updated_at,
            "num_high_level_incidents": 0,
            "high_level_incidents": [],
            "composition_reasoning": {
                "enabled": False,
                "reason": "zero_report_run_no_composition_state",
            },
        })


# ---------------------------------------------------------------------------
# Baseline visualization helpers
# ---------------------------------------------------------------------------

def _baseline_prediction_center_radius(prediction: Dict[str, Any]) -> Tuple[Optional[Tuple[float, float]], float, List[Dict[str, Any]]]:
    """Return center/radius/support points for a baseline prediction record.

    Observation-stream baselines export the canonical affected_region as a
    point-buffer/point-union summary rather than IncidentPrediction source-cell
    records.  For visualization, convert that representation back into grid
    cells on the server's configured grid.
    """
    affected = prediction.get("affected_region") if isinstance(prediction.get("affected_region"), dict) else {}
    support_points = [p for p in _as_list(affected.get("support_points")) if isinstance(p, dict)]

    center_obj = affected.get("center") if isinstance(affected.get("center"), dict) else {}
    center: Optional[Tuple[float, float]] = None
    try:
        lat = center_obj.get("latitude", center_obj.get("lat"))
        lon = center_obj.get("longitude", center_obj.get("lon"))
        if lat is not None and lon is not None:
            center = (float(lat), float(lon))
    except (TypeError, ValueError):
        center = None

    if center is None and support_points:
        lats: List[float] = []
        lons: List[float] = []
        weights: List[float] = []
        for point in support_points:
            try:
                lat = point.get("latitude", point.get("lat"))
                lon = point.get("longitude", point.get("lon"))
                if lat is None or lon is None:
                    continue
                lats.append(float(lat))
                lons.append(float(lon))
                weights.append(max(0.001, float(point.get("score", 1.0) or 1.0)))
            except (TypeError, ValueError):
                continue
        if lats:
            total = sum(weights) or len(weights)
            center = (sum(lat * w for lat, w in zip(lats, weights)) / total, sum(lon * w for lon, w in zip(lons, weights)) / total)

    radius_km = 1.0
    try:
        if affected.get("radius_km") is not None:
            radius_km = max(0.05, float(affected.get("radius_km")))
    except (TypeError, ValueError):
        radius_km = 1.0

    # If the baseline stored multiple support points but a tiny/no radius, make
    # the buffer cover at least the observed spatial spread.
    if center is not None and support_points:
        max_dist = 0.0
        for point in support_points:
            try:
                lat = point.get("latitude", point.get("lat"))
                lon = point.get("longitude", point.get("lon"))
                if lat is None or lon is None:
                    continue
                # Local haversine implementation to avoid importing baseline internals here.
                r = 6371.0
                phi1, phi2 = math.radians(center[0]), math.radians(float(lat))
                d_phi = math.radians(float(lat) - center[0])
                d_lam = math.radians(float(lon) - center[1])
                a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2.0) ** 2
                dist = 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
                max_dist = max(max_dist, dist)
            except (TypeError, ValueError):
                continue
        radius_km = max(radius_km, max_dist + max(0.25, radius_km * 0.1))

    return center, radius_km, support_points


def _baseline_prediction_cells(
    prediction: Dict[str, Any],
    *,
    grid_config: Optional[Any],
    max_cells_per_prediction: int,
) -> List[Dict[str, Any]]:
    """Convert one baseline prediction to display grid cells."""
    affected = prediction.get("affected_region") if isinstance(prediction.get("affected_region"), dict) else {}

    # Prefer explicit grid-cell style regions if a baseline later emits them.
    explicit_cells = affected.get("cells") or affected.get("grid_cells") or prediction.get("cells")
    if isinstance(explicit_cells, list):
        cells = [c for c in explicit_cells if isinstance(c, dict) and c.get("i") is not None and c.get("j") is not None]
        if cells:
            return cells[:max_cells_per_prediction]

    center, radius_km, support_points = _baseline_prediction_center_radius(prediction)
    if grid_config is None or center is None:
        return []

    cells: List[Dict[str, Any]] = []
    cells_within_radius = getattr(grid_config, "cells_within_radius", None)
    if callable(cells_within_radius):
        try:
            cells = list(cells_within_radius(center[0], center[1], radius_km, max_cells=max_cells_per_prediction))
        except Exception:
            cells = []

    if not cells:
        try:
            if hasattr(grid_config, "contains") and not grid_config.contains(center[0], center[1]):
                return []
            i, j = grid_config.latlon_to_index(center[0], center[1], clamp=True)
            lat, lon = grid_config.cell_center_latlon(i, j)
            cells = [{"i": i, "j": j, "cell_id": f"{i}_{j}", "latitude": lat, "longitude": lon, "distance_km": 0.0}]
        except Exception:
            cells = []

    # Make the filled area visually coherent.  Coverage decreases with distance
    # from the baseline prediction center but remains visible at the edge.
    for cell in cells:
        try:
            dist = float(cell.get("distance_km", 0.0) or 0.0)
            cell["coverage_normalized"] = max(0.35, min(1.0, 1.0 - dist / max(radius_km, 1e-6)))
            cell.setdefault("coverage", cell["coverage_normalized"])
        except Exception:
            cell.setdefault("coverage_normalized", 1.0)
    return cells[:max_cells_per_prediction]


def highlight_baseline_incident_predictions(
    grid_server: Optional[Any],
    predictions: Sequence[Dict[str, Any]],
    *,
    grid_config: Optional[Any],
    layer_name: str,
    visible: bool,
    cell_km: float,
    max_predictions: int = 80,
    max_cells_per_prediction: int = 40,
    color: str = "white",
) -> Optional[Dict[str, Any]]:
    """Render observation-stream baseline predictions on the normal prediction layer.

    This mirrors IncidentLens' low-level prediction visualization by replacing
    the prediction layer with white cells derived from each baseline prediction's
    affected_region point-buffer summary.
    """
    if grid_server is None:
        return None
    selected = [p for p in predictions if isinstance(p, dict)]
    selected.sort(key=lambda p: float(p.get("confidence") or 0.0), reverse=True)
    selected = selected[: max(0, int(max_predictions))]

    points: List[Dict[str, Any]] = []
    for prediction in selected:
        cells = _baseline_prediction_cells(
            prediction,
            grid_config=grid_config,
            max_cells_per_prediction=max_cells_per_prediction,
        )
        confidence = max(0.0, min(1.0, float(prediction.get("confidence") or 0.0)))
        base_intensity = 55 + int(round(40.0 * confidence))
        for idx, cell in enumerate(cells):
            try:
                i = int(cell.get("i"))
                j = int(cell.get("j"))
            except (TypeError, ValueError):
                continue
            coverage = max(0.0, min(1.0, float(cell.get("coverage_normalized", cell.get("coverage", 1.0)) or 1.0)))
            intensity = max(1, min(100, int(round(base_intensity * max(0.35, coverage)))))
            pred_id = str(prediction.get("prediction_id") or prediction.get("pred_id") or "")
            text = (
                f"baseline prediction: {prediction.get('incident_type')}\n"
                f"method={prediction.get('method') or prediction.get('baseline_name')}\n"
                f"state={prediction.get('state', 'active')}\n"
                f"confidence={confidence:.3f}\n"
                f"start={prediction.get('start_time') or (prediction.get('active_interval') or {}).get('start')}\n"
                f"prediction={pred_id[:8]}"
            )
            points.append({
                "i": i,
                "j": j,
                "color_intensity": intensity,
                "color": color,
                "text": text,
                "data": prediction,
            })

    payload = {
        "layer_name": layer_name,
        "cell_km": float(cell_km),
        "data": points,
        "visible": bool(visible),
    }
    if hasattr(grid_server, "replace_layer_points"):
        return grid_server.replace_layer_points(payload)  # type: ignore[attr-defined]
    if hasattr(grid_server, "_request_json"):
        try:
            return grid_server._request_json("POST", "/highlight_batch_replace", payload)  # type: ignore[attr-defined]
        except Exception:
            try:
                grid_server._request_json("POST", "/grid/clear_layer", {"layer_name": layer_name, "visible": bool(visible)})  # type: ignore[attr-defined]
                if points:
                    return grid_server._request_json("POST", "/highlight_batch_direct", payload)  # type: ignore[attr-defined]
                return {"status": "ok", "layer_name": layer_name, "num_cells": 0}
            except Exception:
                raise
    return None


def truncate_path_if_exists(path: Optional[str | Path]) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()


def reset_pipeline_state_for_incident(
    *,
    hypothesis_manager: Optional[HypothesisManager],
    incident_cluster_tracker: Optional[Any],
    incident_prediction_tracker: Optional[Any],
    incident_composition_tracker: Optional[Any],
    anomaly_detector: Optional[Any],
) -> None:
    """Clear mutable online state so each incident folder is an independent trial."""
    if hypothesis_manager is not None and hasattr(hypothesis_manager, "active_particles"):
        try:
            hypothesis_manager.active_particles.clear()
        except Exception:
            pass

    for tracker in [incident_cluster_tracker, incident_prediction_tracker, incident_composition_tracker]:
        if tracker is None:
            continue
        for attr in [
            "candidates", "candidate_incidents", "active_candidates", "visible_candidate_ids",
            "predictions", "active_predictions", "records", "memory", "state",
            "rejected_cluster_memory", "last_sampling_metadata", "last_pruning_payload", "last_prediction_payload",
        ]:
            value = getattr(tracker, attr, None)
            if isinstance(value, dict) or isinstance(value, list) or isinstance(value, set):
                try:
                    value.clear()
                except Exception:
                    pass
            elif hasattr(value, "records") and isinstance(getattr(value, "records", None), dict):
                try:
                    value.records.clear()
                except Exception:
                    pass
        reset_fn = getattr(tracker, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass

    # Keep text/image models loaded but reset online time-series state if present.
    if anomaly_detector is not None:
        reset = getattr(anomaly_detector, "reset", None) or getattr(anomaly_detector, "reset_state", None)
        if callable(reset):
            try:
                reset()
                return
            except Exception:
                pass
        timeseries = getattr(anomaly_detector, "timeseries", None)
        if timeseries is not None:
            states = getattr(timeseries, "states", None)
            if isinstance(states, dict):
                try:
                    states.clear()
                except Exception:
                    pass


def clear_dynamic_layers_for_incident(
    *,
    grid_server: Optional[Any],
    hypothesis_layer_name: str,
    incident_cluster_layer_name: str,
    incident_prediction_layer_name: str,
    incident_prediction_coverage_layer_name: str,
    high_level_incident_prediction_layer_name: str,
    incident_composition_layer_name: str,
    preserve_incident_prediction_layers: bool = False,
) -> None:
    """Reset grid-server dynamic layers before each incident experiment.

    Prefer the server's /grid/clear_visualization endpoint so ground-truth,
    sensor-observation, hypothesis, cluster, and prediction layers from the
    previous incident disappear together while static context layers such as
    population/elevation/buildings/roads are preserved for source constraints.
    Fall back to clearing known dynamic layers individually for older servers.
    """
    if grid_server is None:
        return
    # If sticky incident predictions should survive incident boundaries, avoid
    # the broad /grid/clear_visualization endpoint because it clears every
    # non-static dynamic layer on the server, including prediction layers.
    if not preserve_incident_prediction_layers:
        try:
            result = grid_server.clear_visualization(preserve_static_layers=True)
            log(
                "Cleared grid visualization for new incident: "
                f"removed_layers={result.get('removed_layers', [])}, "
                f"preserved_layers={result.get('preserved_layers', [])}."
            )
            return
        except Exception as exc:
            log(f"WARNING: /grid/clear_visualization failed before incident reset: {exc}")

    prediction_layers_to_preserve = {
        incident_prediction_layer_name,
        incident_prediction_coverage_layer_name,
        high_level_incident_prediction_layer_name,
    } if preserve_incident_prediction_layers else set()

    for layer_name, visible in [
        (hypothesis_layer_name, True),
        (incident_cluster_layer_name, False),
        (incident_prediction_layer_name, True),
        (incident_prediction_coverage_layer_name, False),
        (high_level_incident_prediction_layer_name, False),
        (incident_composition_layer_name, False),
        ("ground_truth", False),
        ("sensor_observations", True),
    ]:
        if layer_name in prediction_layers_to_preserve:
            continue
        try:
            grid_server.clear_layer(layer_name, visible=visible)
        except Exception:
            pass


def build_incident_observation_cache(
    *,
    base_cache_dir: Optional[str | Path],
    context: Optional[Dict[str, Any]],
    enabled: bool,
    read: bool,
    write: bool,
    namespace: str,
    incident_specific: bool,
    fallback_cache: Optional[ObservationModelCache],
    path_aliases: Optional[Sequence[Any]] = None,
    extra_base_cache_dirs: Optional[Sequence[str | Path]] = None,
) -> Optional[ObservationModelCache]:
    if not enabled:
        return None
    if not incident_specific or context is None or base_cache_dir is None:
        return fallback_cache
    cache_subdir = cache_subdir_from_context(context)
    cache_dir = Path(base_cache_dir) / cache_subdir
    extra_cache_dirs = [Path(base_dir) / cache_subdir for base_dir in (extra_base_cache_dirs or [])]
    return ObservationModelCache(
        cache_dir,
        enabled=enabled,
        read=read,
        write=write,
        namespace=namespace,
        path_aliases=path_aliases,
        extra_cache_dirs=extra_cache_dirs,
    )

# ---------------------------------------------------------------------------
# Optional report/ground-truth visualization
# ---------------------------------------------------------------------------

_VISUALIZATION_HELPERS_CACHE: Optional[Tuple[Any, Any, Any, Any]] = None
_VISUALIZATION_HELPERS_IMPORT_FAILED = False


def import_synthetic_visualization_helpers() -> Optional[Tuple[Any, Any, Any, Any]]:
    """Import visualization helpers shared with synthetic_emitter.py.

    The full pipeline can display synthetic ground truth and report locations even
    when the emitter is only responsible for socket streaming.  These helpers are
    intentionally optional: if the project layout does not include
    synthetic_emitter.py or visualization.geo_tools.py, the detection pipeline
    continues to run and only logs a warning.
    """
    global _VISUALIZATION_HELPERS_CACHE, _VISUALIZATION_HELPERS_IMPORT_FAILED
    if _VISUALIZATION_HELPERS_CACHE is not None:
        return _VISUALIZATION_HELPERS_CACHE
    if _VISUALIZATION_HELPERS_IMPORT_FAILED:
        return None

    errors: List[str] = []
    for module_name in ("evaluation.synthetic_emitter", "synthetic_emitter"):
        try:
            module = __import__(
                module_name,
                fromlist=[
                    "display_ground_truth_for_step",
                    "display_sensor_observation_location",
                    "extract_report_step",
                    "extract_report_incident_id",
                ],
            )
            _VISUALIZATION_HELPERS_CACHE = (
                module.display_ground_truth_for_step,
                module.display_sensor_observation_location,
                module.extract_report_step,
                module.extract_report_incident_id,
            )
            return _VISUALIZATION_HELPERS_CACHE
        except Exception as exc:
            errors.append(f"{module_name}: {exc!r}")

    _VISUALIZATION_HELPERS_IMPORT_FAILED = True
    log("WARNING: synthetic visualization helpers are unavailable; " + "; ".join(errors))
    return None


def _visualization_input_folder(report: Dict[str, Any], context: Optional[Dict[str, Any]]) -> Optional[Path]:
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    candidates = [
        metadata.get("incident_run_folder_resolved"),
        metadata.get("incident_run_folder"),
        metadata.get("simulator_run_folder_resolved"),
        metadata.get("simulator_run_folder"),
        (context or {}).get("incident_folder_resolved"),
        (context or {}).get("incident_folder"),
    ]
    for value in candidates:
        if value:
            return Path(str(value))
    return None


def _grid_bounds_from_config(grid_config: Optional[Any]) -> Optional[Dict[str, float]]:
    """Extract lat/lon bounds from a GridConfig-like object or mapping."""
    if grid_config is None:
        return None

    def get_value(name: str) -> Any:
        if isinstance(grid_config, dict):
            return grid_config.get(name)
        return getattr(grid_config, name, None)

    try:
        return {
            "lat_min": float(get_value("lat_min")),
            "lon_min": float(get_value("lon_min")),
            "lat_max": float(get_value("lat_max")),
            "lon_max": float(get_value("lon_max")),
        }
    except Exception:
        return None


def _bbox_within_grid_bounds(bbox: Dict[str, float], bounds: Dict[str, float], *, tolerance_deg: float = 1e-9) -> bool:
    """Return True only if every part of bbox is inside the configured grid."""
    return (
        bbox["lat_min"] >= bounds["lat_min"] - tolerance_deg
        and bbox["lat_max"] <= bounds["lat_max"] + tolerance_deg
        and bbox["lon_min"] >= bounds["lon_min"] - tolerance_deg
        and bbox["lon_max"] <= bounds["lon_max"] + tolerance_deg
    )


def _geojson_lon_lat_points(value: Any) -> List[Tuple[float, float]]:
    """Best-effort extraction of GeoJSON lon/lat coordinate pairs."""
    points: List[Tuple[float, float]] = []

    def walk(node: Any) -> None:
        if not isinstance(node, (list, tuple)):
            return
        if (
            len(node) >= 2
            and isinstance(node[0], (int, float))
            and isinstance(node[1], (int, float))
        ):
            lon = float(node[0])
            lat = float(node[1])
            if math.isfinite(lat) and math.isfinite(lon):
                points.append((lon, lat))
            return
        for child in node:
            walk(child)

    if isinstance(value, dict):
        geom_type = str(value.get("type") or "").lower()
        if geom_type == "geometrycollection":
            for geom in value.get("geometries") or []:
                points.extend(_geojson_lon_lat_points(geom))
        else:
            walk(value.get("coordinates"))
    return points


def _ground_truth_locations_for_bounds(gt_data: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Small local mirror of synthetic_emitter.iter_ground_truth_locations."""
    locations: List[Tuple[str, Dict[str, Any]]] = []
    incident_region = gt_data.get("incident_region")
    if isinstance(incident_region, dict):
        name = (
            incident_region.get("name")
            or incident_region.get("location_name")
            or incident_region.get("query")
            or incident_region.get("place")
            or "incident_region"
        )
        return [(str(name), incident_region)]

    raw_locations = gt_data.get("locations", {})
    if isinstance(raw_locations, dict):
        for location_name, location_data in raw_locations.items():
            if not location_name:
                continue
            if isinstance(location_data, dict):
                locations.append((str(location_name), location_data))
            else:
                locations.append((str(location_name), {"value": location_data}))
    elif isinstance(raw_locations, list):
        for idx, item in enumerate(raw_locations):
            if not isinstance(item, dict):
                continue
            name = item.get("location_name") or item.get("name") or item.get("query") or item.get("place")
            if name:
                locations.append((str(name), item))
    return locations


def _resolve_ground_truth_json_path(
    input_folder: str | Path,
    step: Any,
    *,
    incident_id: Optional[str] = None,
    ground_truth_folder: Optional[str | Path] = None,
    filename_template: Optional[str] = None,
) -> Optional[Path]:
    """Find the ground-truth JSON path without importing the synthetic emitter."""
    input_folder = Path(input_folder)
    search_folder = Path(ground_truth_folder) if ground_truth_folder is not None else input_folder
    step_text = str(step)
    candidates: List[Path] = []

    if filename_template:
        try:
            candidates.append(search_folder / filename_template.format(
                incident_id=incident_id or "",
                step=step_text,
            ))
        except Exception:
            pass

    if incident_id:
        candidates.extend([
            search_folder / f"{incident_id}_gt_{step_text}.json",
            search_folder / f"{incident_id}_gt_step{step_text}.json",
            search_folder / f"{incident_id}_step{step_text}_gt.json",
        ])

    candidates.extend([
        search_folder / f"gt_{step_text}.json",
        search_folder / f"gt_step{step_text}.json",
        search_folder / f"step{step_text}_gt.json",
    ])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    step_token_re = re.compile(rf"(?:^|[_\-]|step){re.escape(step_text)}(?:$|[_.\-)])")
    glob_patterns: List[str] = []
    if incident_id:
        glob_patterns.extend([
            f"{incident_id}*gt*{step_text}*.json",
            f"{incident_id}*step*{step_text}*.json",
        ])
    glob_patterns.extend([
        f"*gt*{step_text}*.json",
        f"*step*{step_text}*gt*.json",
    ])

    seen: set[Path] = set()
    matches: List[Path] = []
    for pattern in glob_patterns:
        for match in search_folder.glob(pattern):
            if match in seen or not match.is_file():
                continue
            seen.add(match)
            name = match.stem
            if step_token_re.search(name) or f"gt_{step_text}" in name or f"step{step_text}" in name:
                matches.append(match)

    if matches:
        matches.sort(key=lambda p: (
            0 if incident_id and incident_id in p.name else 1,
            len(p.name),
            p.name,
        ))
        return matches[0]
    return None


def _ground_truth_bbox_from_file(gt_path: Path) -> Optional[Dict[str, float]]:
    """Return bbox for GT geometry/representative points, or None if unknown."""
    try:
        with gt_path.open("r", encoding="utf-8") as infile:
            gt_data = json.load(infile)
    except Exception as exc:
        log(f"WARNING: could not read ground-truth JSON for bounds check {gt_path}: {exc}")
        return None
    if not isinstance(gt_data, dict):
        return None

    lat_values: List[float] = []
    lon_values: List[float] = []
    for _location_name, location_data in _ground_truth_locations_for_bounds(gt_data):
        if not isinstance(location_data, dict):
            continue
        for lon, lat in _geojson_lon_lat_points(location_data.get("geometry_geojson")):
            lon_values.append(lon)
            lat_values.append(lat)

        # Fallback for older GT files that expose only representative points.
        for lat_key, lon_key in [
            ("representative_latitude", "representative_longitude"),
            ("latitude", "longitude"),
            ("lat", "lon"),
        ]:
            lat_raw = location_data.get(lat_key)
            lon_raw = location_data.get(lon_key)
            if lat_raw is None or lon_raw is None:
                continue
            try:
                lat = float(lat_raw)
                lon = float(lon_raw)
            except Exception:
                continue
            if math.isfinite(lat) and math.isfinite(lon):
                lat_values.append(lat)
                lon_values.append(lon)

    if not lat_values or not lon_values:
        return None

    return {
        "lat_min": min(lat_values),
        "lat_max": max(lat_values),
        "lon_min": min(lon_values),
        "lon_max": max(lon_values),
    }


def _hide_layers_best_effort(grid_server: Optional[Any], layer_names: Sequence[str]) -> None:
    """Hide stale visualization layers without making detection depend on the map."""
    if grid_server is None:
        return
    for layer_name in list(layer_names or []):
        try:
            if hasattr(grid_server, "_request_json"):
                grid_server._request_json(  # type: ignore[attr-defined]
                    "POST",
                    "/grid/layer_visibility",
                    {"layer_name": str(layer_name), "visible": False},
                )
        except Exception as exc:
            log(f"WARNING: could not hide previous layer {layer_name!r}: {exc}")


def _visualization_server_available(
    grid_server: Optional[Any],
    state: Dict[str, Any],
    *,
    reason: str,
) -> bool:
    """Return False when the map server is absent/unreachable, with one warning.

    display_ground_truth_for_step() uses HTTP helpers internally.  If the server
    was not available at startup, calling those helpers only produces repeated
    connection-refused warnings, so skip display-side work entirely.
    """
    if grid_server is None:
        key = "warned_no_grid_server_for_visualization"
        if not state.get(key):
            log(
                "WARNING: skipping report/ground-truth visualization because the grid "
                "server client is unavailable. Start detection/server.py on port 8000 "
                "or disable DISPLAY_SYNTHETIC_GROUND_TRUTH/DISPLAY_SENSOR_OBSERVATIONS."
            )
            state[key] = True
        return False

    if state.get("visualization_server_unavailable"):
        return False

    if hasattr(grid_server, "_request_json"):
        try:
            grid_server._request_json("GET", "/config")  # type: ignore[attr-defined]
            return True
        except Exception as exc:
            if not state.get("warned_visualization_server_unavailable"):
                log(
                    f"WARNING: skipping visualization because grid server is not reachable "
                    f"during {reason}: {exc}"
                )
                state["warned_visualization_server_unavailable"] = True
            state["visualization_server_unavailable"] = True
            return False

    return True


def _ground_truth_display_allowed_by_grid_bounds(
    *,
    input_folder: Path,
    step: Any,
    incident_id: Optional[str],
    filename_template: Optional[str],
    grid_config: Optional[Any],
    state: Dict[str, Any],
    grid_server: Optional[Any],
) -> bool:
    """Skip GT display when the GT bbox is not fully inside the visualization grid."""
    bounds = _grid_bounds_from_config(grid_config)
    if bounds is None:
        return True

    gt_path = _resolve_ground_truth_json_path(
        input_folder,
        step,
        incident_id=incident_id,
        ground_truth_folder=input_folder,
        filename_template=filename_template,
    )
    if gt_path is None:
        return True

    bbox = _ground_truth_bbox_from_file(gt_path)
    if bbox is None:
        return True

    if _bbox_within_grid_bounds(bbox, bounds):
        return True

    log(
        "WARNING: skipping ground-truth display because GT bounds are outside "
        f"the visualization grid. step={step!r}, gt_file={gt_path}, "
        f"gt_bbox={bbox}, grid_bounds={bounds}"
    )
    _hide_layers_best_effort(grid_server, state.get("active_ground_truth_layers", []))
    state["active_ground_truth_layers"] = []
    return False



def display_report_visualization(
    report: Dict[str, Any],
    *,
    context: Optional[Dict[str, Any]],
    state: Dict[str, Any],
    grid_server: Optional[Any] = None,
    grid_config: Optional[Any] = None,
    display_sensor_observations: bool,
    sensor_observation_layer_name: str,
    sensor_observation_cell_km: float,
    sensor_observation_color: str,
    sensor_observation_color_intensity: int,
    sensor_observation_visible: bool,
    display_ground_truth: bool,
    ground_truth_filename_template: Optional[str],
    ground_truth_cell_km: float,
    ground_truth_layer_prefix: str,
    ground_truth_color: str,
    ground_truth_color_intensity: int,
    ground_truth_visible: bool,
) -> None:
    """Best-effort visualization of one synthetic report and its GT step.

    Visualization failures should never block ACKs or downstream detection, so
    all exceptions are caught and logged.
    """
    if not display_sensor_observations and not display_ground_truth:
        return

    if not _visualization_server_available(
        grid_server,
        state,
        reason="display_report_visualization",
    ):
        return

    helpers = import_synthetic_visualization_helpers()
    if helpers is None:
        return
    display_ground_truth_for_step, display_sensor_observation_location, extract_report_step, extract_report_incident_id = helpers

    if display_ground_truth:
        step = None
        try:
            step = extract_report_step(report)
        except Exception as exc:
            log(f"WARNING: could not extract simulator step for ground-truth display: {exc}")
        if step is not None and step != state.get("last_ground_truth_step"):
            input_folder = _visualization_input_folder(report, context)
            if input_folder is None:
                log(f"WARNING: cannot display ground truth for step {step!r}; no simulator folder found in report/context.")
            else:
                try:
                    incident_id_for_gt = extract_report_incident_id(report)
                    if _ground_truth_display_allowed_by_grid_bounds(
                        input_folder=input_folder,
                        step=step,
                        incident_id=incident_id_for_gt,
                        filename_template=ground_truth_filename_template,
                        grid_config=grid_config,
                        state=state,
                        grid_server=grid_server,
                    ):
                        geo_manager, active_layers = display_ground_truth_for_step(
                            input_folder,
                            step,
                            incident_id=incident_id_for_gt,
                            geo_manager=state.get("geo_manager"),
                            ground_truth_folder=input_folder,
                            filename_template=ground_truth_filename_template,
                            layer_prefix=ground_truth_layer_prefix,
                            cell_km=ground_truth_cell_km,
                            color=ground_truth_color,
                            color_intensity=ground_truth_color_intensity,
                            visible=ground_truth_visible,
                            previous_layer_names=state.get("active_ground_truth_layers", []),
                        )
                        state["geo_manager"] = geo_manager
                        state["active_ground_truth_layers"] = active_layers
                except Exception as exc:
                    log(f"WARNING: failed to display ground truth for step {step!r}: {exc}")
            state["last_ground_truth_step"] = step

    if display_sensor_observations:
        try:
            display_sensor_observation_location(
                report,
                layer_name=sensor_observation_layer_name,
                cell_km=sensor_observation_cell_km,
                color=sensor_observation_color,
                color_intensity=sensor_observation_color_intensity,
                visible=sensor_observation_visible,
            )
        except Exception as exc:
            log(f"WARNING: failed to display sensor observation location for report {report.get('report_id')!r}: {exc}")

def process_one_report(
    report: Dict[str, Any],
    *,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    model_backend: str,
    observation_backend: Optional[Any],
    anomaly_detector: Optional[Any],
    enable_anomaly_preprocessing: bool,
    anomaly_min_score_for_heavy_model: float,
    anomaly_min_effect_score: float,
    anomaly_min_incident_score: float,
    anomaly_skip_low_relevance: bool,
    anomaly_merge_candidates: bool,
    observation_cache: Optional[ObservationModelCache],
    observation_cache_config: Optional[Dict[str, Any]],
    enable_hypothesis_aware_observation: bool,
    hypothesis_observation_coverage_threshold: float,
    hypothesis_observation_max_particles_to_check: int,
    hypothesis_observation_use_resolved_location: bool,
    observation_output_handle: Optional[Any],
    print_observation_outputs: bool,
    enable_hypothesis_proposal: bool,
    hypothesis_manager: Optional[HypothesisManager],
    particles_output_path: Optional[str | Path],
    active_set_output_path: Optional[str | Path],
    particle_log_mode: str,
    particle_log_sample_limit: int,
    grid_server: Optional[Any],
    hypothesis_layer_name: str,
    hypothesis_layer_visible: bool,
    max_active_particles: int,
    proposal_kwargs: Dict[str, Any],
    enable_hypothesis_evaluation: bool,
    hypothesis_evaluator: Optional[HypothesisEvaluator],
    evaluation_output_path: Optional[str | Path],
    spatially_distribute_particles: bool,
    enable_incident_clustering: bool,
    incident_cluster_tracker: Optional[Any],
    candidate_incidents_output_path: Optional[str | Path],
    candidate_incidents_state_path: Optional[str | Path],
    incident_cluster_layer_name: str,
    incident_cluster_layer_visible: bool,
    max_cluster_display_cells_per_candidate: int,
    enable_incident_prediction: bool,
    run_incident_prediction_this_observation: bool,
    incident_prediction_skipped_reason: Optional[str],
    incident_prediction_tracker: Optional[Any],
    incident_predictions_output_path: Optional[str | Path],
    incident_predictions_state_path: Optional[str | Path],
    incident_prediction_layer_name: str,
    incident_prediction_layer_visible: bool,
    incident_prediction_coverage_layer_name: str,
    incident_prediction_coverage_layer_visible: bool,
    high_level_incident_prediction_layer_name: str,
    high_level_incident_prediction_layer_visible: bool,
    enable_incident_composition: bool,
    incident_composition_tracker: Optional[Any],
    incident_compositions_output_path: Optional[str | Path],
    incident_compositions_state_path: Optional[str | Path],
    incident_composition_layer_name: str,
    incident_composition_layer_visible: bool,
    max_composition_display_cells_per_record: int,
    max_prediction_display_cells_per_record: int,
    max_prediction_coverage_display_cells_per_record: int,
    observation_history: Optional[Sequence[Dict[str, Any]]] = None,
    enable_bounded_retrospective_scoring: bool = True,
    retrospective_lookback_hours: float = 3.0,
    retrospective_max_observations: int = 80,
    retrospective_min_predicted_coverage: float = 0.25,
    retrospective_time_decay_hours: Optional[float] = None,
    lazy_negative_retriever: Optional[LazyNegativeObservationCacheRetriever] = None,
    enable_lazy_negative_retrieval: bool = False,
    lazy_negative_max_per_hour: int = 3,
    lazy_negative_max_candidates: int = 20000,
    observation_output_transform: Optional[Any] = None,
) -> Dict[str, Any]:
    _timing: Dict[str, float] = {}
    _total_start = time.perf_counter()

    active_hypotheses_for_observation = []
    hypothesis_default_cell_km = 0.25
    _stage_start = time.perf_counter()
    if enable_hypothesis_aware_observation and hypothesis_manager is not None:
        active_hypotheses_for_observation = hypothesis_manager.active_set()
        grid_config = getattr(hypothesis_manager, "grid_config", None)
        if grid_config is not None and getattr(grid_config, "cell_km", None) is not None:
            try:
                hypothesis_default_cell_km = float(grid_config.cell_km)
            except (TypeError, ValueError):
                hypothesis_default_cell_km = 0.25
    _add_timing(_timing, "hypothesis_context_for_observation", _stage_start)

    observation_output = None
    if observation_cache is not None:
        _stage_start = time.perf_counter()
        observation_output = observation_cache.get(
            report,
            config=observation_cache_config,
        )
        _add_timing(_timing, "observation_cache_lookup", _stage_start)
        if observation_output is not None:
            # Make cache hits explicit in the streamed output/logs even if the
            # cache implementation returns the stored clean observation object
            # without runtime metadata attached.
            model = observation_output.setdefault("model", {})
            if isinstance(model, dict):
                cache_info = model.setdefault("cache", {})
                if isinstance(cache_info, dict):
                    cache_info.setdefault("enabled", True)
                    cache_info.setdefault("status", "hit")
                    cache_info.setdefault("cache_dir", str(getattr(observation_cache, "cache_dir", "")))
                    cache_info.setdefault("namespace", getattr(observation_cache, "namespace", observation_cache_config or ""))

    if observation_output is None:
        _stage_start = time.perf_counter()
        effects, incidents, used_model_name = classify_report(
            report,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            model_backend=model_backend,
            openai_backend=observation_backend,
            anomaly_detector=anomaly_detector,
            enable_anomaly_preprocessing=enable_anomaly_preprocessing,
            anomaly_min_score_for_heavy_model=anomaly_min_score_for_heavy_model,
            anomaly_min_effect_score=anomaly_min_effect_score,
            anomaly_min_incident_score=anomaly_min_incident_score,
            anomaly_skip_low_relevance=anomaly_skip_low_relevance,
            anomaly_merge_candidates=anomaly_merge_candidates,
            active_hypotheses=active_hypotheses_for_observation,
            enable_hypothesis_aware_observation=enable_hypothesis_aware_observation,
            hypothesis_coverage_threshold=hypothesis_observation_coverage_threshold,
            hypothesis_max_particles_to_check=hypothesis_observation_max_particles_to_check,
            hypothesis_default_cell_km=hypothesis_default_cell_km,
            hypothesis_use_resolved_location=hypothesis_observation_use_resolved_location,
        )
        _add_timing(_timing, "observation_model_classify", _stage_start)
        _stage_start = time.perf_counter()
        observation_output = make_observation_model_output(
            report,
            effects,
            incidents,
            model_name=used_model_name,
            openai_backend=observation_backend,
        )
        _add_timing(_timing, "observation_output_build", _stage_start)
        if observation_cache is not None:
            _stage_start = time.perf_counter()
            cache_key = observation_cache.put(
                report,
                observation_output,
                config=observation_cache_config,
            )
            _add_timing(_timing, "observation_cache_write", _stage_start)
            model = observation_output.setdefault("model", {})
            if isinstance(model, dict):
                try:
                    cache_path = str(observation_cache.path_for_key(cache_key, report=report)) if cache_key else None
                except TypeError:
                    cache_path = str(observation_cache.path_for_key(cache_key)) if cache_key else None
                model["cache"] = {
                    "enabled": True,
                    "status": "miss_stored" if cache_key else "miss_not_stored",
                    "cache_key": cache_key,
                    "cache_path": cache_path,
                    "cache_dir": str(observation_cache.cache_dir),
                    "namespace": observation_cache.namespace,
                }

    if callable(observation_output_transform):
        _stage_start = time.perf_counter()
        observation_output = observation_output_transform(observation_output)
        _add_timing(_timing, "observation_output_transform", _stage_start)

    _stage_start = time.perf_counter()
    observation_output = _corrupt_observation_output_if_requested(
        report,
        observation_output,
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
    )
    _add_timing(_timing, "synthetic_corruption_transform", _stage_start)

    # Save/print the observation-model output as the clean interface object.
    _stage_start = time.perf_counter()
    line = json.dumps(observation_output, ensure_ascii=False)
    if print_observation_outputs:
        print(line, flush=True)
    if observation_output_handle is not None:
        observation_output_handle.write(line + "\n")
        observation_output_handle.flush()
    _add_timing(_timing, "observation_output_write", _stage_start)

    evaluation_summary = None
    retrospective_summary = None
    proposed_particles = []
    removed_after_proposal = 0
    proposal_skipped_reason = None
    candidate_incidents = []
    incident_predictions = []
    incident_composites = []
    composition_edges = []
    incident_prediction_ran = False
    incident_prediction_skip_reason = incident_prediction_skipped_reason
    incident_composition_ran = False
    incident_composition_skip_reason: Optional[str] = None

    if enable_hypothesis_proposal:
        if hypothesis_manager is None:
            raise RuntimeError("Hypothesis proposal is enabled, but no HypothesisManager was initialized.")

        # First: evaluate existing hypotheses against this new observation.
        # This avoids double-counting the same observation against brand-new
        # particles proposed from that observation.
        if enable_hypothesis_evaluation and hypothesis_evaluator is not None:
            _stage_start = time.perf_counter()
            evaluation_summary = hypothesis_evaluator.evaluate_and_maintain(
                hypothesis_manager,
                observation_output,
                max_active_particles=max_active_particles,
                spatially_distribute_particles=spatially_distribute_particles,
            )
            _add_timing(_timing, "hypothesis_evaluation", _stage_start)
            if evaluation_output_path is not None:
                _stage_start = time.perf_counter()
                write_evaluation_summary_jsonl(evaluation_output_path, evaluation_summary)
                _add_timing(_timing, "hypothesis_evaluation_write", _stage_start)

        # Second: propose new particles seeded by this observation.
        # Some contextual sources, especially weather, are support-only: they
        # can update existing hypotheses above but should never birth particles.
        support_only_sensor_types = proposal_kwargs.get(
            "support_only_sensor_types",
            DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES,
        )
        if is_support_only_proposal_source(observation_output, support_only_sensor_types):
            proposal_skipped_reason = "support_only_sensor_type"
            proposed_particles = []
        else:
            _stage_start = time.perf_counter()
            proposed_particles = hypothesis_manager.update(observation_output, **proposal_kwargs)
            _add_timing(_timing, "hypothesis_proposal_birth", _stage_start)

        if (
            enable_bounded_retrospective_scoring
            and proposed_particles
            and enable_hypothesis_evaluation
            and hypothesis_evaluator is not None
        ):
            retrospective_history: List[Dict[str, Any]] = list(observation_history or [])
            lazy_negative_summary: Optional[Dict[str, Any]] = None
            if (
                enable_lazy_negative_retrieval
                and lazy_negative_retriever is not None
                and observation_output_is_real_data(observation_output)
            ):
                _stage_start = time.perf_counter()
                try:
                    candidate_negatives, retrieval_summary = lazy_negative_retriever.retrieve_candidates(
                        current_observation=observation_output,
                        lookback_hours=retrospective_lookback_hours,
                        max_candidates=lazy_negative_max_candidates,
                    )
                    selector_fn = getattr(hypothesis_evaluator, "select_relevant_negative_observations", None)
                    if callable(selector_fn):
                        selected_negatives, selector_summary = selector_fn(
                            proposed_particles,
                            candidate_negatives,
                            current_observation=observation_output,
                            lookback_hours=retrospective_lookback_hours,
                            max_observations_per_hour=lazy_negative_max_per_hour,
                            min_predicted_coverage=retrospective_min_predicted_coverage,
                            max_total_observations=retrospective_max_observations,
                        )
                    else:
                        selected_negatives, selector_summary = [], {"enabled": False, "reason": "selector_unavailable"}
                    retrospective_history.extend(selected_negatives)
                    lazy_negative_summary = {
                        "enabled": True,
                        "retrieval": retrieval_summary,
                        "selection": selector_summary,
                    }
                except Exception as exc:
                    lazy_negative_summary = {"enabled": True, "error": str(exc)}
                    log(f"WARNING: lazy negative retrieval failed for report {observation_output.get('report_id')}: {exc}")
                _add_timing(_timing, "hypothesis_lazy_negative_retrieval", _stage_start)
                observation_output["hypothesis_lazy_negative_retrieval"] = lazy_negative_summary

            if retrospective_history:
                _stage_start = time.perf_counter()
                retrospective_fn = getattr(hypothesis_evaluator, "evaluate_new_particles_against_history", None)
                if callable(retrospective_fn):
                    retrospective_summary = retrospective_fn(
                        proposed_particles,
                        retrospective_history,
                        current_observation=observation_output,
                        lookback_hours=retrospective_lookback_hours,
                        max_observations=retrospective_max_observations,
                        min_predicted_coverage=retrospective_min_predicted_coverage,
                        time_decay_hours=retrospective_time_decay_hours,
                    )
                _add_timing(_timing, "hypothesis_retrospective_scoring", _stage_start)

        particle_log_mode_norm = str(particle_log_mode or "off").strip().lower()
        if particles_output_path is not None and proposed_particles and particle_log_mode_norm != "off":
            _stage_start = time.perf_counter()
            if particle_log_mode_norm == "full":
                # Full particle serialization is very large and should only be
                # used for targeted debugging, not batch experiments.
                append_jsonl(particles_output_path, (p.to_dict() for p in proposed_particles))
            elif particle_log_mode_norm == "summary":
                append_jsonl(
                    particles_output_path,
                    [
                        _compact_particle_batch_record(
                            proposed_particles,
                            report_id=observation_output.get("report_id"),
                            report_date=observation_output.get("report_date"),
                            max_particle_records=particle_log_sample_limit,
                        )
                    ],
                )
            else:
                observation_output.setdefault("warnings", []).append(
                    f"Unknown particle_log_mode={particle_log_mode!r}; skipped proposed-particle log."
                )
            _add_timing(_timing, "hypothesis_proposal_write", _stage_start)

        # Third: maintain again after adding proposals, so the active set is
        # normalized/pruned/diversified before it is saved or visualized.
        if hypothesis_evaluator is not None:
            _stage_start = time.perf_counter()
            removed_after_proposal = hypothesis_evaluator.maintain(
                hypothesis_manager,
                max_active_particles=max_active_particles,
                spatially_distribute_particles=spatially_distribute_particles,
            )
            _add_timing(_timing, "hypothesis_prune_maintain", _stage_start)

        if active_set_output_path is not None:
            _stage_start = time.perf_counter()
            hypothesis_manager.save_active_set(active_set_output_path)
            _add_timing(_timing, "active_hypotheses_write", _stage_start)

        if grid_server is not None and hypothesis_manager.grid_config is not None:
            # highlight_particles uses replacement semantics when the updated
            # server.py is running, so pruned particles disappear from the map.
            # Visualization is non-critical: if the grid server times out, keep
            # processing and ACK the emitter instead of aborting the experiment.
            _stage_start = time.perf_counter()
            _, viz_exc = safe_visualization_call(
                "visualize_hypotheses",
                grid_server.highlight_particles,
                hypothesis_manager.active_set(),
                layer_name=hypothesis_layer_name,
                cell_km=hypothesis_manager.grid_config.cell_km,
                visible=hypothesis_layer_visible,
                max_particles=max_active_particles,
            )
            _add_timing(_timing, "visualize_hypotheses", _stage_start)
            if viz_exc is not None:
                observation_output.setdefault("visualization_errors", []).append({"stage": "visualize_hypotheses", "error": str(viz_exc)})
            _timing["visualization_total"] = float(_timing.get("visualization_total", 0.0)) + _timing.get("visualize_hypotheses", 0.0)

        if enable_incident_clustering and incident_cluster_tracker is not None:
            # Convert the maintained active hypothesis set H_t into candidate
            # incidents Z_t, then visualize them on a layer above hypotheses.
            _stage_start = time.perf_counter()
            candidate_incidents = incident_cluster_tracker.update(hypothesis_manager.active_set())
            _add_timing(_timing, "incident_clustering_update", _stage_start)
            if candidate_incidents_output_path is not None:
                _stage_start = time.perf_counter()
                append_jsonl(
                    candidate_incidents_output_path,
                    [
                        {
                            "report_id": observation_output.get("report_id"),
                            "report_date": observation_output.get("report_date"),
                            "num_candidates": len(candidate_incidents),
                            "candidates": [c.to_dict() for c in candidate_incidents],
                        }
                    ],
                )
                _add_timing(_timing, "incident_clustering_stream_write", _stage_start)
            if candidate_incidents_state_path is not None:
                _stage_start = time.perf_counter()
                incident_cluster_tracker.save_state(candidate_incidents_state_path)
                _add_timing(_timing, "incident_clustering_state_write", _stage_start)
            if grid_server is not None and hypothesis_manager.grid_config is not None:
                # Replacement semantics remove clusters that are pruned, rejected,
                # or ended, so stale incident overlays do not remain on the map.
                _stage_start = time.perf_counter()
                _, viz_exc = safe_visualization_call(
                    "visualize_clusters",
                    highlight_candidate_incidents,
                    grid_server,
                    incident_cluster_tracker.visible_candidates(),
                    layer_name=incident_cluster_layer_name,
                    cell_km=hypothesis_manager.grid_config.cell_km,
                    visible=incident_cluster_layer_visible,
                    max_cells_per_candidate=max_cluster_display_cells_per_candidate,
                    color="purple",
                )
                _add_timing(_timing, "visualize_clusters", _stage_start)
                if viz_exc is not None:
                    observation_output.setdefault("visualization_errors", []).append({"stage": "visualize_clusters", "error": str(viz_exc)})
                _timing["visualization_total"] = float(_timing.get("visualization_total", 0.0)) + _timing.get("visualize_clusters", 0.0)

        if enable_incident_prediction and incident_prediction_tracker is not None:
            if not run_incident_prediction_this_observation:
                incident_prediction_skip_reason = incident_prediction_skip_reason or "cadence_wait"
                remember_context_fn = getattr(incident_prediction_tracker, "remember_observation_context", None)
                if callable(remember_context_fn):
                    try:
                        remember_context_fn(observation_output)
                    except Exception as exc:
                        log(f"WARNING: incident prediction context memory update failed: {exc}")
                if hasattr(incident_prediction_tracker, "visible_predictions"):
                    try:
                        incident_predictions = list(incident_prediction_tracker.visible_predictions())
                    except Exception:
                        incident_predictions = []
                incident_composition_skip_reason = "prediction_skipped"
                if incident_composition_tracker is not None and hasattr(incident_composition_tracker, "visible_composites"):
                    try:
                        incident_composites = list(incident_composition_tracker.visible_composites())
                        composition_edges = list(getattr(incident_composition_tracker, "edges", {}).values())
                    except Exception:
                        incident_composites = []
                        composition_edges = []
            else:
                incident_prediction_ran = True
                # Convert candidate incidents into final low-level and high-level
                # incident records. This step can use bounded LLM reasoning over
                # structured cluster summaries, but falls back to deterministic
                # scoring when the LLM backend is disabled.
                _stage_start = time.perf_counter()
                incident_predictions = incident_prediction_tracker.update(
                    candidate_incidents,
                    observation_output=observation_output,
                )
                _add_timing(_timing, "incident_prediction_update", _stage_start)
                if incident_predictions_output_path is not None:
                    _stage_start = time.perf_counter()
                    append_prediction_jsonl(
                        incident_predictions_output_path,
                        [
                            {
                                "report_id": observation_output.get("report_id"),
                                "report_date": observation_output.get("report_date"),
                                "num_predictions": len(incident_predictions),
                                "predictions": [p.to_dict() for p in incident_predictions],
                            }
                        ],
                    )
                    _add_timing(_timing, "incident_prediction_stream_write", _stage_start)
                if incident_predictions_state_path is not None:
                    _stage_start = time.perf_counter()
                    incident_prediction_tracker.save_state(incident_predictions_state_path)
                    _add_timing(_timing, "incident_prediction_state_write", _stage_start)
                if grid_server is not None and hypothesis_manager.grid_config is not None:
                    # Final predictions render above clusters and hypotheses. Low-level
                    # and high-level predictions are split into separate layers so the
                    # frontend can show high-level composed incidents independently.
                    _stage_start = time.perf_counter()
                    visible_predictions = incident_prediction_tracker.visible_predictions()
                    low_level_predictions = [
                        p for p in visible_predictions if getattr(p, "level", None) != "high_level"
                    ]
                    high_level_predictions = [
                        p for p in visible_predictions if getattr(p, "level", None) == "high_level"
                    ]
                    for _viz_stage, _viz_predictions, _viz_layer, _viz_visible, _viz_max_cells, _viz_color, _viz_mode in [
                        (
                            "visualize_low_level_prediction_sources",
                            low_level_predictions,
                            incident_prediction_layer_name,
                            incident_prediction_layer_visible,
                            max_prediction_display_cells_per_record,
                            "white",
                            "source",
                        ),
                        (
                            "visualize_low_level_prediction_coverage",
                            low_level_predictions,
                            incident_prediction_coverage_layer_name,
                            incident_prediction_coverage_layer_visible,
                            max_prediction_coverage_display_cells_per_record,
                            "teal",
                            "coverage",
                        ),
                        (
                            "visualize_high_level_predictions",
                            high_level_predictions,
                            high_level_incident_prediction_layer_name,
                            high_level_incident_prediction_layer_visible,
                            max_prediction_display_cells_per_record,
                            "blue",
                            "coverage",
                        ),
                    ]:
                        _kwargs = {
                            "layer_name": _viz_layer,
                            "cell_km": hypothesis_manager.grid_config.cell_km,
                            "visible": _viz_visible,
                            "max_cells_per_prediction": _viz_max_cells,
                            "display_mode": _viz_mode,
                        }
                        if _viz_color in {"white", "teal"}:
                            _kwargs["low_level_color"] = _viz_color
                        _, viz_exc = safe_visualization_call(
                            _viz_stage,
                            highlight_incident_predictions,
                            grid_server,
                            _viz_predictions,
                            **_kwargs,
                        )
                        if viz_exc is not None:
                            observation_output.setdefault("visualization_errors", []).append({"stage": _viz_stage, "error": str(viz_exc)})
                    _add_timing(_timing, "visualize_predictions", _stage_start)
                    _timing["visualization_total"] = float(_timing.get("visualization_total", 0.0)) + _timing.get("visualize_predictions", 0.0)

                # If prediction says a pruned cluster is not an incident, remove that
                # cluster from cluster state/display while preserving all underlying
                # active hypotheses in the HypothesisManager for normal evaluation.
                suppressed_cluster_ids = set()
                if hasattr(incident_prediction_tracker, "suppressed_candidate_ids"):
                    suppressed_cluster_ids = set(incident_prediction_tracker.suppressed_candidate_ids())
                if suppressed_cluster_ids and incident_cluster_tracker is not None:
                    _stage_start = time.perf_counter()
                    if hasattr(incident_cluster_tracker, "candidates") and isinstance(incident_cluster_tracker.candidates, dict):
                        for cid in suppressed_cluster_ids:
                            incident_cluster_tracker.candidates.pop(cid, None)
                    candidate_incidents = [
                        c for c in candidate_incidents
                        if getattr(c, "candidate_id", None) not in suppressed_cluster_ids
                    ]
                    if candidate_incidents_state_path is not None:
                        incident_cluster_tracker.save_state(candidate_incidents_state_path)
                    if grid_server is not None and hypothesis_manager.grid_config is not None:
                        _, viz_exc = safe_visualization_call(
                            "visualize_clusters_after_prediction_suppression",
                            highlight_candidate_incidents,
                            grid_server,
                            incident_cluster_tracker.visible_candidates(),
                            layer_name=incident_cluster_layer_name,
                            cell_km=hypothesis_manager.grid_config.cell_km,
                            visible=incident_cluster_layer_visible,
                            max_cells_per_candidate=max_cluster_display_cells_per_candidate,
                            color="purple",
                        )
                        if viz_exc is not None:
                            observation_output.setdefault("visualization_errors", []).append({"stage": "visualize_clusters_after_prediction_suppression", "error": str(viz_exc)})
                    _add_timing(_timing, "prediction_suppression_cleanup", _stage_start)

                if enable_incident_composition and incident_composition_tracker is not None:
                    incident_composition_ran = True
                    # Compose accepted incident predictions into operational complexes.
                    # This stage does not change or remove low-level incident records;
                    # it emits parent composites and membership edges over them.
                    composition_input_predictions = (
                        incident_prediction_tracker.visible_predictions()
                        if incident_prediction_tracker is not None and hasattr(incident_prediction_tracker, "visible_predictions")
                        else incident_predictions
                    )
                    # Only compose low-level incidents once they have reached an
                    # active-or-later state.  Hypothesized predictions are still
                    # saved/visualized as low-level results, but they are too
                    # provisional to become children of an operational complex.
                    composition_input_predictions = [
                        p for p in composition_input_predictions
                        if str(_prediction_to_dict_safe(p).get("state") or "").lower() in {"active", "decaying", "ended"}
                    ]
                    _stage_start = time.perf_counter()
                    incident_composites = incident_composition_tracker.update(
                        composition_input_predictions,
                        observation_output=observation_output,
                    )
                    _add_timing(_timing, "incident_composition_update", _stage_start)
                    composition_edges = list(getattr(incident_composition_tracker, "edges", {}).values())
                    if incident_compositions_output_path is not None:
                        _stage_start = time.perf_counter()
                        append_composition_jsonl(
                            incident_compositions_output_path,
                            [
                                {
                                    "report_id": observation_output.get("report_id"),
                                    "report_date": observation_output.get("report_date"),
                                    "num_composites": len(incident_composites),
                                    "num_edges": len(composition_edges),
                                    "composite_incidents": [c.to_dict() for c in incident_composites],
                                    "composition_edges": [e.to_dict() for e in composition_edges],
                                }
                            ],
                        )
                        _add_timing(_timing, "incident_composition_stream_write", _stage_start)
                    if incident_compositions_state_path is not None:
                        _stage_start = time.perf_counter()
                        incident_composition_tracker.save_state(incident_compositions_state_path)
                        _add_timing(_timing, "incident_composition_state_write", _stage_start)
                    if grid_server is not None and hypothesis_manager.grid_config is not None:
                        _stage_start = time.perf_counter()
                        _, viz_exc = safe_visualization_call(
                            "visualize_compositions",
                            highlight_incident_compositions,
                            grid_server,
                            incident_composition_tracker.visible_composites(),
                            layer_name=incident_composition_layer_name,
                            cell_km=hypothesis_manager.grid_config.cell_km,
                            visible=incident_composition_layer_visible,
                            max_cells_per_composite=max_composition_display_cells_per_record,
                        )
                        _add_timing(_timing, "visualize_compositions", _stage_start)
                        if viz_exc is not None:
                            observation_output.setdefault("visualization_errors", []).append({"stage": "visualize_compositions", "error": str(viz_exc)})
                        _timing["visualization_total"] = float(_timing.get("visualization_total", 0.0)) + _timing.get("visualize_compositions", 0.0)

        if enable_incident_prediction and incident_prediction_tracker is None and not incident_prediction_ran:
            incident_prediction_skip_reason = incident_prediction_skip_reason or "no_tracker"
        if enable_incident_composition and incident_composition_tracker is None and not incident_composition_ran:
            incident_composition_skip_reason = incident_composition_skip_reason or "no_tracker"

        observation_output["hypothesis_evaluation"] = (
            evaluation_summary.to_dict() if evaluation_summary is not None else None
        )
        observation_output["hypothesis_retrospective_evaluation"] = (
            retrospective_summary.to_dict() if retrospective_summary is not None else None
        )
        observation_output["hypothesis_proposal"] = {
            "new_particles": len(proposed_particles),
            "active_particles": len(hypothesis_manager.active_set()),
            "removed_after_proposal": removed_after_proposal,
            "skipped_reason": proposal_skipped_reason,
        }
        observation_output["incident_clustering"] = {
            "enabled": bool(enable_incident_clustering),
            "num_candidates": len(candidate_incidents),
            "states": {
                state: sum(1 for c in candidate_incidents if getattr(c, "state", None) == state)
                for state in ["hypothesized", "active", "decaying", "ended", "rejected"]
            },
        }
        observation_output["incident_prediction"] = {
            "enabled": bool(enable_incident_prediction),
            "ran": bool(incident_prediction_ran),
            "skipped_reason": None if incident_prediction_ran or not enable_incident_prediction else incident_prediction_skip_reason,
            "num_predictions": len(incident_predictions),
            "states": {
                state: sum(1 for p in incident_predictions if getattr(p, "state", None) == state)
                for state in ["hypothesized", "active", "decaying", "ended", "rejected"]
            },
            "levels": {
                level: sum(1 for p in incident_predictions if getattr(p, "level", None) == level)
                for level in ["low_level", "high_level"]
            },
        }
        if not enable_incident_composition:
            incident_composition_skip_reason = "disabled"
        elif enable_incident_prediction and not incident_prediction_ran:
            incident_composition_skip_reason = incident_composition_skip_reason or "prediction_skipped"
        elif not incident_composition_ran:
            incident_composition_skip_reason = incident_composition_skip_reason or "no_tracker_or_no_prediction"
        observation_output["incident_composition"] = {
            "enabled": bool(enable_incident_composition),
            "ran": bool(incident_composition_ran),
            "skipped_reason": None if incident_composition_ran or not enable_incident_composition else incident_composition_skip_reason,
            "num_composites": len(incident_composites),
            "num_edges": len(composition_edges),
            "states": {
                state: sum(1 for c in incident_composites if getattr(c, "state", None) == state)
                for state in ["hypothesized", "active", "ended", "rejected"]
            },
        }

    _timing["total_process_one_report"] = time.perf_counter() - _total_start
    rss_mb = _process_rss_mb()
    if rss_mb is not None:
        observation_output["_resource_usage"] = {"max_rss_mb": rss_mb}
    observation_output["_timing"] = {
        key: round(float(value), 6)
        for key, value in sorted(_timing.items())
        if isinstance(value, (int, float))
    }

    return observation_output





def reset_detection_temp_dir(temp_dir: str | Path) -> None:
    """Clear and recreate detection/temp-style debug output directory."""
    path = Path(temp_dir)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    log(f"Cleared detection temp directory: {path}")


def _report_image_path(report: Dict[str, Any]) -> Optional[Path]:
    data = report.get("data") if isinstance(report.get("data"), dict) else {}
    image_path = data.get("image_filepath") or report.get("image_filepath")
    if not image_path:
        return None
    return Path(str(image_path))


def _is_image_anomaly_output(report: Dict[str, Any], output: Dict[str, Any]) -> bool:
    anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
    modality = str(anomaly_info.get("modality") or "").lower()
    sensor_type = str(report.get("sensor_type") or output.get("sensor_type") or "").lower()
    return bool(_report_image_path(report)) or modality == "image" or sensor_type in {"cctv", "alertcalifornia", "camera", "image", "traffic_camera"}


def _safe_debug_filename_component(value: Any, *, max_len: int = 80) -> str:
    text = str(value or "unknown").strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "unknown"
    return text[:max_len]




def _json_safe_for_anomaly_cache(value: Any) -> Any:
    """Convert report/output content into stable JSON-compatible values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    if isinstance(value, dict):
        return {str(k): _json_safe_for_anomaly_cache(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe_for_anomaly_cache(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _stable_json_for_anomaly_cache(value: Any) -> str:
    return json.dumps(_json_safe_for_anomaly_cache(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def anomaly_report_cache_key(report: Dict[str, Any]) -> str:
    """Stable cache key for one normalized report.

    This intentionally includes the full non-internal report content so the cache
    is safe even if report IDs collide across replays.  It also includes common
    provenance/image fields so repeated real-emitter runs can pull anomaly
    outputs without recomputing CLIP/time-series/text scoring.
    """
    data = report.get("data") if isinstance(report.get("data"), dict) else {}
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    report_content = {
        key: value
        for key, value in report.items()
        if not str(key).startswith("_")
    }
    identity = {
        "report_id": report.get("report_id"),
        "report_date": report.get("report_date"),
        "sensor_id": report.get("sensor_id"),
        "sensor_type": report.get("sensor_type"),
        "location": report.get("location"),
        "image_filepath": data.get("image_filepath") or report.get("image_filepath"),
        "source_file": metadata.get("source_file"),
        "source_row_index": metadata.get("source_row_index"),
        "report_content_sha256": hashlib.sha256(_stable_json_for_anomaly_cache(report_content).encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(_stable_json_for_anomaly_cache(identity).encode("utf-8")).hexdigest()


_ANOMALY_TIME_FORMATS = [
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%Y%m%d%H%M%S",
    "%Y%m%d_%H%M%S",
    "%Y%m%d",
]


def _parse_anomaly_datetime(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in _ANOMALY_TIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def anomaly_date_hour_from_report(report: Dict[str, Any], output: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    output = output or {}
    metadata = report.get("metadata") if isinstance(report.get("metadata"), dict) else {}
    dt = (
        _parse_anomaly_datetime(report.get("report_date"))
        or _parse_anomaly_datetime(output.get("report_date"))
        or _parse_anomaly_datetime(metadata.get("date_str"))
    )
    if dt is None:
        return "unknown_date", "unknown_hour"
    return dt.strftime("%Y%m%d"), dt.strftime("%H")


def normalize_anomaly_modality(report: Dict[str, Any], output: Dict[str, Any]) -> str:
    anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
    modality = str(anomaly_info.get("modality") or "").strip().lower()
    sensor_type = str(report.get("sensor_type") or output.get("sensor_type") or "").strip().lower()
    if modality in {"image", "text", "timeseries"}:
        return modality
    if _report_image_path(report) is not None or sensor_type in {"cctv", "alertcalifornia", "camera", "image", "traffic_camera"}:
        return "image"
    if sensor_type in {"twitter_data", "twitter", "citizen_data", "citizen", "news"}:
        return "text"
    return "timeseries"


def anomaly_output_score(output: Dict[str, Any]) -> float:
    anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
    try:
        return float(anomaly_info.get("anomaly_score", 0.0))
    except (TypeError, ValueError):
        return 0.0


def anomaly_label_count(output: Dict[str, Any]) -> int:
    return len(output.get("observed_effects") or []) + len(output.get("possible_incidents") or [])


def raw_anomaly_candidate(output: Dict[str, Any]) -> bool:
    anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
    return bool(
        anomaly_info.get("candidate_for_full_observation")
        or output.get("observed_effects")
        or output.get("possible_incidents")
        or anomaly_output_score(output) > 0.0
    )


class AnomalyArchive:
    """Persistent per-date anomaly cache and hourly JSONL archive.

    Each date gets one SQLite DB for fast key lookups and one folder per hour
    for human/debug-friendly JSONL shards.  This avoids creating one file per
    report while still letting repeated emitter runs reuse saved anomaly outputs.
    """

    def __init__(
        self,
        base_dir: str | Path,
        *,
        cache_read: bool = True,
        cache_write: bool = True,
        write_jsonl_shards: bool = True,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.cache_read = bool(cache_read)
        self.cache_write = bool(cache_write)
        self.write_jsonl_shards = bool(write_jsonl_shards)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._connections: Dict[str, sqlite3.Connection] = {}

    def close(self) -> None:
        for conn in self._connections.values():
            try:
                conn.close()
            except Exception:
                pass
        self._connections.clear()

    def _date_dir(self, date_str: str) -> Path:
        path = self.base_dir / date_str
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _conn_for_date(self, date_str: str) -> sqlite3.Connection:
        if date_str not in self._connections:
            db_path = self._date_dir(date_str) / "anomaly_cache.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS anomaly_cache (
                    cache_key TEXT PRIMARY KEY,
                    date_str TEXT NOT NULL,
                    hour_str TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    sensor_type TEXT,
                    sensor_id TEXT,
                    report_date TEXT,
                    report_json TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_anomaly_cache_hour ON anomaly_cache(date_str, hour_str, modality)")
            conn.commit()
            self._connections[date_str] = conn
        return self._connections[date_str]

    def get(self, report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.cache_read:
            return None
        date_str, _hour_str = anomaly_date_hour_from_report(report)
        cache_key = anomaly_report_cache_key(report)
        try:
            conn = self._conn_for_date(date_str)
            row = conn.execute("SELECT output_json FROM anomaly_cache WHERE cache_key = ?", (cache_key,)).fetchone()
            if row is None:
                return None
            output = json.loads(row[0])
            anomaly_info = output.setdefault("anomaly_only", {})
            anomaly_info["cache"] = {
                "status": "hit",
                "cache_key": cache_key,
                "cache_date": date_str,
                "cache_db": str(self._date_dir(date_str) / "anomaly_cache.sqlite"),
            }
            return output
        except Exception as exc:
            log(f"WARNING: anomaly archive cache lookup failed: {exc}")
            return None

    def put(self, report: Dict[str, Any], output: Dict[str, Any]) -> str:
        cache_key = anomaly_report_cache_key(report)
        if not self.cache_write:
            return cache_key
        date_str, hour_str = anomaly_date_hour_from_report(report, output)
        modality = normalize_anomaly_modality(report, output)
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        report_json = json.dumps(_json_safe_for_anomaly_cache(report), ensure_ascii=False, sort_keys=True)
        output_json = json.dumps(_json_safe_for_anomaly_cache(output), ensure_ascii=False, sort_keys=True)
        try:
            conn = self._conn_for_date(date_str)
            existed = conn.execute("SELECT 1 FROM anomaly_cache WHERE cache_key = ?", (cache_key,)).fetchone() is not None
            conn.execute(
                """
                INSERT INTO anomaly_cache (
                    cache_key, date_str, hour_str, modality, sensor_type, sensor_id,
                    report_date, report_json, output_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    output_json = excluded.output_json,
                    updated_at = excluded.updated_at
                """,
                (
                    cache_key,
                    date_str,
                    hour_str,
                    modality,
                    str(report.get("sensor_type") or output.get("sensor_type") or ""),
                    str(report.get("sensor_id") or output.get("sensor_id") or ""),
                    str(report.get("report_date") or output.get("report_date") or ""),
                    report_json,
                    output_json,
                    now,
                    now,
                ),
            )
            conn.commit()
            if self.write_jsonl_shards and not existed:
                self.append_jsonl_shards(date_str, hour_str, report, output, cache_key=cache_key)
        except Exception as exc:
            log(f"WARNING: anomaly archive cache write failed: {exc}")
        return cache_key

    def append_jsonl_shards(self, date_str: str, hour_str: str, report: Dict[str, Any], output: Dict[str, Any], *, cache_key: str) -> None:
        hour_dir = self._date_dir(date_str) / hour_str
        hour_dir.mkdir(parents=True, exist_ok=True)
        cache_stub = {"cache_key": cache_key, "date_str": date_str, "hour_str": hour_str}
        with (hour_dir / "observations.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({**cache_stub, "report": _json_safe_for_anomaly_cache(report)}, ensure_ascii=False) + "\n")
        with (hour_dir / "anomaly_outputs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({**cache_stub, "output": _json_safe_for_anomaly_cache(output)}, ensure_ascii=False) + "\n")
        with (self._date_dir(date_str) / "cache_index.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                **cache_stub,
                "modality": normalize_anomaly_modality(report, output),
                "sensor_type": report.get("sensor_type") or output.get("sensor_type"),
                "sensor_id": report.get("sensor_id") or output.get("sensor_id"),
                "report_date": report.get("report_date") or output.get("report_date"),
            }, ensure_ascii=False) + "\n")


class HourlyTopKAnomalySelector:
    """Collect raw anomaly detections and select top K per date/hour/modality.

    This selector is online-friendly when reports arrive in nondecreasing
    report_date order, which is how real_emitter's ordered replay works.  As
    soon as the stream advances into a later hour, completed earlier hour
    buckets can be flushed and written immediately rather than waiting until
    stream_end.
    """

    def __init__(self, *, top_k_by_modality: Dict[str, int]) -> None:
        self.top_k_by_modality = dict(top_k_by_modality)
        self._records: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

    @staticmethod
    def _hour_key(date_str: str, hour_str: str) -> Tuple[str, str]:
        return (str(date_str), str(hour_str))

    @staticmethod
    def _group_is_before(group_key: Tuple[str, str, str], before_date_str: str, before_hour_str: str) -> bool:
        date_str, hour_str, _modality = group_key
        return (str(date_str), str(hour_str)) < (str(before_date_str), str(before_hour_str))

    def add(self, report: Dict[str, Any], output: Dict[str, Any], *, cache_key: Optional[str] = None) -> None:
        if not raw_anomaly_candidate(output):
            return
        date_str, hour_str = anomaly_date_hour_from_report(report, output)
        modality = normalize_anomaly_modality(report, output)
        score = anomaly_output_score(output)
        record = {
            "date_str": date_str,
            "hour_str": hour_str,
            "modality": modality,
            "score": score,
            "label_count": anomaly_label_count(output),
            "cache_key": cache_key,
            "report": report,
            "output": output,
        }
        self._records.setdefault((date_str, hour_str, modality), []).append(record)

    def _select_from_group(self, key: Tuple[str, str, str], records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        _date_str, _hour_str, modality = key
        k = int(self.top_k_by_modality.get(modality, 0))
        if k <= 0:
            return []
        records_sorted = sorted(
            records,
            key=lambda r: (
                float(r.get("score", 0.0)),
                int(r.get("label_count", 0)),
                str((r.get("report") or {}).get("report_date") or ""),
                str((r.get("report") or {}).get("report_id") or ""),
            ),
            reverse=True,
        )
        selected: List[Dict[str, Any]] = []
        for rank, record in enumerate(records_sorted[:k], start=1):
            selected_record = dict(record)
            selected_record["rank_in_hour_modality"] = rank
            selected.append(selected_record)
        return selected

    def selected_records(self) -> List[Dict[str, Any]]:
        selected: List[Dict[str, Any]] = []
        for key, records in sorted(self._records.items()):
            selected.extend(self._select_from_group(key, records))
        return selected

    def _write_selected_records(
        self,
        selected: Sequence[Dict[str, Any]],
        *,
        archive_dir: str | Path,
        batch_runs_dir: str | Path,
        passed_images_dir: Optional[str | Path],
        save_images: bool,
        summary_filename: str = "topk_selection_summary.json",
        append_summary: bool = True,
    ) -> List[Dict[str, Any]]:
        archive_dir = Path(archive_dir)
        batch_runs_dir = Path(batch_runs_dir)
        image_index_rows: List[Dict[str, Any]] = []

        for record in selected:
            report = record["report"]
            output = json.loads(json.dumps(record["output"]))
            anomaly_info = output.setdefault("anomaly_only", {})
            anomaly_info["candidate_for_full_observation"] = True
            anomaly_info["filtered_by_anomaly_detection"] = False
            anomaly_info["top_k_selection"] = {
                "selected": True,
                "date_str": record["date_str"],
                "hour_str": record["hour_str"],
                "modality": record["modality"],
                "rank_in_hour_modality": record["rank_in_hour_modality"],
                "top_k_for_modality": self.top_k_by_modality.get(record["modality"]),
                "selection_mode": "online_hourly_flush",
            }
            if save_images and record["modality"] == "image" and passed_images_dir is not None:
                saved_image = save_passed_image_candidate(report, output, passed_images_dir=passed_images_dir)
                if saved_image is not None:
                    anomaly_info["saved_candidate_image"] = saved_image
                    if isinstance(saved_image, dict) and saved_image.get("status") == "saved":
                        image_index_rows.append(saved_image)

            date_dir = archive_dir / record["date_str"]
            hour_dir = date_dir / record["hour_str"]
            hour_dir.mkdir(parents=True, exist_ok=True)
            selected_row = {
                "cache_key": record.get("cache_key"),
                "date_str": record["date_str"],
                "hour_str": record["hour_str"],
                "modality": record["modality"],
                "rank_in_hour_modality": record["rank_in_hour_modality"],
                "score": record["score"],
                "label_count": record["label_count"],
                "selection_mode": "online_hourly_flush",
                "report": _json_safe_for_anomaly_cache(report),
                "output": _json_safe_for_anomaly_cache(output),
            }
            with (hour_dir / "topk_selected.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(selected_row, ensure_ascii=False) + "\n")

            # Batch-runs style selected observations/outputs for downstream full-observation replay.
            batch_date_dir = batch_runs_dir / record["date_str"]
            batch_date_dir.mkdir(parents=True, exist_ok=True)
            with (batch_date_dir / "selected_observations.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(_json_safe_for_anomaly_cache(report), ensure_ascii=False) + "\n")
            with (batch_date_dir / "selected_anomaly_outputs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(_json_safe_for_anomaly_cache(output), ensure_ascii=False) + "\n")

            record["selected_output"] = output

        if append_summary:
            summary = {
                "top_k_by_modality": self.top_k_by_modality,
                "num_selected_in_this_flush": len(selected),
                "selected_by_date_hour_modality": {},
            }
            for record in selected:
                key = f"{record['date_str']}/{record['hour_str']}/{record['modality']}"
                summary["selected_by_date_hour_modality"][key] = int(summary["selected_by_date_hour_modality"].get(key, 0)) + 1
            archive_dir.mkdir(parents=True, exist_ok=True)
            with (archive_dir / "topk_selection_flushes.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(summary, ensure_ascii=False, sort_keys=True) + "\n")
            with (archive_dir / summary_filename).open("w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
                f.write("\n")
        return list(selected)

    def flush_completed_before(
        self,
        *,
        before_date_str: str,
        before_hour_str: str,
        archive_dir: str | Path,
        batch_runs_dir: str | Path,
        passed_images_dir: Optional[str | Path],
        save_images: bool,
    ) -> List[Dict[str, Any]]:
        """Write and remove all completed hour buckets before before_date/hour.

        Call this after each incoming report.  With ordered replay, this flushes
        top-K candidates for hour H as soon as the first report from hour H+1
        arrives, enabling regular online downstream observation processing.
        """
        keys_to_flush = [
            key for key in sorted(self._records.keys())
            if self._group_is_before(key, before_date_str, before_hour_str)
        ]
        selected: List[Dict[str, Any]] = []
        for key in keys_to_flush:
            records = self._records.pop(key, [])
            selected.extend(self._select_from_group(key, records))
        if not selected:
            return []
        return self._write_selected_records(
            selected,
            archive_dir=archive_dir,
            batch_runs_dir=batch_runs_dir,
            passed_images_dir=passed_images_dir,
            save_images=save_images,
        )

    def write_selected_outputs(
        self,
        *,
        archive_dir: str | Path,
        batch_runs_dir: str | Path,
        passed_images_dir: Optional[str | Path],
        save_images: bool,
    ) -> List[Dict[str, Any]]:
        """Flush every remaining hour bucket, used at stream_end for final partial hour."""
        selected = self.selected_records()
        self._records.clear()
        selected = self._write_selected_records(
            selected,
            archive_dir=archive_dir,
            batch_runs_dir=batch_runs_dir,
            passed_images_dir=passed_images_dir,
            save_images=save_images,
        )

        summary = {
            "top_k_by_modality": self.top_k_by_modality,
            "num_selected_total_or_final_flush": len(selected),
            "selected_by_date_hour_modality": {},
        }
        for record in selected:
            key = f"{record['date_str']}/{record['hour_str']}/{record['modality']}"
            summary["selected_by_date_hour_modality"][key] = int(summary["selected_by_date_hour_modality"].get(key, 0)) + 1
        archive_dir = Path(archive_dir)
        archive_dir.mkdir(parents=True, exist_ok=True)
        with (archive_dir / "topk_selection_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
        return selected


def selected_records_by_source(selected_records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Count top-K-selected reports by data source/sensor_type.

    These are the reports that would be admitted to the LLM/VLM observation
    model in a full synchronous pipeline. In anomaly-only mode they are written
    to selected_observations.jsonl instead of actually being sent to the model.
    """
    by_source: Dict[str, Dict[str, Any]] = {}
    for record in selected_records:
        report = record.get("report") if isinstance(record.get("report"), dict) else {}
        output = record.get("selected_output") if isinstance(record.get("selected_output"), dict) else record.get("output")
        if not isinstance(output, dict):
            output = {}
        source = str(report.get("sensor_type") or output.get("sensor_type") or "unknown")
        modality = str(record.get("modality") or normalize_anomaly_modality(report, output))
        entry = by_source.setdefault(source, {
            "source": source,
            "selected_for_observation": 0,
            "by_modality": {},
            "by_date_hour": {},
            "max_score": 0.0,
            "score_sum": 0.0,
            "avg_score": 0.0,
        })
        entry["selected_for_observation"] = int(entry.get("selected_for_observation", 0)) + 1
        entry["by_modality"][modality] = int(entry["by_modality"].get(modality, 0)) + 1
        date_hour = f"{record.get('date_str', 'unknown_date')}/{record.get('hour_str', 'unknown_hour')}"
        entry["by_date_hour"][date_hour] = int(entry["by_date_hour"].get(date_hour, 0)) + 1
        try:
            score = float(record.get("score", anomaly_output_score(output)))
        except (TypeError, ValueError):
            score = 0.0
        entry["score_sum"] = float(entry.get("score_sum", 0.0)) + score
        entry["max_score"] = max(float(entry.get("max_score", 0.0)), score)
    for entry in by_source.values():
        n = int(entry.get("selected_for_observation", 0))
        entry["avg_score"] = float(entry.get("score_sum", 0.0)) / n if n else 0.0
    return dict(sorted(by_source.items()))


def log_selected_records_by_source(selected_records: Sequence[Dict[str, Any]], *, title: str) -> None:
    """Print a compact table of top-K reports selected for observation."""
    by_source = selected_records_by_source(selected_records)
    if not by_source:
        log(f"{title}: no top-K reports selected for observation.")
        return
    log(f"\n{title}")
    header = f"{'source':24}{'selected':>10}{'modalities':>24}{'avg_score':>12}{'max_score':>12}"
    log(header)
    log("-" * len(header))
    total = 0
    for source, entry in by_source.items():
        selected = int(entry.get("selected_for_observation", 0))
        total += selected
        modalities = ",".join(f"{k}:{v}" for k, v in sorted((entry.get("by_modality") or {}).items()))
        if len(modalities) > 23:
            modalities = modalities[:20] + "..."
        log(
            f"{source:24}"
            f"{selected:>10}"
            f"{modalities:>24}"
            f"{float(entry.get('avg_score', 0.0)):>12.4f}"
            f"{float(entry.get('max_score', 0.0)):>12.4f}"
        )
    log(f"TOTAL{'':20}{total:>10}")

def apply_topk_selection_to_summary(summary: Dict[str, Any], selected_records: Sequence[Dict[str, Any]]) -> None:
    """Make summary candidate counts reflect final top-K selection, not raw anomaly hits."""
    by_source = summary.setdefault("by_source", {})
    for entry in by_source.values():
        entry["raw_candidate_for_full_observation_before_topk"] = int(entry.get("candidate_for_full_observation", 0))
        entry["raw_filtered_by_anomaly_detection_before_topk"] = int(entry.get("filtered_by_anomaly_detection", 0))
        total = int(entry.get("total_reports", 0))
        entry["candidate_for_full_observation"] = 0
        entry["filtered_by_anomaly_detection"] = total
        entry["candidate_effect_labels"] = {}
        entry["candidate_incident_labels"] = {}
        entry["candidate_examples"] = []
        entry["passed_image_candidates_saved"] = 0
        entry["passed_image_candidate_save_errors"] = 0

    for record in selected_records:
        report = record.get("report") or {}
        output = record.get("selected_output") or record.get("output") or {}
        source = str(report.get("sensor_type") or output.get("sensor_type") or "unknown")
        entry = by_source.setdefault(source, _empty_anomaly_source_summary(source))
        entry["candidate_for_full_observation"] = int(entry.get("candidate_for_full_observation", 0)) + 1
        entry["filtered_by_anomaly_detection"] = max(0, int(entry.get("filtered_by_anomaly_detection", 0)) - 1)
        if len(entry["candidate_examples"]) < 5:
            anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
            entry["candidate_examples"].append({
                "report_id": output.get("report_id"),
                "report_date": output.get("report_date"),
                "sensor_id": output.get("sensor_id"),
                "modality": record.get("modality"),
                "rank_in_hour_modality": record.get("rank_in_hour_modality"),
                "anomaly_score": anomaly_info.get("anomaly_score"),
                "observed_effects": output.get("observed_effects"),
                "possible_incidents": output.get("possible_incidents"),
            })
        _increment_label_counts(entry["candidate_effect_labels"], output.get("observed_effects") or [])
        _increment_label_counts(entry["candidate_incident_labels"], output.get("possible_incidents") or [])
        anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
        saved_info = anomaly_info.get("saved_candidate_image") if isinstance(anomaly_info, dict) else None
        if isinstance(saved_info, dict):
            if saved_info.get("status") == "saved":
                entry["passed_image_candidates_saved"] = int(entry.get("passed_image_candidates_saved", 0)) + 1
            elif saved_info.get("status") == "error":
                entry["passed_image_candidate_save_errors"] = int(entry.get("passed_image_candidate_save_errors", 0)) + 1

    selected_by_source = selected_records_by_source(selected_records)
    summary["selected_for_observation_by_source"] = selected_by_source
    summary["top_k_selection"] = {
        "enabled": True,
        "num_selected": len(selected_records),
        "selected_for_observation_total": len(selected_records),
        "selected_for_observation_by_source": selected_by_source,
        "observation_model_dispatch": {
            "llm_invoked_in_this_mode": False,
            "meaning": (
                "These top-K selected reports are the reports that would be sent to the "
                "LLM/VLM observation model in the synchronous full pipeline. In this "
                "anomaly-only mode they are saved to batch_runs selected_observations.jsonl."
            ),
        },
        "heuristic_time_series_ranking": (
            "Time-series reports are ranked by the anomaly detector's anomaly_score, "
            "which is the max of threshold-rule severity, rolling robust-z anomaly score, "
            "and optional River score. Traffic-specific severity comes primarily from low speed, "
            "high occupancy, and traffic-prefilter severity/cooldown logic."
        ),
    }

def save_passed_image_candidate(
    report: Dict[str, Any],
    output: Dict[str, Any],
    *,
    passed_images_dir: str | Path,
) -> Optional[Dict[str, Any]]:
    """Copy image candidates that pass anomaly filtering into detection/temp.

    This intentionally runs in the full-pipeline process, after anomaly gating,
    so it records exactly the images that would be candidates for full observation.
    A JSON sidecar and index.jsonl row are written next to the copied image.
    """
    anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
    if not bool(anomaly_info.get("candidate_for_full_observation")):
        return None
    if not _is_image_anomaly_output(report, output):
        return None

    image_path = _report_image_path(report)
    if image_path is None:
        return None
    try:
        if not image_path.exists() or not image_path.is_file():
            return {
                "status": "error",
                "reason": "image_path_missing",
                "source_image_path": str(image_path),
            }

        source = _safe_debug_filename_component(report.get("sensor_type") or output.get("sensor_type"))
        sensor = _safe_debug_filename_component(report.get("sensor_id") or output.get("sensor_id"))
        report_id = _safe_debug_filename_component(report.get("report_id") or output.get("report_id"))
        timestamp = _safe_debug_filename_component(report.get("report_date") or output.get("report_date"))
        unique = hashlib.sha1(f"{image_path.resolve()}|{report_id}".encode("utf-8", errors="replace")).hexdigest()[:10]
        suffix = image_path.suffix.lower() or ".jpg"

        out_dir = Path(passed_images_dir) / source
        out_dir.mkdir(parents=True, exist_ok=True)
        out_image = out_dir / f"{timestamp}__{sensor}__{report_id}__{unique}{suffix}"
        sidecar = out_image.with_suffix(out_image.suffix + ".json")

        shutil.copy2(image_path, out_image)
        sidecar_payload = {
            "saved_image_path": str(out_image),
            "source_image_path": str(image_path),
            "report": {
                "report_id": report.get("report_id"),
                "report_date": report.get("report_date"),
                "sensor_id": report.get("sensor_id"),
                "sensor_name": report.get("sensor_name"),
                "sensor_type": report.get("sensor_type"),
                "location": report.get("location"),
                "metadata": report.get("metadata"),
            },
            "observed_effects": output.get("observed_effects"),
            "possible_incidents": output.get("possible_incidents"),
            "anomaly_only": anomaly_info,
        }
        with sidecar.open("w", encoding="utf-8") as f:
            json.dump(sidecar_payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")

        index_row = {
            "saved_image_path": str(out_image),
            "sidecar_path": str(sidecar),
            "source_image_path": str(image_path),
            "report_id": report.get("report_id"),
            "report_date": report.get("report_date"),
            "sensor_id": report.get("sensor_id"),
            "sensor_type": report.get("sensor_type"),
            "anomaly_score": anomaly_info.get("anomaly_score"),
            "observed_effects": [x.get("name") for x in (output.get("observed_effects") or []) if isinstance(x, dict)],
            "possible_incidents": [x.get("name") for x in (output.get("possible_incidents") or []) if isinstance(x, dict)],
        }
        with (Path(passed_images_dir) / "index.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(index_row, ensure_ascii=False) + "\n")

        return {
            "status": "saved",
            "saved_image_path": str(out_image),
            "sidecar_path": str(sidecar),
            "source_image_path": str(image_path),
        }
    except Exception as exc:
        return {
            "status": "error",
            "reason": repr(exc),
            "source_image_path": str(image_path),
        }

def _empty_anomaly_source_summary(source: str) -> Dict[str, Any]:
    return {
        "source": source,
        "total_reports": 0,
        "filtered_by_anomaly_detection": 0,
        "candidate_for_full_observation": 0,
        "candidate_effect_labels": {},
        "candidate_incident_labels": {},
        "anomaly_scores": {
            "min": None,
            "max": None,
            "sum": 0.0,
            "avg": 0.0,
        },
        "candidate_examples": [],
        "filtered_examples": [],
        "passed_image_candidates_saved": 0,
        "passed_image_candidate_save_errors": 0,
    }


def _increment_label_counts(target: Dict[str, int], labels: Sequence[Dict[str, Any]]) -> None:
    for item in labels:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not name:
            continue
        key = str(name)
        target[key] = int(target.get(key, 0)) + 1


def _update_anomaly_score_stats(score_stats: Dict[str, Any], score: float) -> None:
    if score_stats.get("min") is None or score < float(score_stats["min"]):
        score_stats["min"] = score
    if score_stats.get("max") is None or score > float(score_stats["max"]):
        score_stats["max"] = score
    score_stats["sum"] = float(score_stats.get("sum", 0.0)) + score


def _finalize_anomaly_source_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    finalized = json.loads(json.dumps(summary))
    for entry in finalized.get("by_source", {}).values():
        total = int(entry.get("total_reports", 0))
        score_stats = entry.get("anomaly_scores", {})
        if total > 0:
            score_stats["avg"] = float(score_stats.get("sum", 0.0)) / total
        else:
            score_stats["avg"] = 0.0
    totals = finalized.setdefault("totals", {})
    by_source = finalized.get("by_source", {})
    totals["total_reports"] = sum(int(v.get("total_reports", 0)) for v in by_source.values())
    totals["filtered_by_anomaly_detection"] = sum(int(v.get("filtered_by_anomaly_detection", 0)) for v in by_source.values())
    totals["candidate_for_full_observation"] = sum(int(v.get("candidate_for_full_observation", 0)) for v in by_source.values())
    return finalized


def _write_anomaly_only_summary(path: Optional[str | Path], summary: Dict[str, Any]) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    finalized = _finalize_anomaly_source_summary(summary)
    with path.open("w", encoding="utf-8") as outfile:
        json.dump(finalized, outfile, ensure_ascii=False, indent=2, sort_keys=True)
        outfile.write("\n")


def _print_anomaly_only_summary(summary: Dict[str, Any]) -> None:
    finalized = _finalize_anomaly_source_summary(summary)
    by_source = finalized.get("by_source", {})
    if not by_source:
        log("Anomaly-only summary: no reports processed.")
        return
    log("\nAnomaly-only filtering summary by source")
    header = f"{'source':24}{'reports':>10}{'filtered':>12}{'candidates':>12}{'avg_score':>12}{'max_score':>12}"
    log(header)
    log("-" * len(header))
    for source in sorted(by_source):
        entry = by_source[source]
        scores = entry.get("anomaly_scores", {})
        log(
            f"{source:24}"
            f"{int(entry.get('total_reports', 0)):>10}"
            f"{int(entry.get('filtered_by_anomaly_detection', 0)):>12}"
            f"{int(entry.get('candidate_for_full_observation', 0)):>12}"
            f"{float(scores.get('avg', 0.0)):>12.4f}"
            f"{float(scores.get('max') or 0.0):>12.4f}"
        )
    totals = finalized.get("totals", {})
    log(
        f"TOTAL{'':20}"
        f"{int(totals.get('total_reports', 0)):>10}"
        f"{int(totals.get('filtered_by_anomaly_detection', 0)):>12}"
        f"{int(totals.get('candidate_for_full_observation', 0)):>12}"
    )


def _anomaly_only_output_for_report(
    report: Dict[str, Any],
    *,
    anomaly_detector: Any,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    anomaly_min_score_for_full_observation: float,
    anomaly_min_effect_score: float,
    anomaly_min_incident_score: float,
) -> Dict[str, Any]:
    result = anomaly_detector.detect_report(report)
    payload = result.to_observation_model_payload(
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        min_effect_score=anomaly_min_effect_score,
        min_incident_score=anomaly_min_incident_score,
        include_score=True,
    )
    effects = payload.get("observed_effects") or []
    incidents = payload.get("possible_incidents") or []
    anomaly = payload.get("anomaly") if isinstance(payload.get("anomaly"), dict) else {}
    try:
        anomaly_score = float(anomaly.get("score", 0.0))
    except (TypeError, ValueError):
        anomaly_score = 0.0
    candidate_for_full_observation = bool(
        effects
        or incidents
        or anomaly_score >= float(anomaly_min_score_for_full_observation)
    )
    return {
        "report_id": report.get("report_id"),
        "report_date": report.get("report_date"),
        "sensor_id": report.get("sensor_id"),
        "sensor_name": report.get("sensor_name"),
        "sensor_type": report.get("sensor_type"),
        "location": report.get("location"),
        "observed_effects": effects,
        "possible_incidents": incidents,
        "anomaly_only": {
            "candidate_for_full_observation": candidate_for_full_observation,
            "filtered_by_anomaly_detection": not candidate_for_full_observation,
            "anomaly_score": anomaly_score,
            "min_score_for_full_observation": float(anomaly_min_score_for_full_observation),
            "min_effect_score": float(anomaly_min_effect_score),
            "min_incident_score": float(anomaly_min_incident_score),
            "modality": anomaly.get("modality") or result.modality,
            "diagnostics": anomaly.get("diagnostics") or result.diagnostics,
        },
        "model": {
            "name": "anomaly_only",
            "backend": "MultimodalAnomalyDetector",
            "llm_used": False,
            "heavy_observation_model_used": False,
        },
    }


def _update_anomaly_only_summary(summary: Dict[str, Any], report: Dict[str, Any], output: Dict[str, Any]) -> None:
    source = str(report.get("sensor_type") or output.get("sensor_type") or "unknown")
    by_source = summary.setdefault("by_source", {})
    entry = by_source.setdefault(source, _empty_anomaly_source_summary(source))
    entry["total_reports"] = int(entry.get("total_reports", 0)) + 1

    anomaly_info = output.get("anomaly_only") if isinstance(output.get("anomaly_only"), dict) else {}
    candidate = bool(anomaly_info.get("candidate_for_full_observation"))
    if candidate:
        entry["candidate_for_full_observation"] = int(entry.get("candidate_for_full_observation", 0)) + 1
        if len(entry["candidate_examples"]) < 5:
            entry["candidate_examples"].append({
                "report_id": output.get("report_id"),
                "report_date": output.get("report_date"),
                "sensor_id": output.get("sensor_id"),
                "anomaly_score": anomaly_info.get("anomaly_score"),
                "observed_effects": output.get("observed_effects"),
                "possible_incidents": output.get("possible_incidents"),
            })
    else:
        entry["filtered_by_anomaly_detection"] = int(entry.get("filtered_by_anomaly_detection", 0)) + 1
        if len(entry["filtered_examples"]) < 5:
            entry["filtered_examples"].append({
                "report_id": output.get("report_id"),
                "report_date": output.get("report_date"),
                "sensor_id": output.get("sensor_id"),
                "anomaly_score": anomaly_info.get("anomaly_score"),
            })

    saved_info = anomaly_info.get("saved_candidate_image") if isinstance(anomaly_info, dict) else None
    if isinstance(saved_info, dict):
        if saved_info.get("status") == "saved":
            entry["passed_image_candidates_saved"] = int(entry.get("passed_image_candidates_saved", 0)) + 1
        elif saved_info.get("status") == "error":
            entry["passed_image_candidate_save_errors"] = int(entry.get("passed_image_candidate_save_errors", 0)) + 1

    _increment_label_counts(entry["candidate_effect_labels"], output.get("observed_effects") or [])
    _increment_label_counts(entry["candidate_incident_labels"], output.get("possible_incidents") or [])
    try:
        score = float(anomaly_info.get("anomaly_score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    _update_anomaly_score_stats(entry["anomaly_scores"], score)


def serve_anomaly_only(
    *,
    host: str,
    port: int,
    max_connections: Optional[int],
    listen_backlog: int,
    send_acks_to_emitter: bool,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    anomaly_detector: Any,
    anomaly_min_score_for_full_observation: float,
    anomaly_min_effect_score: float,
    anomaly_min_incident_score: float,
    anomaly_outputs_path: Optional[str | Path],
    anomaly_summary_path: Optional[str | Path],
    print_anomaly_outputs: bool,
    save_passed_images: bool = False,
    passed_images_dir: Optional[str | Path] = None,
    anomaly_archive_dir: str | Path = Path("detection/outputs/anomaly"),
    anomaly_batch_runs_dir: str | Path = Path("detection/outputs/anomaly/batch_runs"),
    anomaly_top_k_by_modality: Optional[Dict[str, int]] = None,
    anomaly_cache_read: bool = True,
    anomaly_cache_write: bool = True,
    anomaly_write_jsonl_shards: bool = True,
) -> int:
    """Run only MultimodalAnomalyDetector, cache outputs, and select top-K/hour.

    This mode never invokes the LLM/VLM observation backend.  It stores every
    anomaly result and its source observation in per-date/hour shards plus a
    per-date SQLite cache.  The final candidates for full observation are the
    top K anomalies per hour for each modality, e.g. 8 text, 8 image, and 8
    time-series reports per hour.
    """
    processed = 0
    connection_count = 0
    output_handle = None
    archive = AnomalyArchive(
        anomaly_archive_dir,
        cache_read=anomaly_cache_read,
        cache_write=anomaly_cache_write,
        write_jsonl_shards=anomaly_write_jsonl_shards,
    )
    topk_selector = HourlyTopKAnomalySelector(
        top_k_by_modality=anomaly_top_k_by_modality or {"text": 8, "image": 8, "timeseries": 8}
    )
    summary: Dict[str, Any] = {
        "mode": "anomaly_only_topk",
        "llm_used": False,
        "thresholds": {
            "min_score_for_full_observation": float(anomaly_min_score_for_full_observation),
            "min_effect_score": float(anomaly_min_effect_score),
            "min_incident_score": float(anomaly_min_incident_score),
        },
        "archive": {
            "base_dir": str(anomaly_archive_dir),
            "batch_runs_dir": str(anomaly_batch_runs_dir),
            "cache_read": bool(anomaly_cache_read),
            "cache_write": bool(anomaly_cache_write),
            "write_jsonl_shards": bool(anomaly_write_jsonl_shards),
        },
        "top_k_by_modality": anomaly_top_k_by_modality or {"text": 8, "image": 8, "timeseries": 8},
        "by_source": {},
        "totals": {},
    }
    summary_written = False
    selected_records_all: List[Dict[str, Any]] = []

    if anomaly_outputs_path is not None:
        output_path = Path(anomaly_outputs_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_handle = output_path.open("w", encoding="utf-8")

    def finish_summary() -> None:
        nonlocal summary_written
        if summary_written:
            return
        final_selected_records = topk_selector.write_selected_outputs(
            archive_dir=anomaly_archive_dir,
            batch_runs_dir=anomaly_batch_runs_dir,
            passed_images_dir=passed_images_dir,
            save_images=save_passed_images,
        )
        selected_records_all.extend(final_selected_records)
        apply_topk_selection_to_summary(summary, selected_records_all)
        log_selected_records_by_source(
            selected_records_all,
            title="Final top-K reports selected for observation by source",
        )
        _write_anomaly_only_summary(anomaly_summary_path, summary)
        _print_anomaly_only_summary(summary)
        if anomaly_summary_path is not None:
            log(f"Wrote anomaly-only top-K summary: {anomaly_summary_path}")
        log(f"Wrote anomaly archive under: {anomaly_archive_dir}")
        log(f"Wrote selected observations under: {anomaly_batch_runs_dir}")
        summary_written = True

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_sock:
            server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_sock.bind((host, port))
            server_sock.listen(listen_backlog)
            log(f"Listening in anomaly-only top-K mode on {host}:{port}")

            while max_connections is None or connection_count < max_connections:
                conn, addr = server_sock.accept()
                connection_count += 1
                log(f"Accepted real_emitter connection from {addr[0]}:{addr[1]}")

                with conn:
                    reader = conn.makefile("r", encoding="utf-8")
                    writer = conn.makefile("w", encoding="utf-8", newline="\n")
                    with reader, writer:
                        for line_number, line in enumerate(reader, start=1):
                            stripped = line.strip()
                            if not stripped:
                                continue
                            report_id = None
                            try:
                                message = json.loads(stripped)
                                if not isinstance(message, dict):
                                    raise ValueError("JSON value is not an object")
                                message_type = str(message.get("type") or "report").strip().lower()
                                if message_type in {"stream_start", "real_stream_start", "incident_start"}:
                                    reset = getattr(anomaly_detector, "reset", None) or getattr(anomaly_detector, "reset_state", None)
                                    if callable(reset):
                                        try:
                                            reset()
                                        except Exception:
                                            pass
                                    if send_acks_to_emitter:
                                        send_ack(writer, ok=True, report_id=None)
                                    continue
                                if message_type in {"stream_end", "real_stream_end", "incident_end"}:
                                    if send_acks_to_emitter:
                                        send_ack(writer, ok=True, report_id=None)
                                    finish_summary()
                                    continue
                                if message_type not in {"report", ""}:
                                    raise ValueError(f"Unsupported message type in anomaly-only mode: {message_type}")

                                report = normalize_report(message)
                                report_id = report.get("report_id")
                                cache_key = anomaly_report_cache_key(report)
                                output = archive.get(report)
                                if output is None:
                                    output = _anomaly_only_output_for_report(
                                        report,
                                        anomaly_detector=anomaly_detector,
                                        allowed_effects=allowed_effects,
                                        allowed_incidents=allowed_incidents,
                                        anomaly_min_score_for_full_observation=anomaly_min_score_for_full_observation,
                                        anomaly_min_effect_score=anomaly_min_effect_score,
                                        anomaly_min_incident_score=anomaly_min_incident_score,
                                    )
                                    cache_key = archive.put(report, output)
                                else:
                                    # Preserve cache hit info while ensuring current threshold fields are visible.
                                    anomaly_info = output.setdefault("anomaly_only", {})
                                    anomaly_info["min_score_for_full_observation"] = float(anomaly_min_score_for_full_observation)
                                    anomaly_info["min_effect_score"] = float(anomaly_min_effect_score)
                                    anomaly_info["min_incident_score"] = float(anomaly_min_incident_score)

                                topk_selector.add(report, output, cache_key=cache_key)
                                current_date_str, current_hour_str = anomaly_date_hour_from_report(report, output)
                                flushed_records = topk_selector.flush_completed_before(
                                    before_date_str=current_date_str,
                                    before_hour_str=current_hour_str,
                                    archive_dir=anomaly_archive_dir,
                                    batch_runs_dir=anomaly_batch_runs_dir,
                                    passed_images_dir=passed_images_dir,
                                    save_images=save_passed_images,
                                )
                                if flushed_records:
                                    selected_records_all.extend(flushed_records)
                                    log(
                                        f"Flushed {len(flushed_records)} top-K anomaly candidates for completed hour(s) "
                                        f"before {current_date_str}T{current_hour_str}:00."
                                    )
                                    log_selected_records_by_source(
                                        flushed_records,
                                        title=(
                                            "Top-K reports selected for observation in completed hour block(s) "
                                            f"before {current_date_str}T{current_hour_str}:00"
                                        ),
                                    )
                                _update_anomaly_only_summary(summary, report, output)
                                processed += 1

                                line_out = json.dumps(output, ensure_ascii=False)
                                if print_anomaly_outputs:
                                    print(line_out, flush=True)
                                if output_handle is not None:
                                    output_handle.write(line_out + "\n")
                                    output_handle.flush()

                                candidate = output.get("anomaly_only", {}).get("candidate_for_full_observation")
                                modality = normalize_anomaly_modality(report, output)
                                log(
                                    f"Anomaly scored report {report_id}: "
                                    f"source={output.get('sensor_type')}, modality={modality}, "
                                    f"raw_candidate={candidate}, "
                                    f"score={output.get('anomaly_only', {}).get('anomaly_score')}"
                                )

                                if send_acks_to_emitter:
                                    send_ack(writer, ok=True, report_id=report_id)

                            except Exception as exc:
                                log(f"Error in anomaly-only connection {connection_count}, line {line_number}: {exc}")
                                traceback.print_exc(file=sys.stderr)
                                if send_acks_to_emitter:
                                    try:
                                        send_ack(writer, ok=False, report_id=report_id, error=str(exc))
                                    except Exception:
                                        pass

                log(f"Real-emitter connection {connection_count} closed")
                finish_summary()
    finally:
        if output_handle is not None:
            output_handle.close()
        archive.close()

    return processed

def serve_pipeline(
    *,
    host: str,
    port: int,
    max_connections: Optional[int],
    listen_backlog: int,
    send_acks_to_emitter: bool,
    allowed_effects: Sequence[str],
    allowed_incidents: Sequence[str],
    model_backend: str,
    observation_backend: Optional[Any],
    anomaly_detector: Optional[Any],
    enable_anomaly_preprocessing: bool,
    anomaly_min_score_for_heavy_model: float,
    anomaly_min_effect_score: float,
    anomaly_min_incident_score: float,
    anomaly_skip_low_relevance: bool,
    anomaly_merge_candidates: bool,
    observation_cache: Optional[ObservationModelCache],
    observation_cache_config: Optional[Dict[str, Any]],
    observation_cache_base_dir: Optional[str | Path],
    observation_cache_enabled: bool,
    observation_cache_read: bool,
    observation_cache_write: bool,
    observation_cache_namespace: str,
    incident_specific_observation_cache: bool,
    observation_cache_path_aliases: Optional[Sequence[Any]],
    observation_cache_extra_base_dirs: Optional[Sequence[str | Path]],
    enable_hypothesis_aware_observation: bool,
    hypothesis_observation_coverage_threshold: float,
    hypothesis_observation_max_particles_to_check: int,
    hypothesis_observation_use_resolved_location: bool,
    observation_outputs_path: Optional[str | Path],
    print_observation_outputs: bool,
    incident_specific_outputs: bool,
    batch_output_dir: Optional[str | Path],
    reset_state_between_incidents: bool,
    clear_visualization_between_incidents: bool,
    enable_hypothesis_proposal: bool,
    hypothesis_manager: Optional[HypothesisManager],
    particles_output_path: Optional[str | Path],
    active_set_output_path: Optional[str | Path],
    particle_log_mode: str,
    particle_log_sample_limit: int,
    grid_server: Optional[Any],
    grid_config: Optional[Any],
    display_sensor_observations: bool,
    sensor_observation_layer_name: str,
    sensor_observation_cell_km: float,
    sensor_observation_color: str,
    sensor_observation_color_intensity: int,
    sensor_observation_visible: bool,
    display_ground_truth: bool,
    ground_truth_filename_template: Optional[str],
    ground_truth_cell_km: float,
    ground_truth_layer_prefix: str,
    ground_truth_color: str,
    ground_truth_color_intensity: int,
    ground_truth_visible: bool,
    hypothesis_layer_name: str,
    hypothesis_layer_visible: bool,
    max_active_particles: int,
    proposal_kwargs: Dict[str, Any],
    enable_hypothesis_evaluation: bool,
    hypothesis_evaluator: Optional[HypothesisEvaluator],
    evaluation_output_path: Optional[str | Path],
    spatially_distribute_particles: bool,
    enable_incident_clustering: bool,
    incident_cluster_tracker: Optional[Any],
    candidate_incidents_output_path: Optional[str | Path],
    candidate_incidents_state_path: Optional[str | Path],
    incident_cluster_layer_name: str,
    incident_cluster_layer_visible: bool,
    max_cluster_display_cells_per_candidate: int,
    enable_incident_prediction: bool,
    incident_prediction_interval_hours: float,
    incident_prediction_tracker: Optional[Any],
    incident_predictions_output_path: Optional[str | Path],
    incident_predictions_state_path: Optional[str | Path],
    incident_prediction_layer_name: str,
    incident_prediction_layer_visible: bool,
    incident_prediction_coverage_layer_name: str,
    incident_prediction_coverage_layer_visible: bool,
    high_level_incident_prediction_layer_name: str,
    high_level_incident_prediction_layer_visible: bool,
    enable_incident_composition: bool,
    incident_composition_tracker: Optional[Any],
    incident_compositions_output_path: Optional[str | Path],
    incident_compositions_state_path: Optional[str | Path],
    incident_composition_layer_name: str,
    incident_composition_layer_visible: bool,
    max_composition_display_cells_per_record: int,
    max_prediction_display_cells_per_record: int,
    max_prediction_coverage_display_cells_per_record: int,
    enable_bounded_retrospective_scoring: bool = True,
    retrospective_lookback_hours: float = 3.0,
    retrospective_max_observations: int = 80,
    retrospective_min_predicted_coverage: float = 0.25,
    retrospective_time_decay_hours: Optional[float] = None,
    observation_history_max_records: int = 1000,
    lazy_negative_retriever: Optional[LazyNegativeObservationCacheRetriever] = None,
    enable_lazy_negative_retrieval: bool = False,
    lazy_negative_max_per_hour: int = 3,
    lazy_negative_max_candidates: int = 20000,
    pause_on_incident_prediction: bool = False,
    pause_prediction_min_confidence: float = 0.0,
    incident_prediction_pause_message: str = "Press Enter to continue streaming after inspecting the incident prediction...",
    preserve_incident_prediction_layers_between_incidents: bool = False,
    enable_result_exports: bool = True,
    results_base_dir: str | Path = Path("evaluation/results"),
    baseline_name: str = "incidentlens",
    baseline_tracker: Optional[Any] = None,
    observation_output_transform: Optional[Any] = None,
    visualize_baseline_predictions: bool = True,
    max_baseline_display_predictions: int = 80,
    max_baseline_display_cells_per_prediction: int = 40,
    skip_completed_experiments: bool = True,
) -> int:
    processed = 0
    connection_count = 0
    observation_output_handle = None
    current_incident_context: Optional[Dict[str, Any]] = None
    current_incident_result_dir: Optional[Path] = None
    current_incident_skip_reason: Optional[str] = None
    current_skipped_report_count = 0
    current_incident_wall_start: Optional[float] = None
    skipped_real_result_dirs_logged: set[str] = set()
    # Real-data skip-completed must be decided only once per date bucket.
    # Otherwise the first processed observation writes low_level/high_level/timing
    # JSONs and all later observations for that same date look "completed" and
    # get skipped inside the very same stream.
    active_real_result_dirs_this_stream: set[str] = set()
    skipped_real_result_dirs_this_stream: set[str] = set()
    current_observation_cache = observation_cache

    # Current output paths can switch at incident_start.
    current_observation_outputs_path = observation_outputs_path
    current_particles_output_path = particles_output_path
    current_active_set_output_path = active_set_output_path
    current_evaluation_output_path = evaluation_output_path
    current_candidate_incidents_output_path = candidate_incidents_output_path
    current_candidate_incidents_state_path = candidate_incidents_state_path
    current_incident_predictions_output_path = incident_predictions_output_path
    current_incident_predictions_state_path = incident_predictions_state_path
    current_incident_compositions_output_path = incident_compositions_output_path
    current_incident_compositions_state_path = incident_compositions_state_path
    current_pipeline_timings_path = (
        Path(observation_outputs_path).parent / "pipeline_timings.jsonl"
        if observation_outputs_path is not None
        else None
    )
    visualization_state: Dict[str, Any] = {
        "last_ground_truth_step": object(),
        "geo_manager": None,
        "active_ground_truth_layers": [],
    }
    prediction_interval = timedelta(hours=max(0.0, float(incident_prediction_interval_hours)))
    last_incident_prediction_observation_time: Optional[datetime] = None
    paused_prediction_ids: set[str] = set()
    observation_history: List[Dict[str, Any]] = []

    def close_observation_handle() -> None:
        nonlocal observation_output_handle
        if observation_output_handle is not None:
            observation_output_handle.close()
            observation_output_handle = None

    def open_observation_handle(path: Optional[str | Path]) -> None:
        nonlocal observation_output_handle
        close_observation_handle()
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            observation_output_handle = path.open("w", encoding="utf-8")

    def start_incident(message: Dict[str, Any]) -> None:
        nonlocal current_incident_context, current_observation_cache
        nonlocal current_incident_result_dir, current_incident_skip_reason, current_skipped_report_count, current_incident_wall_start
        nonlocal current_observation_outputs_path, current_particles_output_path, current_active_set_output_path
        nonlocal current_evaluation_output_path, current_candidate_incidents_output_path, current_candidate_incidents_state_path
        nonlocal current_incident_predictions_output_path, current_incident_predictions_state_path
        nonlocal current_incident_compositions_output_path, current_incident_compositions_state_path
        nonlocal current_pipeline_timings_path
        nonlocal last_incident_prediction_observation_time
        nonlocal paused_prediction_ids
        nonlocal observation_history

        current_incident_context = incident_context_from_control(message)
        current_incident_wall_start = None
        context = current_incident_context
        current_incident_result_dir = (
            result_output_dir_for_report(
                results_base_dir=results_base_dir,
                context=context,
                report={},
                output={},
            )
            if enable_result_exports
            else None
        )
        current_incident_skip_reason = None
        current_skipped_report_count = 0

        if skip_completed_experiments and current_incident_result_dir is not None:
            completion_status = result_destination_completion_status(current_incident_result_dir)
            if completion_status.get("complete"):
                close_observation_handle()
                current_incident_skip_reason = "completed_result_destination"
                log(
                    "Skipping completed incident run: "
                    f"{context.get('incident_name')} ({context.get('run_index')}/{context.get('num_runs')}); "
                    f"result_dir={current_incident_result_dir}; "
                    f"completion={json.dumps(completion_status, ensure_ascii=False, sort_keys=True)}"
                )
                return

        current_incident_wall_start = time.perf_counter()
        visualization_state["last_ground_truth_step"] = object()
        visualization_state["geo_manager"] = None
        visualization_state["active_ground_truth_layers"] = []
        last_incident_prediction_observation_time = None
        if not preserve_incident_prediction_layers_between_incidents:
            paused_prediction_ids.clear()
        observation_history.clear()
        if baseline_tracker is not None and hasattr(baseline_tracker, "reset"):
            try:
                baseline_tracker.reset()
            except Exception as exc:
                log(f"WARNING: could not reset baseline tracker {baseline_name}: {exc}")

        if reset_state_between_incidents:
            reset_pipeline_state_for_incident(
                hypothesis_manager=hypothesis_manager,
                incident_cluster_tracker=incident_cluster_tracker,
                incident_prediction_tracker=incident_prediction_tracker,
                incident_composition_tracker=incident_composition_tracker,
                anomaly_detector=anomaly_detector,
            )
        if clear_visualization_between_incidents:
            clear_dynamic_layers_for_incident(
                grid_server=grid_server,
                hypothesis_layer_name=hypothesis_layer_name,
                incident_cluster_layer_name=incident_cluster_layer_name,
                incident_prediction_layer_name=incident_prediction_layer_name,
                incident_prediction_coverage_layer_name=incident_prediction_coverage_layer_name,
                high_level_incident_prediction_layer_name=high_level_incident_prediction_layer_name,
                incident_composition_layer_name=incident_composition_layer_name,
                preserve_incident_prediction_layers=preserve_incident_prediction_layers_between_incidents,
            )

        if incident_specific_outputs and batch_output_dir is not None:
            paths = make_incident_paths(batch_output_dir, context)
            run_dir = paths["run_dir"]
            run_dir.mkdir(parents=True, exist_ok=True)
            with paths["metadata_path"].open("w", encoding="utf-8") as outfile:
                json.dump(context, outfile, ensure_ascii=False, indent=2, sort_keys=True)
                outfile.write("\n")

            current_observation_outputs_path = paths["observation_outputs_path"]
            current_particles_output_path = paths["particles_output_path"]
            current_active_set_output_path = paths["active_set_output_path"]
            current_evaluation_output_path = paths["evaluation_output_path"]
            current_candidate_incidents_output_path = paths["candidate_incidents_output_path"]
            current_candidate_incidents_state_path = paths["candidate_incidents_state_path"]
            current_incident_predictions_output_path = paths["incident_predictions_output_path"]
            current_incident_predictions_state_path = paths["incident_predictions_state_path"]
            current_incident_compositions_output_path = paths["incident_compositions_output_path"]
            current_incident_compositions_state_path = paths["incident_compositions_state_path"]
            current_pipeline_timings_path = paths["pipeline_timings_path"]

            for path in [
                current_particles_output_path,
                current_evaluation_output_path,
                current_candidate_incidents_output_path,
                current_incident_predictions_output_path,
                current_incident_compositions_output_path,
                current_pipeline_timings_path,
            ]:
                truncate_path_if_exists(path)
            open_observation_handle(current_observation_outputs_path)
        elif observation_output_handle is None:
            open_observation_handle(current_observation_outputs_path)

        current_observation_cache = build_incident_observation_cache(
            base_cache_dir=observation_cache_base_dir,
            context=context,
            enabled=observation_cache_enabled,
            read=observation_cache_read,
            write=observation_cache_write,
            namespace=observation_cache_namespace,
            incident_specific=incident_specific_observation_cache,
            fallback_cache=observation_cache,
            path_aliases=observation_cache_path_aliases,
            extra_base_cache_dirs=observation_cache_extra_base_dirs,
        )
        cache_dir = getattr(current_observation_cache, "cache_dir", None)
        log(
            "Started incident run: "
            f"{context.get('incident_name')} ({context.get('run_index')}/{context.get('num_runs')}); "
            f"outputs={Path(current_observation_outputs_path).parent if current_observation_outputs_path else None}; "
            f"cache={cache_dir}"
        )

    def end_incident(message: Dict[str, Any]) -> None:
        nonlocal current_incident_skip_reason, current_skipped_report_count, current_incident_result_dir, current_incident_wall_start
        name = message.get("incident_name") or (current_incident_context or {}).get("incident_name")
        if current_incident_skip_reason:
            log(
                f"Finished skipped incident run: {name}; "
                f"reports_skipped={current_skipped_report_count}; "
                f"reason={current_incident_skip_reason}"
            )
        else:
            log(f"Finished incident run: {name}; reports_sent={message.get('reports_sent')}")
            if enable_result_exports and current_incident_result_dir is not None:
                try:
                    scope = {
                        "kind": "synthetic",
                        "incident_name": (current_incident_context or {}).get("incident_name"),
                        "batch_root_name": (current_incident_context or {}).get("batch_root_name"),
                        "run_index": (current_incident_context or {}).get("run_index"),
                    }
                    wall_clock_seconds = (
                        time.perf_counter() - current_incident_wall_start
                        if current_incident_wall_start is not None
                        else None
                    )
                    ensure_empty_result_summaries(
                        result_dir=current_incident_result_dir,
                        scope=scope,
                    )
                    finalize_timing_result(
                        result_dir=current_incident_result_dir,
                        scope=scope,
                        wall_clock_seconds=wall_clock_seconds,
                        reports_sent=message.get("reports_sent"),
                        extra={
                            "source": "incident_end",
                            "duplicate_factor": message.get("duplicate_factor"),
                            "multi_level_incident": message.get("multi_level_incident"),
                        },
                    )
                    write_result_completion_marker(
                        current_incident_result_dir,
                        scope=scope,
                        baseline_name=baseline_name,
                        reports_sent=message.get("reports_sent"),
                    )
                except Exception as exc:
                    log(f"WARNING: could not finalize result timing/completion marker for {name}: {exc}")
        close_observation_handle()
        current_incident_skip_reason = None
        current_skipped_report_count = 0
        current_incident_wall_start = None
        current_incident_result_dir = None

    try:
        if not incident_specific_outputs:
            open_observation_handle(observation_outputs_path)
            current_pipeline_timings_path = (
                Path(observation_outputs_path).parent / "pipeline_timings.jsonl"
                if observation_outputs_path is not None
                else None
            )
            for path in [particles_output_path, evaluation_output_path, candidate_incidents_output_path, incident_predictions_output_path, incident_compositions_output_path, current_pipeline_timings_path]:
                truncate_path_if_exists(path)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_sock:
            server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_sock.bind((host, port))
            server_sock.listen(listen_backlog)
            log(f"Listening for parser reports on {host}:{port}")

            while max_connections is None or connection_count < max_connections:
                conn, addr = server_sock.accept()
                connection_count += 1
                log(f"Accepted parser connection from {addr[0]}:{addr[1]}")

                with conn:
                    reader = conn.makefile("r", encoding="utf-8")
                    writer = conn.makefile("w", encoding="utf-8", newline="\n")
                    with reader, writer:
                        for line_number, line in enumerate(reader, start=1):
                            stripped = line.strip()
                            if not stripped:
                                continue

                            report_id = None
                            try:
                                message = json.loads(stripped)
                                if not isinstance(message, dict):
                                    raise ValueError("JSON value is not an object")

                                message_type = str(message.get("type") or "report").strip().lower()

                                # Synthetic emitters use incident_start/incident_end to delimit
                                # one incident folder.  The real emitter uses stream_start/
                                # stream_end to delimit an ordered real-data replay chunk.  The
                                # real stream controls must be ACKed, but they must not create a
                                # synthetic incident context because real-data result export is
                                # organized by observation date.
                                if message_type == "incident_start":
                                    start_incident(message)
                                    if send_acks_to_emitter:
                                        send_ack(writer, ok=True, report_id=None)
                                    continue
                                if message_type == "incident_end":
                                    end_incident(message)
                                    if send_acks_to_emitter:
                                        send_ack(writer, ok=True, report_id=None)
                                    continue
                                if message_type in {"stream_start", "real_stream_start"}:
                                    log(
                                        "Received real-data stream_start control message; "
                                        f"num_reports={message.get('num_reports')}, source={message.get('source')}"
                                    )
                                    # Reset per-stream real-data skip bookkeeping.  Each stream is
                                    # one ordered replay chunk; skip-completed decisions should be
                                    # made against files that existed before this stream processed a
                                    # date, not against files written by earlier observations in the
                                    # same date bucket.
                                    active_real_result_dirs_this_stream.clear()
                                    skipped_real_result_dirs_this_stream.clear()
                                    if send_acks_to_emitter:
                                        send_ack(writer, ok=True, report_id=None)
                                    continue
                                if message_type in {"stream_end", "real_stream_end"}:
                                    log(
                                        "Received real-data stream_end control message; "
                                        f"reports_sent={message.get('reports_sent')}, source={message.get('source')}"
                                    )
                                    if send_acks_to_emitter:
                                        send_ack(writer, ok=True, report_id=None)
                                    continue
                                if message_type not in {"report", ""}:
                                    raise ValueError(f"Unsupported message type: {message_type}")

                                report = normalize_report(message)
                                report_id = report.get("report_id")

                                if current_incident_skip_reason is not None:
                                    current_skipped_report_count += 1
                                    if current_skipped_report_count == 1:
                                        log(
                                            "Skipping reports for completed incident "
                                            f"{(current_incident_context or {}).get('incident_name')}; "
                                            f"result_dir={current_incident_result_dir}"
                                        )
                                    if send_acks_to_emitter:
                                        send_ack(writer, ok=True, report_id=report_id)
                                    continue

                                if (
                                    skip_completed_experiments
                                    and enable_result_exports
                                    and current_incident_context is None
                                ):
                                    real_result_dir = result_output_dir_for_report(
                                        results_base_dir=results_base_dir,
                                        context=None,
                                        report=report,
                                        output=None,
                                    )
                                    key = str(real_result_dir)
                                    if key in skipped_real_result_dirs_this_stream:
                                        if send_acks_to_emitter:
                                            send_ack(writer, ok=True, report_id=report_id)
                                        continue
                                    if key not in active_real_result_dirs_this_stream:
                                        if result_destination_has_final_jsons(real_result_dir):
                                            skipped_real_result_dirs_this_stream.add(key)
                                            if key not in skipped_real_result_dirs_logged:
                                                skipped_real_result_dirs_logged.add(key)
                                                log(f"Skipping pre-existing completed real-data result bucket: {real_result_dir}")
                                            if send_acks_to_emitter:
                                                send_ack(writer, ok=True, report_id=report_id)
                                            continue
                                        active_real_result_dirs_this_stream.add(key)
                                        log(f"Processing real-data result bucket: {real_result_dir}")

                                observation_dt = parse_observation_datetime(report.get("report_date"))
                                cadence_dt = observation_dt or datetime.now(timezone.utc)
                                run_incident_prediction_now = False
                                prediction_skip_reason: Optional[str] = None
                                if enable_incident_prediction:
                                    if prediction_interval.total_seconds() <= 0:
                                        run_incident_prediction_now = True
                                    elif last_incident_prediction_observation_time is None:
                                        run_incident_prediction_now = True
                                    elif cadence_dt >= last_incident_prediction_observation_time + prediction_interval:
                                        run_incident_prediction_now = True
                                    else:
                                        prediction_skip_reason = "cadence_wait"
                                else:
                                    prediction_skip_reason = "disabled"
                                if observation_output_handle is None:
                                    # Backward compatibility: old emitters may send reports without incident_start.
                                    open_observation_handle(current_observation_outputs_path)

                                _visualization_start = time.perf_counter()
                                display_report_visualization(
                                    report,
                                    context=current_incident_context,
                                    state=visualization_state,
                                    grid_server=grid_server,
                                    grid_config=grid_config,
                                    display_sensor_observations=display_sensor_observations,
                                    sensor_observation_layer_name=sensor_observation_layer_name,
                                    sensor_observation_cell_km=sensor_observation_cell_km,
                                    sensor_observation_color=sensor_observation_color,
                                    sensor_observation_color_intensity=sensor_observation_color_intensity,
                                    sensor_observation_visible=sensor_observation_visible,
                                    display_ground_truth=display_ground_truth,
                                    ground_truth_filename_template=ground_truth_filename_template,
                                    ground_truth_cell_km=ground_truth_cell_km,
                                    ground_truth_layer_prefix=ground_truth_layer_prefix,
                                    ground_truth_color=ground_truth_color,
                                    ground_truth_color_intensity=ground_truth_color_intensity,
                                    ground_truth_visible=ground_truth_visible,
                                )
                                _preprocess_visualization_seconds = time.perf_counter() - _visualization_start

                                output = process_one_report(
                                    report,
                                    allowed_effects=allowed_effects,
                                    allowed_incidents=allowed_incidents,
                                    model_backend=model_backend,
                                    observation_backend=observation_backend,
                                    anomaly_detector=anomaly_detector,
                                    enable_anomaly_preprocessing=enable_anomaly_preprocessing,
                                    anomaly_min_score_for_heavy_model=anomaly_min_score_for_heavy_model,
                                    anomaly_min_effect_score=anomaly_min_effect_score,
                                    anomaly_min_incident_score=anomaly_min_incident_score,
                                    anomaly_skip_low_relevance=anomaly_skip_low_relevance,
                                    anomaly_merge_candidates=anomaly_merge_candidates,
                                    observation_cache=current_observation_cache,
                                    observation_cache_config=observation_cache_config,
                                    enable_hypothesis_aware_observation=enable_hypothesis_aware_observation,
                                    hypothesis_observation_coverage_threshold=hypothesis_observation_coverage_threshold,
                                    hypothesis_observation_max_particles_to_check=hypothesis_observation_max_particles_to_check,
                                    hypothesis_observation_use_resolved_location=hypothesis_observation_use_resolved_location,
                                    observation_output_handle=observation_output_handle,
                                    print_observation_outputs=print_observation_outputs,
                                    enable_hypothesis_proposal=enable_hypothesis_proposal,
                                    hypothesis_manager=hypothesis_manager,
                                    particles_output_path=current_particles_output_path,
                                    active_set_output_path=current_active_set_output_path,
                                    particle_log_mode=particle_log_mode,
                                    particle_log_sample_limit=particle_log_sample_limit,
                                    grid_server=grid_server,
                                    hypothesis_layer_name=hypothesis_layer_name,
                                    hypothesis_layer_visible=hypothesis_layer_visible,
                                    max_active_particles=max_active_particles,
                                    proposal_kwargs=proposal_kwargs,
                                    enable_hypothesis_evaluation=enable_hypothesis_evaluation,
                                    hypothesis_evaluator=hypothesis_evaluator,
                                    evaluation_output_path=current_evaluation_output_path,
                                    spatially_distribute_particles=spatially_distribute_particles,
                                    enable_incident_clustering=enable_incident_clustering,
                                    incident_cluster_tracker=incident_cluster_tracker,
                                    candidate_incidents_output_path=current_candidate_incidents_output_path,
                                    candidate_incidents_state_path=current_candidate_incidents_state_path,
                                    incident_cluster_layer_name=incident_cluster_layer_name,
                                    incident_cluster_layer_visible=incident_cluster_layer_visible,
                                    max_cluster_display_cells_per_candidate=max_cluster_display_cells_per_candidate,
                                    enable_incident_prediction=enable_incident_prediction,
                                    run_incident_prediction_this_observation=run_incident_prediction_now,
                                    incident_prediction_skipped_reason=prediction_skip_reason,
                                    incident_prediction_tracker=incident_prediction_tracker,
                                    incident_predictions_output_path=current_incident_predictions_output_path,
                                    incident_predictions_state_path=current_incident_predictions_state_path,
                                    incident_prediction_layer_name=incident_prediction_layer_name,
                                    incident_prediction_layer_visible=incident_prediction_layer_visible,
                                    incident_prediction_coverage_layer_name=incident_prediction_coverage_layer_name,
                                    incident_prediction_coverage_layer_visible=incident_prediction_coverage_layer_visible,
                                    high_level_incident_prediction_layer_name=high_level_incident_prediction_layer_name,
                                    high_level_incident_prediction_layer_visible=high_level_incident_prediction_layer_visible,
                                    enable_incident_composition=enable_incident_composition,
                                    incident_composition_tracker=incident_composition_tracker,
                                    incident_compositions_output_path=current_incident_compositions_output_path,
                                    incident_compositions_state_path=current_incident_compositions_state_path,
                                    incident_composition_layer_name=incident_composition_layer_name,
                                    incident_composition_layer_visible=incident_composition_layer_visible,
                                    max_composition_display_cells_per_record=max_composition_display_cells_per_record,
                                    max_prediction_display_cells_per_record=max_prediction_display_cells_per_record,
                                    max_prediction_coverage_display_cells_per_record=max_prediction_coverage_display_cells_per_record,
                                    observation_history=observation_history,
                                    enable_bounded_retrospective_scoring=enable_bounded_retrospective_scoring,
                                    retrospective_lookback_hours=retrospective_lookback_hours,
                                    retrospective_max_observations=retrospective_max_observations,
                                    retrospective_min_predicted_coverage=retrospective_min_predicted_coverage,
                                    retrospective_time_decay_hours=retrospective_time_decay_hours,
                                    lazy_negative_retriever=lazy_negative_retriever,
                                    enable_lazy_negative_retrieval=enable_lazy_negative_retrieval,
                                    lazy_negative_max_per_hour=lazy_negative_max_per_hour,
                                    lazy_negative_max_candidates=lazy_negative_max_candidates,
                                    observation_output_transform=observation_output_transform,
                                )
                                output.setdefault("_timing", {})["preprocess_visualization"] = round(float(_preprocess_visualization_seconds), 6)
                                output["_timing"]["total_with_preprocess_visualization"] = round(
                                    float(output["_timing"].get("total_process_one_report", 0.0))
                                    + float(_preprocess_visualization_seconds),
                                    6,
                                )
                                if enable_bounded_retrospective_scoring:
                                    observation_history.append(output)
                                    max_history = max(0, int(observation_history_max_records))
                                    if max_history and len(observation_history) > max_history:
                                        del observation_history[:-max_history]
                                if baseline_tracker is not None:
                                    _baseline_start = time.perf_counter()
                                    try:
                                        baseline_summary = baseline_tracker.update(output)
                                    except Exception as exc:
                                        baseline_summary = {
                                            "baseline_name": baseline_name,
                                            "ran": False,
                                            "error": str(exc),
                                        }
                                        log(f"WARNING: baseline {baseline_name} update failed for report {report_id}: {exc}")
                                    output["baseline"] = baseline_summary
                                    output.setdefault("_timing", {})["baseline_update"] = round(time.perf_counter() - _baseline_start, 6)
                                    if visualize_baseline_predictions and grid_server is not None and hasattr(baseline_tracker, "visible_predictions"):
                                        _baseline_viz_start = time.perf_counter()
                                        try:
                                            baseline_predictions = list(baseline_tracker.visible_predictions())
                                            cell_km_value = float(getattr(grid_config, "cell_km", sensor_observation_cell_km))
                                            viz_result = highlight_baseline_incident_predictions(
                                                grid_server,
                                                baseline_predictions,
                                                grid_config=grid_config,
                                                layer_name=incident_prediction_layer_name,
                                                visible=incident_prediction_layer_visible,
                                                cell_km=cell_km_value,
                                                max_predictions=max_baseline_display_predictions,
                                                max_cells_per_prediction=max_baseline_display_cells_per_prediction,
                                                color="white",
                                            )
                                            baseline_summary["visualized_predictions"] = len(baseline_predictions)
                                            if isinstance(viz_result, dict):
                                                baseline_summary["visualization_num_cells"] = viz_result.get("num_cells", len(viz_result.get("data", []) if isinstance(viz_result.get("data"), list) else []))
                                        except Exception as exc:
                                            baseline_summary["visualization_error"] = str(exc)
                                            log(f"WARNING: baseline {baseline_name} visualization failed for report {report_id}: {exc}")
                                        output.setdefault("_timing", {})["visualize_baseline_predictions"] = round(time.perf_counter() - _baseline_viz_start, 6)
                                processed += 1
                                if (output.get("incident_prediction") or {}).get("ran"):
                                    last_incident_prediction_observation_time = cadence_dt
                                hp = output.get("hypothesis_proposal", {}) or {}
                                he = output.get("hypothesis_evaluation", {}) or {}
                                ic = output.get("incident_clustering", {}) or {}
                                ip = output.get("incident_prediction", {}) or {}
                                ico = output.get("incident_composition", {}) or {}
                                cache_status = ((output.get("model") or {}).get("cache") or {}).get("status")
                                if current_pipeline_timings_path is not None:
                                    append_jsonl(
                                        current_pipeline_timings_path,
                                        [
                                            {
                                                "report_id": report_id,
                                                "report_date": output.get("report_date"),
                                                "sensor_type": output.get("sensor_type"),
                                                "cache_status": cache_status,
                                                "cache_hit": str(cache_status or "").startswith("hit"),
                                                "hypothesis_proposal": hp,
                                                "hypothesis_retrospective_evaluation": output.get("hypothesis_retrospective_evaluation"),
                                                "incident_clustering": ic,
                                                "incident_prediction": ip,
                                                "incident_composition": ico,
                                                "baseline": output.get("baseline"),
                                                "stage_status": {
                                                    "incident_prediction": stage_run_label(ip),
                                                    "incident_composition": stage_run_label(ico),
                                                },
                                                "timing_seconds": output.get("_timing", {}),
                                                "resource_usage": output.get("_resource_usage", {}),
                                            }
                                        ],
                                    )
                                if enable_result_exports:
                                    try:
                                        result_dir = result_output_dir_for_report(
                                            results_base_dir=results_base_dir,
                                            context=current_incident_context,
                                            report=report,
                                            output=output,
                                        )
                                        if current_incident_context is not None:
                                            result_scope = {
                                                "kind": "synthetic",
                                                "incident_name": current_incident_context.get("incident_name"),
                                                "batch_root_name": current_incident_context.get("batch_root_name"),
                                                "run_index": current_incident_context.get("run_index"),
                                            }
                                        else:
                                            result_scope = {
                                                "kind": "real",
                                                "date": _observation_date_yyyymmdd(report, output),
                                            }
                                        if baseline_tracker is not None and hasattr(baseline_tracker, "export_result_summaries"):
                                            baseline_tracker.export_result_summaries(
                                                result_dir=result_dir,
                                                scope={**result_scope, "baseline_name": baseline_name},
                                                last_output=output,
                                            )
                                        else:
                                            export_result_summaries(
                                                result_dir=result_dir,
                                                report=report,
                                                output=output,
                                                incident_prediction_tracker=incident_prediction_tracker,
                                                incident_composition_tracker=incident_composition_tracker,
                                                scope=result_scope,
                                            )
                                    except Exception as exc:
                                        log(f"WARNING: result summary export failed for report {report_id}: {exc}")

                                log(
                                    f"obs={report_id} "
                                    f"sensor={output.get('sensor_type')} "
                                    f"cache={cache_hit_from_status(cache_status)}({cache_status or 'none'}) "
                                    f"predict={stage_run_label(ip)} "
                                    f"compose={stage_run_label(ico)} "
                                    f"{compact_timing_summary(output.get('_timing'))}"
                                )

                                if (
                                    pause_on_incident_prediction
                                    and bool(ip.get("ran"))
                                    and incident_prediction_tracker is not None
                                    and hasattr(incident_prediction_tracker, "visible_predictions")
                                ):
                                    try:
                                        pause_predictions = list(incident_prediction_tracker.visible_predictions())
                                    except Exception:
                                        pause_predictions = []
                                    _pause_for_new_incident_predictions(
                                        predictions=pause_predictions,
                                        paused_prediction_ids=paused_prediction_ids,
                                        report_id=report_id,
                                        min_confidence=pause_prediction_min_confidence,
                                        pause_message=incident_prediction_pause_message,
                                    )

                                if send_acks_to_emitter:
                                    send_ack(writer, ok=True, report_id=report_id)

                            except Exception as exc:
                                log(f"Error processing connection {connection_count}, line {line_number}: {exc}")
                                traceback.print_exc(file=sys.stderr)
                                if send_acks_to_emitter:
                                    try:
                                        send_ack(writer, ok=False, report_id=report_id, error=str(exc))
                                    except Exception:
                                        pass

                log(f"Parser connection {connection_count} closed")

    finally:
        close_observation_handle()

    return processed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the streaming incident-detection pipeline. The incident type "
            "vocabulary is required and must be a text file with one allowed "
            "incident type per line."
        )
    )
    parser.add_argument(
        "--incident-types",
        "--incident-type-list",
        dest="incident_type_list_path",
        required=True,
        type=Path,
        help=(
            "Required path to a line-separated incident type vocabulary. "
            "Observation, hypothesis proposal, and incident prediction are "
            "restricted to these terms."
        ),
    )
    parser.add_argument(
        "--baseline",
        "--method",
        dest="baseline_name",
        default="incidentlens",
        choices=[
            "incidentlens",
            "direct_observation",
            "space_time_clustering",
            "late_fusion_voting",
            "hotspot_scan",
            "satscan_background",
            "hawkes_event_detector",
            "text_only_clustering",
            "generic_propagation",
            "generic_all",
        ],
        help=(
            "Method to run. 'incidentlens' is the full pipeline. Observation-stream baselines "
            "consume observation-model outputs directly, including 'text_only_clustering', "
            "'satscan_background', and 'hawkes_event_detector'. "
            "'generic_propagation' keeps real incident labels but uses a shared generic "
            "propagation template. 'generic_all' uses generic internal proposal/source/"
            "clustering priors while the final low-level prediction must still choose from "
            "the provided incident type list."
        ),
    )
    parser.add_argument(
        "--baseline-config",
        dest="baseline_config",
        default=None,
        type=Path,
        help="Optional JSON config for a streaming observation baseline.",
    )
    parser.add_argument(
        "--observation-model-backend",
        choices=["heuristic", "openai", "langchain"],
        default=None,
        help=(
            "Observation classification backend. Default: langchain. Use heuristic "
            "for local protocol/smoke tests without model API calls."
        ),
    )
    parser.add_argument(
        "--results-folder",
        dest="results_folder",
        default=None,
        help=(
            "Optional run/batch folder name under evaluation/results/<method>/. For example, "
            "--baseline incidentlens --results-folder my_batch writes to "
            "evaluation/results/incidentlens/my_batch/<incident_or_date>/. If omitted, "
            "results go directly under evaluation/results/<method>/<incident_or_date>/."
        ),
    )
    parser.add_argument("--runtime-root", default=None, type=Path, help="Writable root for outputs, temp state, hypotheses, and incident state.")
    parser.add_argument("--results-root", default=None, type=Path, help="Writable root containing per-method evaluation results.")
    parser.add_argument("--observation-cache-root", default=None, type=Path, help="Cache root for synthetic/by-incident observation-model outputs.")
    parser.add_argument("--real-observation-cache-root", default=None, type=Path, help="Cache root for real-data observation-model outputs.")
    parser.add_argument(
        "--skip-completed",
        dest="skip_completed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Skip incident/date cases whose final result JSONs already exist under the "
            "target evaluation/results/<method>/<results-folder>/ destination. "
            "Use --no-skip-completed to force recomputation."
        ),
    )
    parser.add_argument(
        "--anomaly-preprocessing",
        dest="anomaly_preprocessing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable anomaly preprocessing before expensive observation-model calls. "
            "Default comes from the in-file ENABLE_ANOMALY_PREPROCESSING setting. "
            "Use --anomaly-preprocessing for real-data experiments and "
            "--no-anomaly-preprocessing for synthetic/baseline reruns when desired."
        ),
    )
    parser.add_argument(
        "--enable-anomaly-preprocessing",
        dest="anomaly_preprocessing",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--disable-anomaly-preprocessing",
        dest="anomaly_preprocessing",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--anomaly-skip-low-relevance",
        dest="anomaly_skip_low_relevance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "When anomaly preprocessing is enabled, allow low-relevance reports to skip the "
            "heavy observation model. Use --no-anomaly-skip-low-relevance for timing runs "
            "where both anomaly detection and the observation model should run on every report."
        ),
    )
    parser.add_argument(
        "--observation-cache",
        dest="observation_cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable the observation-model cache entirely. Use --no-observation-cache "
            "for timing runs that must force fresh anomaly and observation-model execution."
        ),
    )
    parser.add_argument(
        "--observation-cache-read",
        dest="observation_cache_read",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable reading existing observation-model cache entries.",
    )
    parser.add_argument(
        "--observation-cache-write",
        dest="observation_cache_write",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable writing new observation-model cache entries.",
    )
    parser.add_argument(
        "--anomaly-cache-read",
        dest="anomaly_cache_read",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable reading anomaly-only/preprocessing cache artifacts when applicable.",
    )
    parser.add_argument(
        "--anomaly-cache-write",
        dest="anomaly_cache_write",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable writing anomaly-only/preprocessing cache artifacts when applicable.",
    )
    parser.add_argument(
        "--lazy-negative-retrieval",
        dest="lazy_negative_retrieval",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable lazy retrieval of cached clean-negative real-data observations "
            "for retrospective propagation scoring. Default comes from the in-file setting."
        ),
    )
    parser.add_argument(
        "--lazy-negative-max-per-hour",
        dest="lazy_negative_max_per_hour",
        type=int,
        default=None,
        help="Maximum lazy-retrieved negative observations to use per hour. Default: 3.",
    )
    parser.add_argument(
        "--lazy-negative-cache-root",
        dest="lazy_negative_cache_root",
        type=Path,
        default=None,
        help="Root of real-data observation cache used for lazy negative retrieval.",
    )
    parser.add_argument(
        "--architectural-ablation",
        choices=[
            "full",
            "generic_propagation",
            "generic_all",
            "no_reverse_proposal",
            "no_source_priors",
            "no_hypothesis_diversity",
            "generic_clustering_stability",
        ],
        default="full",
        help="IncidentLens architectural ablation variant. Default is full/no change.",
    )
    parser.add_argument(
        "--max-active-particles",
        type=int,
        default=None,
        help="Override MAX_ACTIVE_PARTICLES for runtime/scalability experiments.",
    )
    parser.add_argument(
        "--max-proposed-particles-per-observation",
        type=int,
        default=None,
        help="Override MAX_PROPOSED_PARTICLES_PER_OBSERVATION.",
    )
    parser.add_argument(
        "--max-source-cells-per-effect",
        type=int,
        default=None,
        help="Override MAX_SOURCE_CELLS_PER_EFFECT.",
    )
    parser.add_argument(
        "--particle-log-mode",
        choices=["off", "summary", "full"],
        default=None,
        help=(
            "Control proposed_particles.jsonl. 'off' disables it, 'summary' writes one compact "
            "row per observation, and 'full' writes every full particle dict. Full mode can create "
            "very large files and is intended only for targeted debugging."
        ),
    )
    parser.add_argument(
        "--particle-log-sample-limit",
        type=int,
        default=None,
        help="In --particle-log-mode summary, keep at most this many sampled compact particles per observation.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    BASELINE_NAME = str(args.baseline_name or "incidentlens").strip()
    BASELINE_CONFIG: Dict[str, Any] = {}
    if args.baseline_config is not None:
        with Path(args.baseline_config).open("r", encoding="utf-8") as infile:
            value = json.load(infile)
        if not isinstance(value, dict):
            raise ValueError(f"Expected JSON object in baseline config: {args.baseline_config}")
        BASELINE_CONFIG = value

    # ------------------------------------------------------------------
    # Development settings: edit these values directly.
    # ------------------------------------------------------------------
    SCRIPT_DIR = Path(__file__).resolve().parent

    config = get_config_util()
    configured_paths = config.get("paths", {})
    RUNTIME_ROOT = Path(
        args.runtime_root
        or os.environ.get("INCIDENTLENS_RUNTIME_ROOT")
        or configured_paths.get("runtime_root", "detection")
    )
    RESULTS_ROOT = Path(
        args.results_root
        or os.environ.get("INCIDENTLENS_RESULTS_ROOT")
        or configured_paths.get("results_root", "evaluation/results")
    )
    openai = config["openai"]
    openai_api_key = openai["api"]
    os.environ["OPENAI_API_KEY"] = openai_api_key

    SOCKET_HOST = "127.0.0.1"
    SOCKET_PORT = 8765
    MAX_CONNECTIONS: Optional[int] = 1  # one batch emitter connection can contain many incident runs
    SEND_ACKS_TO_EMITTER = True

    EFFECTS_PATH = SCRIPT_DIR / "observation_effects.txt"

    # Closed incident-type vocabulary for observation, hypothesis proposal, and
    # final incident prediction.  This file must contain one incident type per
    # line.  It is intentionally provided on the command line so runs cannot
    # accidentally fall back to a stale hardcoded vocabulary.
    INCIDENT_TYPE_LIST_PATH: Path = args.incident_type_list_path.expanduser()
    if not INCIDENT_TYPE_LIST_PATH.is_absolute() and not INCIDENT_TYPE_LIST_PATH.exists():
        script_relative_incident_types = SCRIPT_DIR / INCIDENT_TYPE_LIST_PATH
        if script_relative_incident_types.exists():
            INCIDENT_TYPE_LIST_PATH = script_relative_incident_types
    INCIDENTS_PATH = INCIDENT_TYPE_LIST_PATH

    OBSERVATION_OUTPUTS_PATH = RUNTIME_ROOT / "outputs/observation_model_outputs_stream.jsonl"
    # When the new synthetic_emitter sends incident_start/incident_end control messages,
    # each incident gets its own folder under BATCH_OUTPUT_DIR.
    INCIDENT_SPECIFIC_OUTPUTS = True
    BATCH_OUTPUT_DIR = RUNTIME_ROOT / "outputs/batch_runs"
    RESET_STATE_BETWEEN_INCIDENTS = True
    CLEAR_VISUALIZATION_BETWEEN_INCIDENTS = True
    PRINT_OBSERVATION_OUTPUTS = False

    # Temporary mode: run only the observation model and cache/write its outputs.
    # When True, the pipeline does not initialize or run hypothesis proposal,
    # hypothesis evaluation, incident clustering, or incident prediction.
    # It can still clear the grid server between incident runs so visualization
    # layers from separate experiments do not bleed into each other.
    OBSERVATION_ONLY_MODE = False

    # Run only anomaly detection and summarize which reports would be sent to a
    # future full observation-model pass.  This mode never invokes LLM/VLMs.
    ANOMALY_ONLY_MODE = False
    ANOMALY_ONLY_OUTPUTS_PATH = RUNTIME_ROOT / "outputs/anomaly_only_outputs.jsonl"
    ANOMALY_ONLY_SUMMARY_PATH = RUNTIME_ROOT / "outputs/anomaly_only_summary.json"
    ANOMALY_ARCHIVE_DIR = RUNTIME_ROOT / "outputs/anomaly"
    ANOMALY_BATCH_RUNS_DIR = ANOMALY_ARCHIVE_DIR / "batch_runs"
    ANOMALY_TOP_K_BY_MODALITY = {"text": 4, "image": 6, "timeseries": 6}
    ANOMALY_CACHE_READ = True
    ANOMALY_CACHE_WRITE = True
    if args.anomaly_cache_read is not None:
        ANOMALY_CACHE_READ = bool(args.anomaly_cache_read)
    if args.anomaly_cache_write is not None:
        ANOMALY_CACHE_WRITE = bool(args.anomaly_cache_write)
    ANOMALY_WRITE_JSONL_SHARDS = True
    PRINT_ANOMALY_OUTPUTS = False

    # Debugging: clear detection/temp on each pipeline start and copy image
    # candidates that pass anomaly filtering into detection/temp/passed_images.
    CLEAR_DETECTION_TEMP_ON_START = True
    DETECTION_TEMP_DIR = RUNTIME_ROOT / "temp"
    SAVE_PASSED_ANOMALY_IMAGES = True
    PASSED_ANOMALY_IMAGES_DIR = DETECTION_TEMP_DIR / "passed_images"

    # "heuristic", "openai", or "langchain". Use langchain for the normal
    # cached/full-pipeline path: cache hits bypass LLM calls, cache misses run
    # the observation model and then continue through hypothesis stages.
    MODEL_BACKEND = args.observation_model_backend or "langchain"
    CONFIG_PATH = Path(os.environ.get("URBAN_SYSTEM_CONFIG", "./config.json"))
    LANGCHAIN_MODEL = "gpt-5.4"
    LANGCHAIN_TEMPERATURE = None
    OPENAI_TEXT_MODEL = "gpt-4.1-mini"
    OPENAI_VISION_MODEL = "gpt-4.1-mini"
    OPENAI_TEMPERATURE = 0.0

    # Optional fast anomaly preprocessing before expensive LLM/VLM observation calls.
    # In ANOMALY_ONLY_MODE this is the only model that runs.
    ENABLE_ANOMALY_PREPROCESSING = False
    if args.anomaly_preprocessing is not None:
        ENABLE_ANOMALY_PREPROCESSING = bool(args.anomaly_preprocessing)
    ANOMALY_CONFIG_PATH: Optional[Path] = None
    ANOMALY_USE_TEXT_EMBEDDINGS = True
    ANOMALY_TEXT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    ANOMALY_USE_IMAGE_CLIP = True
    ANOMALY_CLIP_MODEL = "openai/clip-vit-base-patch32"
    ANOMALY_USE_YOLO = False
    ANOMALY_YOLO_MODEL = "yolov8n.pt"
    ANOMALY_USE_RIVER = True
    ANOMALY_TIME_WINDOW_SIZE = 96
    ANOMALY_TIME_MIN_SAMPLES = 8
    ANOMALY_MIN_SCORE_FOR_HEAVY_MODEL = 0.25
    ANOMALY_MIN_EFFECT_SCORE = 0.30
    ANOMALY_MIN_INCIDENT_SCORE = 0.30
    ANOMALY_SKIP_LOW_RELEVANCE = True
    if args.anomaly_skip_low_relevance is not None:
        ANOMALY_SKIP_LOW_RELEVANCE = bool(args.anomaly_skip_low_relevance)
    ANOMALY_MERGE_CANDIDATES = True

    # Optional hypothesis-aware observation routing. Disabled for now because
    # anomaly preprocessing is also disabled; all reports go directly to the
    # configured LLM/VLM observation backend.
    ENABLE_HYPOTHESIS_AWARE_OBSERVATION = False
    HYPOTHESIS_OBSERVATION_COVERAGE_THRESHOLD = 0.05
    HYPOTHESIS_OBSERVATION_MAX_PARTICLES_TO_CHECK = 100
    # Keep this False by default so the routing decision does not itself invoke
    # an LLM for location extraction. Explicit lat/lon sensor reports still work.
    HYPOTHESIS_OBSERVATION_USE_RESOLVED_LOCATION = False

    # Observation-model output cache. This stores the clean object emitted by
    # observation_model.py before hypothesis evaluation/proposal fields are
    # attached. On reruns, cache hits bypass anomaly/LLM/VLM observation
    # processing and feed the cached observation output directly into the
    # hypothesis stages.
    ENABLE_OBSERVATION_CACHE = True
    if args.observation_cache is not None:
        ENABLE_OBSERVATION_CACHE = bool(args.observation_cache)
    OBSERVATION_CACHE_DIR = Path(
        args.observation_cache_root
        or os.environ.get("INCIDENTLENS_OBSERVATION_CACHE_ROOT")
        or configured_paths.get("observation_cache_root", RUNTIME_ROOT / "cache/observation_model/by_incident")
    )
    # Real-emitter reports do not arrive inside synthetic incident_start/end
    # control messages.  They use this fallback cache rooted at
    # detection/cache/observation_model/real_data/<source>/<YYYYMMDD>/.
    OBSERVATION_REAL_DATA_CACHE_DIR = Path(
        args.real_observation_cache_root
        or os.environ.get("INCIDENTLENS_REAL_OBSERVATION_CACHE_ROOT")
        or configured_paths.get("real_observation_cache_root", RUNTIME_ROOT / "cache/observation_model/real_data")
    )
    INCIDENT_SPECIFIC_OBSERVATION_CACHE = True
    OBSERVATION_CACHE_READ = True
    OBSERVATION_CACHE_WRITE = True
    if args.observation_cache_read is not None:
        OBSERVATION_CACHE_READ = bool(args.observation_cache_read)
    if args.observation_cache_write is not None:
        OBSERVATION_CACHE_WRITE = bool(args.observation_cache_write)
    OBSERVATION_CACHE_NAMESPACE = "observation_model.cache.v1"
    # Equivalent absolute parent paths used when probing copied observation
    # caches from another machine.  Each pair is treated bidirectionally by
    # ObservationModelCache, so the current run first tries its normal key and
    # then tries keys computed after rewriting these path prefixes.
    OBSERVATION_CACHE_PATH_ALIASES = configured_paths.get("observation_cache_path_aliases", [])
    # In addition to looking for alias keys in the primary cache directory, also
    # probe these alternate cache roots.  For incident-specific caches the
    # batch/incident subdirectory is appended automatically.
    OBSERVATION_CACHE_EXTRA_BASE_DIRS = [Path(value) for value in configured_paths.get("observation_cache_extra_roots", [])]

    ENABLE_HYPOTHESIS_PROPOSAL = True
    ENABLE_HYPOTHESIS_EVALUATION = True

    USE_GRID_SERVER = True
    GRID_SERVER_URL = "http://127.0.0.1:8000"
    GRID_SERVER_TIMEOUT_SECONDS = 2.0
    GRID_CONFIG_FALLBACK_PATH = SCRIPT_DIR / "config.json"
    CLEAR_SERVER_VISUALIZATION_ON_START = True
    PRESERVE_STATIC_LAYERS_ON_CLEAR = True
    HYPOTHESIS_LAYER_NAME = "source_hypotheses"
    HYPOTHESIS_LAYER_VISIBLE = True

    # Report/GT visualization driven by full_pipeline.py. This is useful when
    # synthetic_emitter.py is only streaming reports and its own display flags
    # are left off. Ground truth is shown on step changes; sensor observations
    # are shown for every report with lat/lon.
    DISPLAY_SENSOR_OBSERVATIONS = False
    SENSOR_OBSERVATION_LAYER_NAME = "sensor_observations"
    SENSOR_OBSERVATION_CELL_KM = 0.25
    SENSOR_OBSERVATION_COLOR = "green"
    SENSOR_OBSERVATION_COLOR_INTENSITY = 100
    SENSOR_OBSERVATION_VISIBLE = True

    DISPLAY_SYNTHETIC_GROUND_TRUTH = False
    GROUND_TRUTH_FILENAME_TEMPLATE = None
    GROUND_TRUTH_CELL_KM = 0.25
    GROUND_TRUTH_LAYER_PREFIX = "ground_truth"
    GROUND_TRUTH_COLOR = "orange"
    GROUND_TRUTH_COLOR_INTENSITY = 30
    GROUND_TRUTH_VISIBLE = True

    PROP_MODEL_DIR = SCRIPT_DIR / "prop_models"
    PARTICLES_OUTPUT_PATH = RUNTIME_ROOT / "hypotheses/proposed_particles.jsonl"
    # Full proposed-particle traces are extremely large because every proposed
    # particle can include propagation/source metadata. They are not needed for
    # final evaluation metrics; pipeline_timings.jsonl already records counts.
    PARTICLE_LOG_MODE = "off"
    PARTICLE_LOG_SAMPLE_LIMIT = 25
    if args.particle_log_mode is not None:
        PARTICLE_LOG_MODE = str(args.particle_log_mode)
    if args.particle_log_sample_limit is not None:
        PARTICLE_LOG_SAMPLE_LIMIT = int(args.particle_log_sample_limit)
    ACTIVE_SET_OUTPUT_PATH = RUNTIME_ROOT / "hypotheses/active_hypotheses.json"
    EVALUATION_OUTPUT_PATH = RUNTIME_ROOT / "hypotheses/hypothesis_evaluations.jsonl"

    ENABLE_INCIDENT_CLUSTERING = True
    CLUSTER_MODEL_DIR = SCRIPT_DIR / "cluster_models"
    CANDIDATE_INCIDENTS_OUTPUT_PATH = RUNTIME_ROOT / "incidents/candidate_incidents_stream.jsonl"
    CANDIDATE_INCIDENTS_STATE_PATH = RUNTIME_ROOT / "incidents/candidate_incidents.json"
    INCIDENT_CLUSTER_LAYER_NAME = "candidate_incidents"
    # Hidden by default; index.html has a button to overlay candidate clusters.
    INCIDENT_CLUSTER_LAYER_VISIBLE = False
    MAX_CANDIDATES = 25
    MAX_CLUSTER_DISPLAY_CELLS_PER_CANDIDATE = 25
    REUSE_EXISTING_CLUSTER_MODELS = True
    FORCE_REGENERATE_CLUSTER_MODELS = False

    # Final incident prediction controls. This module consumes discovered
    # candidate incidents and emits final low-level/high-level incident records.
    ENABLE_INCIDENT_PREDICTION = True
    INCIDENT_PREDICTION_BACKEND = "langchain"  # "heuristic" or "langchain"
    # Use a dedicated model for the incident-pruning and incident-prediction LLM
    # stages so they do not accidentally inherit a cheaper/slower observation model.
    INCIDENT_PREDICTION_MODEL = "gpt-5.4"
    INCIDENT_PREDICTION_TEMPERATURE = None
    INCIDENT_PREDICTIONS_OUTPUT_PATH = RUNTIME_ROOT / "incidents/incident_predictions_stream.jsonl"
    INCIDENT_PREDICTIONS_STATE_PATH = RUNTIME_ROOT / "incidents/incident_predictions.json"
    INCIDENT_PREDICTION_LAYER_NAME = "incident_predictions"
    INCIDENT_PREDICTION_LAYER_VISIBLE = True
    INCIDENT_PREDICTION_COVERAGE_LAYER_NAME = "incident_prediction_coverage"
    # Hidden by default; index.html has a button to overlay full pruned-cluster coverage.
    INCIDENT_PREDICTION_COVERAGE_LAYER_VISIBLE = False
    HIGH_LEVEL_INCIDENT_PREDICTION_LAYER_NAME = "incident_predictions_high_level"
    # Hidden by default; index.html has a button to overlay high-level predictions.
    HIGH_LEVEL_INCIDENT_PREDICTION_LAYER_VISIBLE = False
    # Final incident prediction/pruning and composition are expensive because
    # they can invoke LLMs. Run them on observation-time cadence rather than on
    # every sensor report. Set to 0 to restore per-observation execution.
    INCIDENT_PREDICTION_INTERVAL_HOURS = 1.0
    # Pause the stream once a new accepted low-level/non-composite prediction is
    # available.  Because the pause happens before ACK, the emitter naturally
    # stops at the same observation until Enter is pressed.
    PAUSE_ON_INCIDENT_PREDICTION = True
    PAUSE_PREDICTION_MIN_CONFIDENCE = 0.0
    INCIDENT_PREDICTION_PAUSE_MESSAGE = (
        "Incident prediction produced and low-level source cells are highlighted in white. "
        "Press Enter to ACK this observation and continue..."
    )
    # Incident composition controls. This consumes final incident predictions and
    # emits operational-complex parent records plus child-membership edges.
    ENABLE_INCIDENT_COMPOSITION = True
    INCIDENT_COMPOSITION_BACKEND = INCIDENT_PREDICTION_BACKEND  # "heuristic" or "langchain"
    INCIDENT_COMPOSITIONS_OUTPUT_PATH = RUNTIME_ROOT / "incidents/incident_compositions_stream.jsonl"
    INCIDENT_COMPOSITIONS_STATE_PATH = RUNTIME_ROOT / "incidents/incident_compositions.json"
    INCIDENT_COMPOSITION_LAYER_NAME = "incident_compositions"
    # Hidden by default; index.html has a button to show grouped/composite incidents.
    INCIDENT_COMPOSITION_LAYER_VISIBLE = False
    MAX_INCIDENT_COMPOSITIONS = 20
    MAX_COMPOSITION_DISPLAY_CELLS_PER_RECORD = 160
    COMPOSITION_MIN_PAIR_SCORE = 0.42
    COMPOSITION_MIN_COMPOSITE_SCORE = 0.56
    COMPOSITION_HEURISTIC_AUTO_SCORE = 0.72
    COMPOSITION_SPATIAL_SCALE_KM = 25.0
    COMPOSITION_MAX_CANDIDATE_GROUPS = 8
    COMPOSITION_MAX_GROUP_SIZE = 12

    MAX_INCIDENT_PREDICTIONS = 30
    MAX_PREDICTION_DISPLAY_CELLS_PER_RECORD = 40
    MAX_CELLS_PER_INCIDENT_PREDICTION = 120
    # Observation-stream baseline predictions are visualized on the same
    # low-level incident prediction layer as IncidentLens, using white cells
    # derived from each baseline prediction's affected_region buffer.
    VISUALIZE_BASELINE_PREDICTIONS = True
    MAX_BASELINE_DISPLAY_PREDICTIONS = 80
    MAX_BASELINE_DISPLAY_CELLS_PER_PREDICTION = 40
    INCIDENT_MEMORY_WINDOW_HOURS = 24.0
    ACTIVE_INCIDENT_CONFIDENCE_THRESHOLD = 0.62
    MIN_PREDICTION_DISPLAY_CONFIDENCE = 0.18
    ENABLE_STICKY_INCIDENT_PREDICTIONS = True
    STICKY_PREDICTION_MIN_CONFIDENCE = MIN_PREDICTION_DISPLAY_CONFIDENCE
    STICKY_PREDICTION_MAX_RECORDS = max(1, MAX_INCIDENT_PREDICTIONS * 4)
    # Keep accepted prediction cells on the server across incident_end and, when
    # running batches, across the next incident_start clear.  Sticky records are
    # separate from the current online prediction state.
    PRESERVE_STICKY_INCIDENT_PREDICTIONS_ON_INCIDENT_RESET = True
    ENABLE_RESULT_EXPORTS = True
    SKIP_COMPLETED_EXPERIMENTS = bool(args.skip_completed)
    RESULTS_METHOD_NAME = _safe_result_component(BASELINE_NAME, default="incidentlens")
    RESULTS_METHOD_DIR = RESULTS_ROOT / RESULTS_METHOD_NAME
    if args.results_folder:
        RESULTS_RUN_FOLDER_NAME = _safe_result_component(args.results_folder, default="run")
        RESULTS_BASE_DIR = RESULTS_METHOD_DIR / RESULTS_RUN_FOLDER_NAME
    else:
        RESULTS_RUN_FOLDER_NAME = None
        RESULTS_BASE_DIR = RESULTS_METHOD_DIR
    COMPOSE_DISTANCE_KM = 12.0
    # Final incident detection uses the same closed vocabulary by default.
    # You may point this to a different one-type-per-line file, but it must be
    # specified and non-empty whenever ENABLE_INCIDENT_PREDICTION=True.
    INCIDENT_PREDICTION_TYPES_PATH: Optional[Path] = INCIDENT_TYPE_LIST_PATH
    LLM_PRUNE_TOP_K = 10
    MAX_TEXT_OBSERVATION_CONTEXT_FOR_PREDICTION = 5
    TEXT_OBSERVATION_MEMORY_HOURS = 6.0
    TEXT_OBSERVATION_MAX_DISTANCE_KM = 1.0
    SYMBOLIC_SAMPLING_SPATIAL_KM = 5.0
    SYMBOLIC_SAMPLING_TEMPORAL_HOURS = 3.0
    SYMBOLIC_SAMPLING_DIVERSITY_WEIGHT = 0.35

    MAX_EFFECT_MODELS = 3
    MAX_ACTIVE_PARTICLES = 100
    MAX_PROPOSED_PARTICLES_PER_OBSERVATION = 40
    MAX_SOURCE_CELLS_PER_EFFECT = 8
    MAX_RAW_SOURCE_CELLS_PER_EFFECT = 150
    MIN_BIRTH_INCIDENT_SCORE = 0.20
    MAX_BIRTH_INCIDENT_TYPES_PER_OBSERVATION = 3
    MAX_PARTICLES_PER_INCIDENT = 30
    START_TIME_OFFSETS_HOURS = (0, 1, 2)
    MAX_REVERSE_RADIUS_KM = 12.0
    SPATIALLY_DISTRIBUTE_PARTICLES = True
    SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES = DEFAULT_SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES

    if args.max_active_particles is not None:
        MAX_ACTIVE_PARTICLES = max(1, int(args.max_active_particles))
    if args.max_proposed_particles_per_observation is not None:
        MAX_PROPOSED_PARTICLES_PER_OBSERVATION = max(1, int(args.max_proposed_particles_per_observation))
    if args.max_source_cells_per_effect is not None:
        MAX_SOURCE_CELLS_PER_EFFECT = max(1, int(args.max_source_cells_per_effect))

    ARCHITECTURAL_ABLATION = str(args.architectural_ablation or "full")
    if ARCHITECTURAL_ABLATION == "no_reverse_proposal":
        # Birth sources only near observed effects; this disables broad reverse
        # propagation expansion while leaving the rest of the pipeline intact.
        MAX_REVERSE_RADIUS_KM = 0.35
        MAX_RAW_SOURCE_CELLS_PER_EFFECT = min(MAX_RAW_SOURCE_CELLS_PER_EFFECT, 16)
        MAX_SOURCE_CELLS_PER_EFFECT = min(MAX_SOURCE_CELLS_PER_EFFECT, 4)
        START_TIME_OFFSETS_HOURS = (0,)
    elif ARCHITECTURAL_ABLATION == "no_hypothesis_diversity":
        # Keep globally top-weighted particles rather than enforcing spatially
        # distributed/diverse retained samples.
        SPATIALLY_DISTRIBUTE_PARTICLES = False
        SYMBOLIC_SAMPLING_DIVERSITY_WEIGHT = 0.0
    elif ARCHITECTURAL_ABLATION == "generic_propagation":
        # Generic propagation only: keep real incident labels/source priors/
        # clustering, but share one generic propagation template.
        if BASELINE_NAME == "incidentlens":
            BASELINE_NAME = "generic_propagation"
    elif ARCHITECTURAL_ABLATION == "generic_all":
        # Full generic architectural baseline: generic propagation, generic
        # source priors, and generic clustering internally. Final prediction
        # still uses the user-provided incident vocabulary.
        if BASELINE_NAME == "incidentlens":
            BASELINE_NAME = "generic_all"

    PROP_MODEL_BACKEND = "langchain"  # "heuristic" or "langchain"
    REUSE_EXISTING_PROP_MODELS = True
    FORCE_REGENERATE_PROP_MODELS = False

    # Incident-specific source-cell constraints. These are separate from the
    # propagation templates: they bias where candidate source cells can be
    # sampled using static map context stored in server.py by geo_tools.
    SOURCE_CONSTRAINT_MODEL_DIR = SCRIPT_DIR / "source_constraint_models"
    SOURCE_CONSTRAINT_LAYER_SCHEMA_PATH = SCRIPT_DIR / "layer_schema.json"
    SOURCE_CONSTRAINT_BACKEND = PROP_MODEL_BACKEND  # "heuristic" or "langchain"
    REUSE_EXISTING_SOURCE_CONSTRAINT_MODELS = True
    FORCE_REGENERATE_SOURCE_CONSTRAINT_MODELS = False

    # Evaluation controls.
    MIN_RELATIVE_WEIGHT = 0.01
    SUPPORT_STRENGTH = 0.8
    CONTRADICTION_STRENGTH = 1.2
    # Empty/no-effect observations are negative evidence only when the sensor
    # modality could have observed a particle's predicted effect.  This helps
    # suppress source hypotheses in regions where the predicted propagation
    # would have produced smoke/fire/traffic effects but nearby in-scope sensors
    # stayed normal.
    NEGATIVE_EVIDENCE_STRENGTH = 0.9
    NEGATIVE_EVIDENCE_MIN_PREDICTED_COVERAGE = 0.35
    NEGATIVE_EVIDENCE_MAX_EFFECTS = 3

    # Bounded retrospective scoring for newly born particles. A new particle is
    # replayed only against recent, in-scope, temporally plausible observations;
    # the current/creator observation is skipped to avoid double-counting.
    ENABLE_BOUNDED_RETROSPECTIVE_SCORING = True
    RETROSPECTIVE_LOOKBACK_HOURS = 5
    RETROSPECTIVE_MAX_OBSERVATIONS = 80
    RETROSPECTIVE_MIN_PREDICTED_COVERAGE = 0.25
    RETROSPECTIVE_TIME_DECAY_HOURS: Optional[float] = None
    OBSERVATION_HISTORY_MAX_RECORDS = 1000

    # Real-data positive-only replay skips ordinary non-anomalous reports in the
    # online socket stream.  Lazy negative retrieval pulls back a small number of
    # cached clean-negative observations inside a new particle's predicted
    # propagation footprint, preserving negative evidence without streaming every
    # PeMS station-hour.  This is only used by IncidentLens/generic propagation
    # when real cached observations are available.
    ENABLE_LAZY_NEGATIVE_RETRIEVAL = True
    LAZY_NEGATIVE_CACHE_ROOT = OBSERVATION_REAL_DATA_CACHE_DIR
    LAZY_NEGATIVE_MAX_PER_HOUR = 3
    LAZY_NEGATIVE_MAX_CANDIDATES = 20000
    LAZY_NEGATIVE_MAX_CACHED_SOURCE_DATES = 12
    LAZY_NEGATIVE_SOURCES: Optional[List[str]] = [
        "air_data",
        "cctv",
        "alertcalifornia",
        "pem_data_station_5min",
    ]
    if args.lazy_negative_retrieval is not None:
        ENABLE_LAZY_NEGATIVE_RETRIEVAL = bool(args.lazy_negative_retrieval)
    if args.lazy_negative_max_per_hour is not None:
        LAZY_NEGATIVE_MAX_PER_HOUR = max(0, int(args.lazy_negative_max_per_hour))
    if args.lazy_negative_cache_root is not None:
        LAZY_NEGATIVE_CACHE_ROOT = args.lazy_negative_cache_root

    if ANOMALY_ONLY_MODE:
        ENABLE_HYPOTHESIS_PROPOSAL = False
        ENABLE_HYPOTHESIS_EVALUATION = False
        ENABLE_INCIDENT_CLUSTERING = False
        ENABLE_INCIDENT_PREDICTION = False
        ENABLE_INCIDENT_COMPOSITION = False
        ENABLE_HYPOTHESIS_AWARE_OBSERVATION = False
        ENABLE_OBSERVATION_CACHE = False
        ENABLE_ANOMALY_PREPROCESSING = True
        log(
            "ANOMALY_ONLY_MODE enabled: only MultimodalAnomalyDetector will run; "
            "LLM/VLM observation calls and hypothesis/evaluation/clustering/prediction stages are disabled."
        )
    elif OBSERVATION_ONLY_MODE:
        # Do not run any post-observation stages. This is intentionally kept as
        # a derived override so the normal full pipeline can be restored by
        # setting OBSERVATION_ONLY_MODE = False without editing every flag below.
        ENABLE_HYPOTHESIS_PROPOSAL = False
        ENABLE_HYPOTHESIS_EVALUATION = False
        ENABLE_INCIDENT_CLUSTERING = False
        ENABLE_INCIDENT_PREDICTION = False
        ENABLE_INCIDENT_COMPOSITION = False
        ENABLE_HYPOTHESIS_AWARE_OBSERVATION = False
        ENABLE_ANOMALY_PREPROCESSING = False
        log(
            "OBSERVATION_ONLY_MODE enabled: only observation-model outputs "
            "will be produced; hypothesis/evaluation/clustering/prediction "
            "stages are disabled."
        )

    BASELINE_TRACKER = None
    OBSERVATION_OUTPUT_TRANSFORM = None
    # Observation-stream baselines consume observation-model outputs directly.
    # Prefer the registry imported from baselines/__init__.py so newly added
    # baselines, such as text_only_clustering, are automatically recognized.
    # Keep a fallback set so the error message is useful even if an older
    # baselines package is on the Python path.
    observation_baseline_names = set(OBSERVATION_BASELINE_NAMES or set()) | set(BACKGROUND_BASELINE_REGISTRY or {}) | {
        "direct_observation",
        "space_time_clustering",
        "text_only_clustering",
        "late_fusion_voting",
        "hotspot_scan",
        "satscan_background",
        "hawkes_event_detector",
    }
    if BASELINE_NAME in observation_baseline_names:
        BASELINE_TRACKER = create_observation_stream_baseline_tracker(BASELINE_NAME, BASELINE_CONFIG)
        ENABLE_HYPOTHESIS_PROPOSAL = False
        ENABLE_HYPOTHESIS_EVALUATION = False
        ENABLE_INCIDENT_CLUSTERING = False
        ENABLE_INCIDENT_PREDICTION = False
        ENABLE_INCIDENT_COMPOSITION = False
        ENABLE_HYPOTHESIS_AWARE_OBSERVATION = False
        log(f"Running observation-stream baseline: {BASELINE_NAME}; config={BASELINE_CONFIG}")
    elif BASELINE_NAME == "generic_propagation":
        # Generic propagation only. Do not collapse the observation labels:
        # hypotheses, clusters, and final predictions should still use the
        # incident names from the incident type list.
        OBSERVATION_OUTPUT_TRANSFORM = None
        log("Running generic_propagation baseline: real incident labels are preserved; only propagation templates are generic.")
    elif BASELINE_NAME == "generic_all":
        # Fully generic architecture, but closed-vocabulary output labels.
        # Do NOT collapse observation labels to a generic internal incident:
        # final low-level results and candidate clusters must still carry labels
        # such as wildfire/flood/earthquake damage.  Generic behavior is applied
        # through shared propagation templates, uniform source constraints, and
        # generic clustering/stability thresholds below.
        OBSERVATION_OUTPUT_TRANSFORM = None
        log(
            "Running generic_all baseline: incident labels are preserved for output, "
            "while propagation, source priors, and clustering/stability are generic."
        )
    elif BASELINE_NAME != "incidentlens":
        raise ValueError(f"Unknown baseline/method: {BASELINE_NAME}")

    if not ENABLE_INCIDENT_PREDICTION:
        ENABLE_INCIDENT_COMPOSITION = False

    allowed_effects = load_vocabulary(EFFECTS_PATH)

    if INCIDENTS_PATH is None:
        raise ValueError(
            "INCIDENT_TYPE_LIST_PATH/INCIDENTS_PATH must be specified. "
            "Provide a line-separated incident type list such as incident_list_synth_batch.txt."
        )
    incidents_path = Path(INCIDENTS_PATH)
    if not incidents_path.exists():
        raise FileNotFoundError(f"Incident type list file not found: {incidents_path}")
    allowed_incidents = load_vocabulary(incidents_path)
    if not allowed_incidents:
        raise ValueError(f"Incident type list is empty: {incidents_path}")

    # Keep a copy of the real task vocabulary.  Generic baselines still output
    # exactly one of these labels; they only replace architectural priors/models.
    task_allowed_incidents = list(allowed_incidents)

    if BASELINE_NAME == "generic_all":
        SOURCE_CONSTRAINT_MODEL_DIR = RUNTIME_ROOT / "model_cache/source_constraints_ablation_generic_all_uniform"
        SOURCE_CONSTRAINT_BACKEND = "heuristic"
        REUSE_EXISTING_SOURCE_CONSTRAINT_MODELS = True
        FORCE_REGENERATE_SOURCE_CONSTRAINT_MODELS = False
        _write_uniform_source_constraint_files(SOURCE_CONSTRAINT_MODEL_DIR, allowed_incidents)
        CLUSTER_MODEL_DIR = RUNTIME_ROOT / "model_cache/clusters_ablation_generic_all"
        REUSE_EXISTING_CLUSTER_MODELS = True
        FORCE_REGENERATE_CLUSTER_MODELS = False
        _write_generic_clustering_model_files(CLUSTER_MODEL_DIR, allowed_incidents)
        log(
            "generic_all baseline: using uniform source constraints, shared generic "
            "propagation templates, and shared generic cluster/stability thresholds "
            "for the real task incident labels."
        )

    if ARCHITECTURAL_ABLATION == "no_source_priors":
        SOURCE_CONSTRAINT_MODEL_DIR = RUNTIME_ROOT / "model_cache/source_constraints_ablation_uniform"
        SOURCE_CONSTRAINT_BACKEND = "heuristic"
        REUSE_EXISTING_SOURCE_CONSTRAINT_MODELS = True
        FORCE_REGENERATE_SOURCE_CONSTRAINT_MODELS = False
        _write_uniform_source_constraint_files(SOURCE_CONSTRAINT_MODEL_DIR, allowed_incidents)
        log(f"Ablation no_source_priors: using uniform/empty source constraint files in {SOURCE_CONSTRAINT_MODEL_DIR}.")
    elif ARCHITECTURAL_ABLATION == "generic_clustering_stability":
        CLUSTER_MODEL_DIR = RUNTIME_ROOT / "model_cache/clusters_ablation_generic"
        REUSE_EXISTING_CLUSTER_MODELS = True
        FORCE_REGENERATE_CLUSTER_MODELS = False
        _write_generic_clustering_model_files(CLUSTER_MODEL_DIR, allowed_incidents)
        log(f"Ablation generic_clustering_stability: using shared generic cluster/stability files in {CLUSTER_MODEL_DIR}.")

    if ENABLE_INCIDENT_PREDICTION:
        if INCIDENT_PREDICTION_TYPES_PATH is None:
            raise ValueError("INCIDENT_PREDICTION_TYPES_PATH must be specified when ENABLE_INCIDENT_PREDICTION=True.")
        prediction_types_path = Path(INCIDENT_PREDICTION_TYPES_PATH)
        if not prediction_types_path.exists():
            raise FileNotFoundError(f"Incident prediction type list file not found: {prediction_types_path}")
        allowed_prediction_incidents = load_vocabulary(prediction_types_path)
        if not allowed_prediction_incidents:
            raise ValueError(f"Incident prediction type list is empty: {prediction_types_path}")
        # Guard against accidentally exposing the generic internal label as a
        # final low-level result label.
        allowed_prediction_incidents = [
            item for item in allowed_prediction_incidents
            if str(item).strip().lower() not in {GENERIC_INTERNAL_INCIDENT_TYPE, "generic propagation"}
        ]
        if not allowed_prediction_incidents:
            allowed_prediction_incidents = list(task_allowed_incidents)
    else:
        allowed_prediction_incidents = list(task_allowed_incidents)

    if CLEAR_DETECTION_TEMP_ON_START:
        reset_detection_temp_dir(DETECTION_TEMP_DIR)
    elif SAVE_PASSED_ANOMALY_IMAGES:
        PASSED_ANOMALY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    effective_model_backend, observation_backend, raw_llm = build_observation_model_backend(
        model_backend=MODEL_BACKEND,
        config_path=CONFIG_PATH,
        langchain_model=LANGCHAIN_MODEL,
        langchain_temperature=LANGCHAIN_TEMPERATURE,
        openai_text_model=OPENAI_TEXT_MODEL,
        openai_vision_model=OPENAI_VISION_MODEL,
        openai_temperature=OPENAI_TEMPERATURE,
    )

    anomaly_detector: Optional[Any] = None
    if ENABLE_ANOMALY_PREPROCESSING:
        anomaly_detector = MultimodalAnomalyDetector(
            config_path=ANOMALY_CONFIG_PATH,
            use_text_embeddings=ANOMALY_USE_TEXT_EMBEDDINGS,
            text_embedding_model_name=ANOMALY_TEXT_EMBEDDING_MODEL,
            use_image_clip=ANOMALY_USE_IMAGE_CLIP,
            clip_model_name=ANOMALY_CLIP_MODEL,
            use_yolo=ANOMALY_USE_YOLO,
            yolo_model_name=ANOMALY_YOLO_MODEL,
            use_river=ANOMALY_USE_RIVER,
            time_window_size=ANOMALY_TIME_WINDOW_SIZE,
            time_min_samples=ANOMALY_TIME_MIN_SAMPLES,
        )
        log(
            "Anomaly preprocessing enabled: "
            f"min_score_for_heavy_model={ANOMALY_MIN_SCORE_FOR_HEAVY_MODEL}, "
            f"min_effect_score={ANOMALY_MIN_EFFECT_SCORE}, "
            f"min_incident_score={ANOMALY_MIN_INCIDENT_SCORE}, "
            f"skip_low_relevance={ANOMALY_SKIP_LOW_RELEVANCE}"
        )

    observation_cache_config: Dict[str, Any] = {
        "model_backend": effective_model_backend,
        "configured_model_backend": MODEL_BACKEND,
        "openai_text_model": OPENAI_TEXT_MODEL,
        "openai_vision_model": OPENAI_VISION_MODEL,
        "langchain_model": LANGCHAIN_MODEL,
        "anomaly_preprocessing": {
            "enabled": ENABLE_ANOMALY_PREPROCESSING,
            "config_path": str(ANOMALY_CONFIG_PATH) if ANOMALY_CONFIG_PATH is not None else None,
            "use_text_embeddings": ANOMALY_USE_TEXT_EMBEDDINGS,
            "text_embedding_model": ANOMALY_TEXT_EMBEDDING_MODEL,
            "use_image_clip": ANOMALY_USE_IMAGE_CLIP,
            "clip_model": ANOMALY_CLIP_MODEL,
            "use_yolo": ANOMALY_USE_YOLO,
            "yolo_model": ANOMALY_YOLO_MODEL,
            "use_river": ANOMALY_USE_RIVER,
            "time_window_size": ANOMALY_TIME_WINDOW_SIZE,
            "time_min_samples": ANOMALY_TIME_MIN_SAMPLES,
            "min_score_for_heavy_model": ANOMALY_MIN_SCORE_FOR_HEAVY_MODEL,
            "min_effect_score": ANOMALY_MIN_EFFECT_SCORE,
            "min_incident_score": ANOMALY_MIN_INCIDENT_SCORE,
            "skip_low_relevance": ANOMALY_SKIP_LOW_RELEVANCE,
            "merge_candidates": ANOMALY_MERGE_CANDIDATES,
        },
        "hypothesis_aware_observation": {
            "enabled": ENABLE_HYPOTHESIS_AWARE_OBSERVATION,
            "coverage_threshold": HYPOTHESIS_OBSERVATION_COVERAGE_THRESHOLD,
            "max_particles_to_check": HYPOTHESIS_OBSERVATION_MAX_PARTICLES_TO_CHECK,
            "use_resolved_location": HYPOTHESIS_OBSERVATION_USE_RESOLVED_LOCATION,
        },
        "allowed_effects": list(allowed_effects),
        "allowed_incidents": list(allowed_incidents),
        "incident_type_list_path": str(INCIDENTS_PATH) if INCIDENTS_PATH is not None else None,
        "allowed_prediction_incidents": list(allowed_prediction_incidents),
        "incident_prediction_types_path": str(INCIDENT_PREDICTION_TYPES_PATH) if INCIDENT_PREDICTION_TYPES_PATH is not None else None,
        "baseline_name": BASELINE_NAME,
        "architectural_ablation": ARCHITECTURAL_ABLATION,
        "task_allowed_incidents": task_allowed_incidents,
        "internal_allowed_incidents": allowed_incidents,
        "prediction_allowed_incidents": allowed_prediction_incidents,
        "max_active_particles": MAX_ACTIVE_PARTICLES,
        "max_proposed_particles_per_observation": MAX_PROPOSED_PARTICLES_PER_OBSERVATION,
    }

    if ANOMALY_ONLY_MODE:
        if anomaly_detector is None:
            anomaly_detector = MultimodalAnomalyDetector(
                config_path=ANOMALY_CONFIG_PATH,
                use_text_embeddings=ANOMALY_USE_TEXT_EMBEDDINGS,
                text_embedding_model_name=ANOMALY_TEXT_EMBEDDING_MODEL,
                use_image_clip=ANOMALY_USE_IMAGE_CLIP,
                clip_model_name=ANOMALY_CLIP_MODEL,
                use_yolo=ANOMALY_USE_YOLO,
                yolo_model_name=ANOMALY_YOLO_MODEL,
                use_river=ANOMALY_USE_RIVER,
                time_window_size=ANOMALY_TIME_WINDOW_SIZE,
                time_min_samples=ANOMALY_TIME_MIN_SAMPLES,
            )
        processed = serve_anomaly_only(
            host=SOCKET_HOST,
            port=SOCKET_PORT,
            max_connections=MAX_CONNECTIONS,
            listen_backlog=1,
            send_acks_to_emitter=SEND_ACKS_TO_EMITTER,
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            anomaly_detector=anomaly_detector,
            anomaly_min_score_for_full_observation=ANOMALY_MIN_SCORE_FOR_HEAVY_MODEL,
            anomaly_min_effect_score=ANOMALY_MIN_EFFECT_SCORE,
            anomaly_min_incident_score=ANOMALY_MIN_INCIDENT_SCORE,
            anomaly_outputs_path=ANOMALY_ONLY_OUTPUTS_PATH,
            anomaly_summary_path=ANOMALY_ONLY_SUMMARY_PATH,
            print_anomaly_outputs=PRINT_ANOMALY_OUTPUTS,
            save_passed_images=SAVE_PASSED_ANOMALY_IMAGES,
            passed_images_dir=PASSED_ANOMALY_IMAGES_DIR,
            anomaly_archive_dir=ANOMALY_ARCHIVE_DIR,
            anomaly_batch_runs_dir=ANOMALY_BATCH_RUNS_DIR,
            anomaly_top_k_by_modality=ANOMALY_TOP_K_BY_MODALITY,
            anomaly_cache_read=ANOMALY_CACHE_READ,
            anomaly_cache_write=ANOMALY_CACHE_WRITE,
            anomaly_write_jsonl_shards=ANOMALY_WRITE_JSONL_SHARDS,
        )
        log(f"Done. Anomaly-only processed {processed} reports.")
        return 0

    observation_cache: Optional[ObservationModelCache] = None
    if ENABLE_OBSERVATION_CACHE:
        # When INCIDENT_SPECIFIC_OBSERVATION_CACHE is True, synthetic runs switch
        # to a by_incident/<batch>/<incident> cache at incident_start.  Before any
        # such control message, use the real-data cache so real_emitter.py reports
        # can be cached/retrieved by source/date.
        fallback_cache_dir = OBSERVATION_REAL_DATA_CACHE_DIR if INCIDENT_SPECIFIC_OBSERVATION_CACHE else OBSERVATION_CACHE_DIR
        observation_cache = ObservationModelCache(
            fallback_cache_dir,
            enabled=ENABLE_OBSERVATION_CACHE,
            read=OBSERVATION_CACHE_READ,
            write=OBSERVATION_CACHE_WRITE,
            namespace=OBSERVATION_CACHE_NAMESPACE,
            path_aliases=OBSERVATION_CACHE_PATH_ALIASES,
            extra_cache_dirs=([] if INCIDENT_SPECIFIC_OBSERVATION_CACHE else OBSERVATION_CACHE_EXTRA_BASE_DIRS),
        )
    if ENABLE_OBSERVATION_CACHE:
        log(
            "Observation output cache enabled: "
            f"base_dir={OBSERVATION_CACHE_DIR}, real_data_dir={OBSERVATION_REAL_DATA_CACHE_DIR}, "
            f"incident_specific={INCIDENT_SPECIFIC_OBSERVATION_CACHE}, "
            f"read={OBSERVATION_CACHE_READ}, write={OBSERVATION_CACHE_WRITE}, "
            f"namespace={OBSERVATION_CACHE_NAMESPACE}; "
            f"path_aliases={OBSERVATION_CACHE_PATH_ALIASES}; "
            f"extra_base_dirs={OBSERVATION_CACHE_EXTRA_BASE_DIRS}"
        )

    grid_config = None
    grid_server = None
    hypothesis_manager: Optional[HypothesisManager] = None
    hypothesis_evaluator: Optional[HypothesisEvaluator] = None
    incident_cluster_tracker: Optional[IncidentClusterTracker] = None
    incident_prediction_tracker: Optional[IncidentPredictionTracker] = None
    incident_composition_tracker: Optional[IncidentCompositionTracker] = None

    need_grid_server = (
        ENABLE_HYPOTHESIS_PROPOSAL
        or (
            USE_GRID_SERVER
            and (
                DISPLAY_SENSOR_OBSERVATIONS
                or DISPLAY_SYNTHETIC_GROUND_TRUTH
                or CLEAR_SERVER_VISUALIZATION_ON_START
                or CLEAR_VISUALIZATION_BETWEEN_INCIDENTS
            )
        )
    )

    if need_grid_server:
        grid_config, grid_server = load_grid_config_from_server_or_file(
            use_grid_server=USE_GRID_SERVER,
            grid_server_url=GRID_SERVER_URL,
            grid_server_timeout_seconds=GRID_SERVER_TIMEOUT_SECONDS,
            fallback_config_path=GRID_CONFIG_FALLBACK_PATH,
        )
        if grid_config is None and ENABLE_HYPOTHESIS_PROPOSAL:
            log(
                f"Grid config unavailable from server or {GRID_CONFIG_FALLBACK_PATH}; "
                "hypothesis_proposal.py will create local fallback grids around observations."
            )

        if grid_server is not None and CLEAR_SERVER_VISUALIZATION_ON_START:
            try:
                result = grid_server.clear_visualization(
                    preserve_static_layers=PRESERVE_STATIC_LAYERS_ON_CLEAR
                )
                log(
                    "Cleared server visualization on startup: "
                    f"removed_layers={result.get('removed_layers', [])}, "
                    f"preserved_layers={result.get('preserved_layers', [])}."
                )
            except Exception as exc:
                log(f"WARNING: could not clear server visualization on startup: {exc}")
                for layer_name in [
                    HYPOTHESIS_LAYER_NAME,
                    INCIDENT_CLUSTER_LAYER_NAME,
                    INCIDENT_PREDICTION_LAYER_NAME,
                    INCIDENT_PREDICTION_COVERAGE_LAYER_NAME,
                    HIGH_LEVEL_INCIDENT_PREDICTION_LAYER_NAME,
                    INCIDENT_COMPOSITION_LAYER_NAME,
                    "ground_truth",
                    "sensor_observations",
                ]:
                    try:
                        grid_server.clear_layer(layer_name, visible=False if layer_name in {INCIDENT_CLUSTER_LAYER_NAME, INCIDENT_PREDICTION_COVERAGE_LAYER_NAME, HIGH_LEVEL_INCIDENT_PREDICTION_LAYER_NAME, INCIDENT_COMPOSITION_LAYER_NAME} else None)
                    except Exception:
                        pass

    GRID_SERVER_DISPLAY_OVERLAYS_ENABLED = grid_server_display_overlays_enabled(grid_server)
    GRID_SERVER_FOR_OVERLAYS = display_grid_server_for_overlays(
        grid_server,
        display_overlays_enabled=GRID_SERVER_DISPLAY_OVERLAYS_ENABLED,
    )
    if grid_server is not None and not GRID_SERVER_DISPLAY_OVERLAYS_ENABLED:
        log(
            "Grid server display overlays are disabled; keeping grid server available "
            "for map priors/static source context but suppressing dynamic overlay calls."
        )

    if ENABLE_HYPOTHESIS_PROPOSAL:
        prop_llm = raw_llm if PROP_MODEL_BACKEND == "langchain" else None
        hypothesis_manager = HypothesisManager(
            allowed_effects=allowed_effects,
            allowed_incidents=allowed_incidents,
            grid_config=grid_config,
            prop_model_dir=PROP_MODEL_DIR,
            max_active_particles=MAX_ACTIVE_PARTICLES,
            max_effect_models=MAX_EFFECT_MODELS,
            prop_model_backend=PROP_MODEL_BACKEND,
            llm=prop_llm,
            prop_model_name=LANGCHAIN_MODEL if prop_llm is not None else "heuristic",
        )
        hypothesis_evaluator = HypothesisEvaluator(
            support_strength=SUPPORT_STRENGTH,
            contradiction_strength=CONTRADICTION_STRENGTH,
            negative_evidence_strength=NEGATIVE_EVIDENCE_STRENGTH,
            negative_evidence_min_predicted_coverage=NEGATIVE_EVIDENCE_MIN_PREDICTED_COVERAGE,
            negative_evidence_max_effects=NEGATIVE_EVIDENCE_MAX_EFFECTS,
            min_relative_weight=MIN_RELATIVE_WEIGHT,
            default_cell_km=(grid_config.cell_km if grid_config is not None else 0.25),
        )

        if ENABLE_INCIDENT_CLUSTERING:
            incident_cluster_tracker = IncidentClusterTracker(
                grid_config=grid_config,
                cluster_model_dir=CLUSTER_MODEL_DIR,
                max_candidates=MAX_CANDIDATES,
                reuse_existing_models=REUSE_EXISTING_CLUSTER_MODELS,
                force_regenerate_models=FORCE_REGENERATE_CLUSTER_MODELS,
            )

        if ENABLE_INCIDENT_CLUSTERING and ENABLE_INCIDENT_PREDICTION:
            prediction_llm = None
            if INCIDENT_PREDICTION_BACKEND == "langchain":
                prediction_llm = build_langchain_chatopenai(
                    config_path=CONFIG_PATH,
                    model=INCIDENT_PREDICTION_MODEL,
                    temperature=INCIDENT_PREDICTION_TEMPERATURE,
                )
            incident_prediction_tracker = IncidentPredictionTracker(
                grid_config=grid_config,
                llm=prediction_llm,
                model_backend=INCIDENT_PREDICTION_BACKEND if prediction_llm is not None else "heuristic",
                model_name=INCIDENT_PREDICTION_MODEL if prediction_llm is not None else "heuristic",
                allowed_incident_types=allowed_prediction_incidents,
                memory_window_hours=INCIDENT_MEMORY_WINDOW_HOURS,
                max_predictions=MAX_INCIDENT_PREDICTIONS,
                active_confidence_threshold=ACTIVE_INCIDENT_CONFIDENCE_THRESHOLD,
                min_display_confidence=MIN_PREDICTION_DISPLAY_CONFIDENCE,
                compose_distance_km=COMPOSE_DISTANCE_KM,
                max_cells_per_prediction=MAX_CELLS_PER_INCIDENT_PREDICTION,
                llm_prune_top_k=LLM_PRUNE_TOP_K,
                symbolic_sampling_spatial_km=SYMBOLIC_SAMPLING_SPATIAL_KM,
                symbolic_sampling_temporal_hours=SYMBOLIC_SAMPLING_TEMPORAL_HOURS,
                symbolic_sampling_diversity_weight=SYMBOLIC_SAMPLING_DIVERSITY_WEIGHT,
                enable_sticky_predictions=ENABLE_STICKY_INCIDENT_PREDICTIONS,
                sticky_prediction_min_confidence=STICKY_PREDICTION_MIN_CONFIDENCE,
                sticky_prediction_max_records=STICKY_PREDICTION_MAX_RECORDS,
                max_text_observation_context=MAX_TEXT_OBSERVATION_CONTEXT_FOR_PREDICTION,
                text_observation_memory_hours=TEXT_OBSERVATION_MEMORY_HOURS,
                text_observation_max_distance_km=TEXT_OBSERVATION_MAX_DISTANCE_KM,
            )

            if ENABLE_INCIDENT_COMPOSITION:
                composition_llm = None
                if INCIDENT_COMPOSITION_BACKEND == "langchain":
                    composition_llm = prediction_llm or raw_llm or build_langchain_chatopenai(
                        config_path=CONFIG_PATH,
                        model=INCIDENT_PREDICTION_MODEL,
                        temperature=INCIDENT_PREDICTION_TEMPERATURE,
                    )
                incident_composition_tracker = IncidentCompositionTracker(
                    grid_config=grid_config,
                    llm=composition_llm,
                    model_backend=INCIDENT_COMPOSITION_BACKEND if composition_llm is not None else "heuristic",
                    model_name=LANGCHAIN_MODEL if composition_llm is not None else "heuristic",
                    min_prediction_confidence=MIN_PREDICTION_DISPLAY_CONFIDENCE,
                    min_pair_score=COMPOSITION_MIN_PAIR_SCORE,
                    min_composite_score=COMPOSITION_MIN_COMPOSITE_SCORE,
                    heuristic_auto_score=COMPOSITION_HEURISTIC_AUTO_SCORE,
                    spatial_scale_km=COMPOSITION_SPATIAL_SCALE_KM,
                    max_candidate_groups=COMPOSITION_MAX_CANDIDATE_GROUPS,
                    max_group_size=COMPOSITION_MAX_GROUP_SIZE,
                    max_composites=MAX_INCIDENT_COMPOSITIONS,
                    max_cells_per_composite=MAX_COMPOSITION_DISPLAY_CELLS_PER_RECORD,
                )

    proposal_kwargs = {
        "start_time_offsets_hours": START_TIME_OFFSETS_HOURS,
        "max_source_cells_per_effect": MAX_SOURCE_CELLS_PER_EFFECT,
        "max_raw_source_cells_per_effect": MAX_RAW_SOURCE_CELLS_PER_EFFECT,
        "min_birth_incident_score": MIN_BIRTH_INCIDENT_SCORE,
        "max_birth_incident_types_per_observation": MAX_BIRTH_INCIDENT_TYPES_PER_OBSERVATION,
        "max_particles_per_incident": MAX_PARTICLES_PER_INCIDENT,
        "max_reverse_radius_km": MAX_REVERSE_RADIUS_KM,
        "reuse_existing_prop_models": REUSE_EXISTING_PROP_MODELS,
        "force_regenerate_prop_models": FORCE_REGENERATE_PROP_MODELS,
        "grid_server": grid_server,
        "source_constraint_model_dir": SOURCE_CONSTRAINT_MODEL_DIR,
        "source_constraint_layer_schema_path": SOURCE_CONSTRAINT_LAYER_SCHEMA_PATH,
        "source_constraint_backend": SOURCE_CONSTRAINT_BACKEND,
        "reuse_existing_source_constraint_models": REUSE_EXISTING_SOURCE_CONSTRAINT_MODELS,
        "force_regenerate_source_constraint_models": FORCE_REGENERATE_SOURCE_CONSTRAINT_MODELS,
        "support_only_sensor_types": SUPPORT_ONLY_PROPOSAL_SENSOR_TYPES,
        "max_particles_total": MAX_PROPOSED_PARTICLES_PER_OBSERVATION,
        "spatially_distribute_particles": SPATIALLY_DISTRIBUTE_PARTICLES,
    }
    if BASELINE_NAME in {"generic_propagation", "generic_all"} or ARCHITECTURAL_ABLATION in {"generic_propagation", "generic_all"}:
        proposal_kwargs["generic_propagation_template_type"] = GENERIC_INTERNAL_INCIDENT_TYPE
        log(
            "Using shared generic propagation template for proposal/evaluation while "
            f"particle labels remain {'generic internal' if BASELINE_NAME == 'generic_all' else 'task-specific'}."
        )

    lazy_negative_retriever: Optional[LazyNegativeObservationCacheRetriever] = None
    if ENABLE_LAZY_NEGATIVE_RETRIEVAL and ENABLE_BOUNDED_RETROSPECTIVE_SCORING and ENABLE_HYPOTHESIS_PROPOSAL and ENABLE_HYPOTHESIS_EVALUATION:
        lazy_negative_retriever = LazyNegativeObservationCacheRetriever(
            LAZY_NEGATIVE_CACHE_ROOT,
            sources=LAZY_NEGATIVE_SOURCES,
            max_cached_source_dates=LAZY_NEGATIVE_MAX_CACHED_SOURCE_DATES,
        )
        log(
            "Lazy negative retrieval enabled: "
            f"cache_root={LAZY_NEGATIVE_CACHE_ROOT}, "
            f"max_per_hour={LAZY_NEGATIVE_MAX_PER_HOUR}, "
            f"max_candidates={LAZY_NEGATIVE_MAX_CANDIDATES}"
        )

    log(
        "Experiment configuration: "
        f"baseline={BASELINE_NAME}, architectural_ablation={ARCHITECTURAL_ABLATION}, "
        f"max_active_particles={MAX_ACTIVE_PARTICLES}, max_proposed_per_obs={MAX_PROPOSED_PARTICLES_PER_OBSERVATION}, "
        f"max_reverse_radius_km={MAX_REVERSE_RADIUS_KM}, spatially_distribute_particles={SPATIALLY_DISTRIBUTE_PARTICLES}"
    )

    processed = serve_pipeline(
        host=SOCKET_HOST,
        port=SOCKET_PORT,
        max_connections=MAX_CONNECTIONS,
        listen_backlog=1,
        send_acks_to_emitter=SEND_ACKS_TO_EMITTER,
        allowed_effects=allowed_effects,
        allowed_incidents=allowed_incidents,
        model_backend=effective_model_backend,
        observation_backend=observation_backend,
        anomaly_detector=anomaly_detector,
        enable_anomaly_preprocessing=ENABLE_ANOMALY_PREPROCESSING,
        anomaly_min_score_for_heavy_model=ANOMALY_MIN_SCORE_FOR_HEAVY_MODEL,
        anomaly_min_effect_score=ANOMALY_MIN_EFFECT_SCORE,
        anomaly_min_incident_score=ANOMALY_MIN_INCIDENT_SCORE,
        anomaly_skip_low_relevance=ANOMALY_SKIP_LOW_RELEVANCE,
        anomaly_merge_candidates=ANOMALY_MERGE_CANDIDATES,
        observation_cache=observation_cache,
        observation_cache_config=observation_cache_config,
        observation_cache_base_dir=OBSERVATION_CACHE_DIR,
        observation_cache_enabled=ENABLE_OBSERVATION_CACHE,
        observation_cache_read=OBSERVATION_CACHE_READ,
        observation_cache_write=OBSERVATION_CACHE_WRITE,
        observation_cache_namespace=OBSERVATION_CACHE_NAMESPACE,
        incident_specific_observation_cache=INCIDENT_SPECIFIC_OBSERVATION_CACHE,
        observation_cache_path_aliases=OBSERVATION_CACHE_PATH_ALIASES,
        observation_cache_extra_base_dirs=OBSERVATION_CACHE_EXTRA_BASE_DIRS,
        enable_hypothesis_aware_observation=ENABLE_HYPOTHESIS_AWARE_OBSERVATION,
        hypothesis_observation_coverage_threshold=HYPOTHESIS_OBSERVATION_COVERAGE_THRESHOLD,
        hypothesis_observation_max_particles_to_check=HYPOTHESIS_OBSERVATION_MAX_PARTICLES_TO_CHECK,
        hypothesis_observation_use_resolved_location=HYPOTHESIS_OBSERVATION_USE_RESOLVED_LOCATION,
        observation_outputs_path=OBSERVATION_OUTPUTS_PATH,
        print_observation_outputs=PRINT_OBSERVATION_OUTPUTS,
        incident_specific_outputs=INCIDENT_SPECIFIC_OUTPUTS,
        batch_output_dir=BATCH_OUTPUT_DIR,
        reset_state_between_incidents=RESET_STATE_BETWEEN_INCIDENTS,
        clear_visualization_between_incidents=CLEAR_VISUALIZATION_BETWEEN_INCIDENTS,
        enable_hypothesis_proposal=ENABLE_HYPOTHESIS_PROPOSAL,
        hypothesis_manager=hypothesis_manager,
        particles_output_path=PARTICLES_OUTPUT_PATH,
        active_set_output_path=ACTIVE_SET_OUTPUT_PATH,
        particle_log_mode=PARTICLE_LOG_MODE,
        particle_log_sample_limit=PARTICLE_LOG_SAMPLE_LIMIT,
        grid_server=GRID_SERVER_FOR_OVERLAYS,
        grid_config=grid_config,
        display_sensor_observations=(DISPLAY_SENSOR_OBSERVATIONS and GRID_SERVER_DISPLAY_OVERLAYS_ENABLED),
        sensor_observation_layer_name=SENSOR_OBSERVATION_LAYER_NAME,
        sensor_observation_cell_km=SENSOR_OBSERVATION_CELL_KM,
        sensor_observation_color=SENSOR_OBSERVATION_COLOR,
        sensor_observation_color_intensity=SENSOR_OBSERVATION_COLOR_INTENSITY,
        sensor_observation_visible=SENSOR_OBSERVATION_VISIBLE,
        display_ground_truth=(DISPLAY_SYNTHETIC_GROUND_TRUTH and GRID_SERVER_DISPLAY_OVERLAYS_ENABLED),
        ground_truth_filename_template=GROUND_TRUTH_FILENAME_TEMPLATE,
        ground_truth_cell_km=GROUND_TRUTH_CELL_KM,
        ground_truth_layer_prefix=GROUND_TRUTH_LAYER_PREFIX,
        ground_truth_color=GROUND_TRUTH_COLOR,
        ground_truth_color_intensity=GROUND_TRUTH_COLOR_INTENSITY,
        ground_truth_visible=GROUND_TRUTH_VISIBLE,
        hypothesis_layer_name=HYPOTHESIS_LAYER_NAME,
        hypothesis_layer_visible=HYPOTHESIS_LAYER_VISIBLE,
        max_active_particles=MAX_ACTIVE_PARTICLES,
        proposal_kwargs=proposal_kwargs,
        enable_hypothesis_evaluation=ENABLE_HYPOTHESIS_EVALUATION,
        hypothesis_evaluator=hypothesis_evaluator,
        evaluation_output_path=EVALUATION_OUTPUT_PATH,
        spatially_distribute_particles=SPATIALLY_DISTRIBUTE_PARTICLES,
        enable_incident_clustering=ENABLE_INCIDENT_CLUSTERING,
        incident_cluster_tracker=incident_cluster_tracker,
        candidate_incidents_output_path=CANDIDATE_INCIDENTS_OUTPUT_PATH,
        candidate_incidents_state_path=CANDIDATE_INCIDENTS_STATE_PATH,
        incident_cluster_layer_name=INCIDENT_CLUSTER_LAYER_NAME,
        incident_cluster_layer_visible=INCIDENT_CLUSTER_LAYER_VISIBLE,
        max_cluster_display_cells_per_candidate=MAX_CLUSTER_DISPLAY_CELLS_PER_CANDIDATE,
        enable_incident_prediction=ENABLE_INCIDENT_PREDICTION and ENABLE_INCIDENT_CLUSTERING,
        incident_prediction_interval_hours=INCIDENT_PREDICTION_INTERVAL_HOURS,
        incident_prediction_tracker=incident_prediction_tracker,
        incident_predictions_output_path=INCIDENT_PREDICTIONS_OUTPUT_PATH,
        incident_predictions_state_path=INCIDENT_PREDICTIONS_STATE_PATH,
        incident_prediction_layer_name=INCIDENT_PREDICTION_LAYER_NAME,
        incident_prediction_layer_visible=INCIDENT_PREDICTION_LAYER_VISIBLE,
        incident_prediction_coverage_layer_name=INCIDENT_PREDICTION_COVERAGE_LAYER_NAME,
        incident_prediction_coverage_layer_visible=INCIDENT_PREDICTION_COVERAGE_LAYER_VISIBLE,
        high_level_incident_prediction_layer_name=HIGH_LEVEL_INCIDENT_PREDICTION_LAYER_NAME,
        high_level_incident_prediction_layer_visible=HIGH_LEVEL_INCIDENT_PREDICTION_LAYER_VISIBLE,
        enable_incident_composition=ENABLE_INCIDENT_COMPOSITION and ENABLE_INCIDENT_PREDICTION and ENABLE_INCIDENT_CLUSTERING,
        incident_composition_tracker=incident_composition_tracker,
        incident_compositions_output_path=INCIDENT_COMPOSITIONS_OUTPUT_PATH,
        incident_compositions_state_path=INCIDENT_COMPOSITIONS_STATE_PATH,
        incident_composition_layer_name=INCIDENT_COMPOSITION_LAYER_NAME,
        incident_composition_layer_visible=INCIDENT_COMPOSITION_LAYER_VISIBLE,
        max_composition_display_cells_per_record=MAX_COMPOSITION_DISPLAY_CELLS_PER_RECORD,
        max_prediction_display_cells_per_record=MAX_PREDICTION_DISPLAY_CELLS_PER_RECORD,
        max_prediction_coverage_display_cells_per_record=MAX_CELLS_PER_INCIDENT_PREDICTION,
        enable_bounded_retrospective_scoring=ENABLE_BOUNDED_RETROSPECTIVE_SCORING,
        retrospective_lookback_hours=RETROSPECTIVE_LOOKBACK_HOURS,
        retrospective_max_observations=RETROSPECTIVE_MAX_OBSERVATIONS,
        retrospective_min_predicted_coverage=RETROSPECTIVE_MIN_PREDICTED_COVERAGE,
        retrospective_time_decay_hours=RETROSPECTIVE_TIME_DECAY_HOURS,
        observation_history_max_records=OBSERVATION_HISTORY_MAX_RECORDS,
        lazy_negative_retriever=lazy_negative_retriever,
        enable_lazy_negative_retrieval=ENABLE_LAZY_NEGATIVE_RETRIEVAL,
        lazy_negative_max_per_hour=LAZY_NEGATIVE_MAX_PER_HOUR,
        lazy_negative_max_candidates=LAZY_NEGATIVE_MAX_CANDIDATES,
        pause_on_incident_prediction=PAUSE_ON_INCIDENT_PREDICTION,
        pause_prediction_min_confidence=PAUSE_PREDICTION_MIN_CONFIDENCE,
        incident_prediction_pause_message=INCIDENT_PREDICTION_PAUSE_MESSAGE,
        preserve_incident_prediction_layers_between_incidents=(PRESERVE_STICKY_INCIDENT_PREDICTIONS_ON_INCIDENT_RESET and BASELINE_TRACKER is None),
        enable_result_exports=ENABLE_RESULT_EXPORTS,
        results_base_dir=RESULTS_BASE_DIR,
        baseline_name=BASELINE_NAME,
        baseline_tracker=BASELINE_TRACKER,
        observation_output_transform=OBSERVATION_OUTPUT_TRANSFORM,
        visualize_baseline_predictions=VISUALIZE_BASELINE_PREDICTIONS,
        max_baseline_display_predictions=MAX_BASELINE_DISPLAY_PREDICTIONS,
        max_baseline_display_cells_per_prediction=MAX_BASELINE_DISPLAY_CELLS_PER_PREDICTION,
        skip_completed_experiments=SKIP_COMPLETED_EXPERIMENTS,
    )

    log(f"Processed {processed} reports")
    log(f"Method/baseline: {BASELINE_NAME}")
    log(f"Results base dir: {RESULTS_BASE_DIR}")
    log(f"Skip completed result destinations: {SKIP_COMPLETED_EXPERIMENTS}")
    log(f"Observation-only mode: {OBSERVATION_ONLY_MODE}")
    log(f"Observation outputs: {OBSERVATION_OUTPUTS_PATH if not INCIDENT_SPECIFIC_OUTPUTS else BATCH_OUTPUT_DIR}")
    log(
        f"Anomaly preprocessing: {ENABLE_ANOMALY_PREPROCESSING}; "
        f"skip_low_relevance={ANOMALY_SKIP_LOW_RELEVANCE}; "
        f"anomaly_cache_read={ANOMALY_CACHE_READ}; anomaly_cache_write={ANOMALY_CACHE_WRITE}"
    )
    log(
        f"Observation cache: enabled={ENABLE_OBSERVATION_CACHE}; "
        f"read={OBSERVATION_CACHE_READ}; write={OBSERVATION_CACHE_WRITE}"
    )
    log(
        "Grid server map priors/static context: "
        f"{grid_server is not None}; display overlays enabled: {GRID_SERVER_DISPLAY_OVERLAYS_ENABLED}"
    )
    log(
        "Hypothesis-aware observation routing: "
        f"{ENABLE_HYPOTHESIS_AWARE_OBSERVATION}, "
        f"coverage_threshold={HYPOTHESIS_OBSERVATION_COVERAGE_THRESHOLD}, "
        f"max_particles={HYPOTHESIS_OBSERVATION_MAX_PARTICLES_TO_CHECK}"
    )
    if ENABLE_HYPOTHESIS_PROPOSAL:
        log(
            "Bounded retrospective scoring: "
            f"{ENABLE_BOUNDED_RETROSPECTIVE_SCORING}, "
            f"lookback_hours={RETROSPECTIVE_LOOKBACK_HOURS}, "
            f"max_observations={RETROSPECTIVE_MAX_OBSERVATIONS}, "
            f"min_predicted_coverage={RETROSPECTIVE_MIN_PREDICTED_COVERAGE}"
        )
        log(f"Hypothesis evaluations: {EVALUATION_OUTPUT_PATH}")
        log(f"Proposed particle log: mode={PARTICLE_LOG_MODE}, path={PARTICLES_OUTPUT_PATH}, sample_limit={PARTICLE_LOG_SAMPLE_LIMIT}")
        log(f"Active hypotheses: {ACTIVE_SET_OUTPUT_PATH}")
        if ENABLE_INCIDENT_CLUSTERING:
            log(f"Candidate incidents stream: {CANDIDATE_INCIDENTS_OUTPUT_PATH}")
            log(f"Candidate incidents state: {CANDIDATE_INCIDENTS_STATE_PATH}")
            if ENABLE_INCIDENT_PREDICTION:
                log(f"Incident predictions stream: {INCIDENT_PREDICTIONS_OUTPUT_PATH}")
                log(f"Incident predictions state: {INCIDENT_PREDICTIONS_STATE_PATH}")
    log(f"Level scores: {LEVEL_TO_SCORE}")
    log(
        "Score thresholds: "
        + json.dumps([
            {"min_score": threshold, "level": level}
            for threshold, level in SCORE_TO_LEVEL_THRESHOLDS
        ])
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
