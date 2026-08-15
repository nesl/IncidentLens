"""
spatial_manager.py

Reusable spatial-event model manager + iterative LLM code-generation agent.

Important separation
--------------------
- SpatialModelManager is global infrastructure. It is NOT tied to one event type
  and NOT tied to one latitude/longitude.
- create_event_model(event_type=...) creates/reuses an EVENT-SPECIFIC model only.
  It should not receive lat/lon.
- Runtime execution is location-specific. Use run_event_model_at_location(...)
  or score_event_spread(...) after the model exists.
- get_nearby_cells(...) and get_layer_schema(...) are shared for every event model.

Generated function signatures
-----------------------------
Connectivity:
    def name(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float

Susceptibility:
    def name(cell: dict, context: dict | None = None) -> float

Model:
    def spatial_model_<event>(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float

MCP
---
This file can also host an MCP server on localhost:8005. The MCP server exposes
manager methods as tools for external MCP-capable agents/clients. The local
Python manager does not need MCP to inspect generated functions; it reads the
same generated files directly. MCP is an alternate interface, not a required
internal dependency.
"""

from __future__ import annotations

import ast
import importlib
import json
import math
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, field_validator

import os
from langchain_openai import ChatOpenAI
from utilities.util import get_config
from detection.visualization.geo_tools import get_nearby_cells


BASE_DIR = Path(__file__).resolve().parent
CONNECTIVITY_FILE = BASE_DIR / "generated_connectivity.py"
SUSCEPTIBILITY_FILE = BASE_DIR / "generated_susceptibility.py"
MODELS_FILE = BASE_DIR / "generated_models.py"

CONNECTIVITY_HEADER = '''"""Generated connectivity functions.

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

'''

SUSCEPTIBILITY_HEADER = '''"""Generated susceptibility functions.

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

'''

MODELS_HEADER = '''"""Generated spatial model functions.

Model functions should have this signature:
    def spatial_model_<event>(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float

Return a score in [0.0, 1.0] representing event spread/activation pressure from
src_cell to dst_cell.
"""

from __future__ import annotations
import math
from typing import Any

try:
    from generated_connectivity import *
    from generated_susceptibility import *
except Exception:
    pass


def _clamp01(x: float) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except Exception:
        return 0.0

'''

GENERATED_FILE_HEADERS = {
    CONNECTIVITY_FILE: CONNECTIVITY_HEADER,
    SUSCEPTIBILITY_FILE: SUSCEPTIBILITY_HEADER,
    MODELS_FILE: MODELS_HEADER,
}


def ensure_generated_files() -> None:
    for path, header in GENERATED_FILE_HEADERS.items():
        if not path.exists():
            path.write_text(header, encoding="utf-8")


ALLOWED_IMPORTS = {"math", "statistics", "typing"}
BLOCKED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars", "dir",
    "getattr", "setattr", "delattr", "breakpoint", "help", "quit", "exit",
}
BLOCKED_MODULES = {
    "os", "sys", "subprocess", "socket", "pathlib", "shutil", "pickle", "marshal", "importlib",
    "requests", "httpx", "urllib", "asyncio", "multiprocessing", "threading",
}


class CodeSafetyError(ValueError):
    pass


def sanitize_event_name(event_type: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_]+", "_", event_type.strip().lower()).strip("_")
    if not name:
        raise ValueError("event_type must contain at least one alphanumeric character")
    if name[0].isdigit():
        name = "event_" + name
    return name


def model_name_for_event(event_type: str) -> str:
    return "spatial_model_" + sanitize_event_name(event_type)


def _function_names_from_code(code: str) -> List[str]:
    tree = ast.parse(code)
    return [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]


def _existing_function_set(path: Path) -> set[str]:
    ensure_generated_files()
    return set(_function_names_from_code(path.read_text(encoding="utf-8")))


def function_exists(name: str, kind: Optional[Literal["connectivity", "susceptibility", "model"]] = None) -> bool:
    if kind == "connectivity":
        paths = [CONNECTIVITY_FILE]
    elif kind == "susceptibility":
        paths = [SUSCEPTIBILITY_FILE]
    elif kind == "model":
        paths = [MODELS_FILE]
    else:
        paths = [CONNECTIVITY_FILE, SUSCEPTIBILITY_FILE, MODELS_FILE]
    return any(name in _existing_function_set(path) for path in paths)


def _extract_function_source(path: Path, function_name: str) -> Optional[str]:
    ensure_generated_files()
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function_name:
            return "\n".join(lines[node.lineno - 1: node.end_lineno])
    return None


def generated_function_registry(include_sources: bool = False) -> Dict[str, Any]:
    ensure_generated_files()
    files = {
        "connectivity": CONNECTIVITY_FILE,
        "susceptibility": SUSCEPTIBILITY_FILE,
        "models": MODELS_FILE,
    }
    registry: Dict[str, Any] = {}
    for kind, path in files.items():
        names = [n for n in _function_names_from_code(path.read_text(encoding="utf-8")) if not n.startswith("_")]
        if include_sources:
            registry[kind] = {name: _extract_function_source(path, name) for name in names}
        else:
            registry[kind] = names
    return registry


def _validate_code_safety(code: str, expected_kind: Literal["connectivity", "susceptibility", "model"]) -> None:
    try:
        tree = ast.parse(textwrap.dedent(code).strip())
    except SyntaxError as e:
        raise CodeSafetyError(f"Generated code has syntax error: {e}") from e

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [alias.name.split(".")[0] for alias in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            for mod in modules:
                if mod in BLOCKED_MODULES or mod not in ALLOWED_IMPORTS:
                    raise CodeSafetyError(f"Import not allowed in generated code: {mod}")
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise CodeSafetyError(f"Blocked name in generated code: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise CodeSafetyError(f"Dunder attribute access is blocked: {node.attr}")
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name) and target.id in BLOCKED_NAMES:
                raise CodeSafetyError(f"Blocked call in generated code: {target.id}")
            if isinstance(target, ast.Attribute) and (target.attr in BLOCKED_NAMES or target.attr.startswith("__")):
                raise CodeSafetyError(f"Blocked attribute call in generated code: {target.attr}")

    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not functions:
        raise CodeSafetyError("Generated code must contain at least one function.")
    for fn in functions:
        arg_names = [a.arg for a in fn.args.args]
        if expected_kind == "connectivity" and (len(arg_names) < 2 or arg_names[:2] != ["src_cell", "dst_cell"]):
            raise CodeSafetyError(f"Connectivity function {fn.name} must start with args (src_cell, dst_cell, ...).")
        if expected_kind == "susceptibility" and (len(arg_names) < 1 or arg_names[0] != "cell"):
            raise CodeSafetyError(f"Susceptibility function {fn.name} must start with arg (cell, ...).")
        if expected_kind == "model":
            if len(arg_names) < 2 or arg_names[:2] != ["src_cell", "dst_cell"]:
                raise CodeSafetyError(f"Model function {fn.name} must start with args (src_cell, dst_cell, ...).")
            if not fn.name.startswith("spatial_model_"):
                raise CodeSafetyError(f"Model function {fn.name} must be named spatial_model_<event>.")


def _append_code(path: Path, code: str) -> List[str]:
    ensure_generated_files()
    code = textwrap.dedent(code).strip() + "\n"
    existing = path.read_text(encoding="utf-8")
    names = _function_names_from_code(code)
    duplicate = [name for name in names if re.search(rf"^def\s+{re.escape(name)}\s*\(", existing, flags=re.M)]
    if duplicate:
        raise ValueError(f"Refusing to overwrite existing function(s): {duplicate}")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n\n")
        f.write(code)
    return names


def _replace_or_append_single_function(path: Path, code: str, expected_name: str) -> List[str]:
    ensure_generated_files()
    code = textwrap.dedent(code).strip() + "\n"
    names = _function_names_from_code(code)
    if names != [expected_name]:
        raise ValueError(f"Expected exactly one function named {expected_name}, got {names}")
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == expected_name:
            new_lines = lines[: node.lineno - 1] + code.rstrip("\n").splitlines() + lines[node.end_lineno:]
            path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")
            return names
    return _append_code(path, code)


def normalize_nearby_cells(raw: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Merge layer-centric get_nearby_cells output into cell-centric records."""
    cells: Dict[str, Dict[str, Any]] = {}
    for layer_name, layer_cells in (raw or {}).items():
        if not isinstance(layer_cells, dict):
            continue
        for key, info in layer_cells.items():
            info = info or {}
            rec = cells.setdefault(
                key,
                {
                    "i": info.get("i"),
                    "j": info.get("j"),
                    "cell_lat": info.get("cell_lat"),
                    "cell_lon": info.get("cell_lon"),
                    "distance_km": info.get("distance_km", math.inf),
                    "layers": {},
                },
            )
            try:
                rec["distance_km"] = min(float(rec.get("distance_km", math.inf)), float(info.get("distance_km", math.inf)))
            except Exception:
                pass
            rec["layers"][layer_name] = info
    return cells


class FunctionSpec(BaseModel):
    kind: Literal["connectivity", "susceptibility"]
    name: str = Field(description="Python function name to create or reuse.")
    purpose: str
    relevant_layers: List[str] = Field(default_factory=list)
    depends_on: List[str] = Field(default_factory=list)
    implementation_notes: str = ""
    reuse_existing: bool = Field(default=False, description="True if the named function already exists and should be reused.")


class EventModelBlueprint(BaseModel):
    event_type: str
    normalized_event_name: str
    assumptions: List[str] = Field(default_factory=list)
    relevant_layers: List[str] = Field(default_factory=list)
    connectivity_functions: List[FunctionSpec] = Field(default_factory=list)
    susceptibility_functions: List[FunctionSpec] = Field(default_factory=list)
    model_function_name: str
    model_formula_notes: str = ""
    testing_notes: str = ""

    @field_validator("normalized_event_name")
    @classmethod
    def valid_event_name(cls, v: str) -> str:
        return sanitize_event_name(v)


class GeneratedFunction(BaseModel):
    kind: Literal["connectivity", "susceptibility", "model"]
    name: str
    purpose: str = ""
    code: str

    @field_validator("code")
    @classmethod
    def no_markdown_fences(cls, v: str) -> str:
        if "```" in v:
            raise ValueError("Do not include markdown code fences in code.")
        return textwrap.dedent(v).strip()


class AgentTraceStep(BaseModel):
    step: str
    status: str
    detail: Dict[str, Any] = Field(default_factory=dict)


BLUEPRINT_SYSTEM_PROMPT = """
You are an event-spread modeling architect.

Given an event type, available map layers, layer schemas, and existing generated
functions/models, produce a reusable event-specific spatial model blueprint.

Critical rules:
- Do NOT use latitude/longitude or sample locations during model creation.
- The model must be reusable across all areas where the layer schemas exist.
- Prefer reusing existing functions when their names/purposes fit.
- If an existing model for this event already exists, the manager should reuse it
  and this blueprint usually should not be needed.
- Connectivity functions model source-to-destination propagation/relationship.
- Susceptibility functions model a single cell's vulnerability/receptiveness.
- Do not overfit to one city or one sample location.
- The final model name must be spatial_model_<normalized_event_name>.

Return only JSON matching the EventModelBlueprint schema.
""".strip()


FUNCTION_CODE_SYSTEM_PROMPT = """
You are a cautious Python code-generation agent.

Generate exactly one pure-Python function for the requested spatial modeling spec.

Rules:
- Return only JSON matching GeneratedFunction.
- The code field contains only Python function code, no markdown fences.
- No imports in generated function code.
- No file IO, no network, no subprocess, no environment access.
- Do not use eval, exec, open, getattr, setattr, globals, locals, importlib, os, sys, pathlib, requests.
- Use robust dictionary access with .get(...).
- Helper functions available in generated files include: _clamp01, _layer, _data, _num.
- Return a float clamped to [0.0, 1.0].
- Generated code must be general and location-independent. Never hardcode lat/lon or area names.

Required signatures:
Connectivity:
    def name(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float:
Susceptibility:
    def name(cell: dict, context: dict | None = None) -> float:
Model:
    def spatial_model_<event>(src_cell: dict, dst_cell: dict, context: dict | None = None) -> float:

Cell shape:
    {
      "i": int, "j": int, "cell_lat": float, "cell_lon": float,
      "distance_km": float,
      "layers": {layer_name: {"data": {...}}}
    }
""".strip()


@dataclass
class SpatialModelManager:
    get_nearby_cells: Callable[[float, float, float], Dict[str, Dict[str, Dict[str, Any]]]]
    model_name: str = "gpt-4o"
    temperature: float = 0.0
    llm: Any = None

    def __post_init__(self) -> None:
        ensure_generated_files()

        # Also load layer information
        schema_filepath = "detection/layer_schema.json"
        layer_schema, self.known_layers = self.load_layer_data(schema_filepath)
        self.get_layer_schema = lambda layer_name: layer_schema.get(layer_name, {})


    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        try:
            from langchain_openai import ChatOpenAI
        except Exception as e:
            raise RuntimeError("Install langchain-openai to use LLM generation: pip install langchain-openai") from e
        
        self.config = get_config()
        openai = self.config["openai"]
        openai_api_key = openai["api"]
        langsmith_api_key = self.config["langsmith"]["api"]

        # Set up langsmith
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
        os.environ["OPENAI_API_KEY"] = openai_api_key

        self.llm = ChatOpenAI(model=self.model_name, temperature=self.temperature)
        return self.llm

    def _structured_invoke(self, schema: type[BaseModel], system_prompt: str, user_payload: Dict[str, Any]) -> BaseModel:
        llm = self._get_llm()
        user_prompt = json.dumps(user_payload, indent=2, sort_keys=True, default=str)
        try:
            structured = llm.with_structured_output(schema)
            result = structured.invoke([("system", system_prompt), ("user", user_prompt)])
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception:
            response = llm.invoke([("system", system_prompt), ("user", user_prompt)])
            content = getattr(response, "content", response)
            if not isinstance(content, str):
                content = str(content)
            content = content.strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?", "", content).strip()
                content = re.sub(r"```$", "", content).strip()
            return schema.model_validate_json(content)

    def load_layer_data(self, layer_schema_filepath):
        # This returns both the schema and the layer names
        with open(layer_schema_filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        return data, list(data.keys())

    def layer_schemas(self, layers: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        schemas: Dict[str, Any] = {}
        for layer in list(layers or self.known_layers):
            try:
                schemas[layer] = self.get_layer_schema(layer)
            except Exception as e:
                schemas[layer] = {"__schema_error__": str(e)}
        return schemas

    def sample_nearby_cells(self, lat: float, lon: float, radius_km: float = 2.0, limit: int = 12) -> Dict[str, Any]:
        raw = self.get_nearby_cells(lat, lon, radius_km)
        normalized = normalize_nearby_cells(raw)
        sorted_items = sorted(normalized.items(), key=lambda kv: float(kv[1].get("distance_km", math.inf) or math.inf))[:limit]
        return {k: v for k, v in sorted_items}

    def get_available_functions(self, include_sources: bool = False) -> Dict[str, Any]:
        return generated_function_registry(include_sources=include_sources)

    def event_model_exists(self, event_type: str) -> bool:
        return function_exists(model_name_for_event(event_type), "model")

    def build_agent_context(self, event_type: str, extra_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Build location-independent context for model creation."""
        return {
            "event_type": event_type,
            "normalized_event_name": sanitize_event_name(event_type),
            "available_layers": list(self.known_layers),
            "layer_schemas": self.layer_schemas(),
            "existing_generated_functions": self.get_available_functions(include_sources=True),
            "extra_context": extra_context or {},
            "location_independent_creation": True,
        }

    def plan_event_model(self, event_type: str, extra_context: Optional[Dict[str, Any]] = None) -> EventModelBlueprint:
        if self.event_model_exists(event_type):
            return EventModelBlueprint(
                event_type=event_type,
                normalized_event_name=sanitize_event_name(event_type),
                assumptions=["Existing event model found; reuse it instead of generating a duplicate."],
                relevant_layers=[],
                connectivity_functions=[],
                susceptibility_functions=[],
                model_function_name=model_name_for_event(event_type),
                model_formula_notes="Reused existing generated model.",
            )
        blueprint = self._structured_invoke(EventModelBlueprint, BLUEPRINT_SYSTEM_PROMPT, self.build_agent_context(event_type, extra_context))
        assert isinstance(blueprint, EventModelBlueprint)
        blueprint.normalized_event_name = sanitize_event_name(event_type)
        blueprint.model_function_name = model_name_for_event(event_type)

        # Mark helpers as reusable when names already exist.
        for spec in list(blueprint.connectivity_functions) + list(blueprint.susceptibility_functions):
            spec.reuse_existing = function_exists(spec.name, spec.kind)
        return blueprint

    def propose_spatial_model(self, event_type: str, extra_context: Optional[Dict[str, Any]] = None) -> EventModelBlueprint:
        return self.plan_event_model(event_type, extra_context)

    def generate_function_code(self, spec: FunctionSpec, blueprint: EventModelBlueprint, agent_context: Dict[str, Any]) -> GeneratedFunction:
        payload = {
            "requested_function": spec.model_dump(),
            "event_blueprint": blueprint.model_dump(),
            "agent_context": agent_context,
            "existing_generated_functions": self.get_available_functions(include_sources=True),
        }
        generated = self._structured_invoke(GeneratedFunction, FUNCTION_CODE_SYSTEM_PROMPT, payload)
        assert isinstance(generated, GeneratedFunction)
        generated.kind = spec.kind
        generated.name = spec.name
        _validate_code_safety(generated.code, generated.kind)
        names = _function_names_from_code(generated.code)
        if names != [spec.name]:
            raise CodeSafetyError(f"Generated helper must define exactly {spec.name}, got {names}")
        return generated

    def generate_model_code(self, blueprint: EventModelBlueprint, agent_context: Dict[str, Any]) -> GeneratedFunction:
        payload = {
            "requested_model_name": blueprint.model_function_name,
            "event_blueprint": blueprint.model_dump(),
            "agent_context": agent_context,
            "existing_generated_functions": self.get_available_functions(include_sources=True),
            "instruction": "Generate the final location-independent model function. It may call reusable connectivity and susceptibility functions by name.",
        }
        generated = self._structured_invoke(GeneratedFunction, FUNCTION_CODE_SYSTEM_PROMPT, payload)
        assert isinstance(generated, GeneratedFunction)
        generated.kind = "model"
        generated.name = blueprint.model_function_name
        _validate_code_safety(generated.code, "model")
        names = _function_names_from_code(generated.code)
        if names != [blueprint.model_function_name]:
            raise CodeSafetyError(f"Generated model must define exactly {blueprint.model_function_name}, got {names}")
        return generated

    def save_generated_function(self, fn: GeneratedFunction, overwrite: bool = False) -> List[str]:
        _validate_code_safety(fn.code, fn.kind)
        path = {"connectivity": CONNECTIVITY_FILE, "susceptibility": SUSCEPTIBILITY_FILE, "model": MODELS_FILE}[fn.kind]
        if overwrite:
            return _replace_or_append_single_function(path, fn.code, fn.name)
        return _append_code(path, fn.code)

    def create_event_model(
        self,
        event_type: str,
        extra_context: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
        force_rebuild: bool = False,
        overwrite_helpers: bool = False,
    ) -> Dict[str, Any]:
        """Create or reuse an event-specific model. This method is intentionally location-independent."""
        trace: List[AgentTraceStep] = []
        model_name = model_name_for_event(event_type)

        if self.event_model_exists(event_type) and not force_rebuild:
            trace.append(AgentTraceStep(step="reuse_existing_model", status="ok", detail={"model_function_name": model_name}))
            return {
                "event_type": event_type,
                "model_function_name": model_name,
                "reused_existing_model": True,
                "created_or_updated": False,
                "dry_run": dry_run,
                "trace": [step.model_dump() for step in trace],
                "existing_generated_functions": self.get_available_functions(include_sources=False),
                "files": {"connectivity": str(CONNECTIVITY_FILE), "susceptibility": str(SUSCEPTIBILITY_FILE), "models": str(MODELS_FILE)},
            }

        agent_context = self.build_agent_context(event_type, extra_context)
        trace.append(AgentTraceStep(step="discover_context", status="ok", detail={
            "available_layers": agent_context["available_layers"],
            "existing_generated_functions": self.get_available_functions(include_sources=False),
            "location_independent_creation": True,
        }))

        blueprint = self.plan_event_model(event_type, extra_context)
        trace.append(AgentTraceStep(step="plan_event_model", status="ok", detail=blueprint.model_dump()))

        generated: List[GeneratedFunction] = []
        saved: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []

        for spec in list(blueprint.connectivity_functions) + list(blueprint.susceptibility_functions):
            if function_exists(spec.name, spec.kind) and not overwrite_helpers:
                skipped.append({"name": spec.name, "kind": spec.kind, "reason": "reused_existing_helper"})
                trace.append(AgentTraceStep(step="reuse_existing_helper", status="ok", detail={"name": spec.name, "kind": spec.kind}))
                continue
            fn = self.generate_function_code(spec, blueprint, agent_context)
            generated.append(fn)
            trace.append(AgentTraceStep(step="generate_helper", status="validated", detail={"name": fn.name, "kind": fn.kind}))
            if not dry_run:
                names = self.save_generated_function(fn, overwrite=overwrite_helpers)
                saved.append({"name": fn.name, "kind": fn.kind, "saved_names": names})
                trace.append(AgentTraceStep(step="save_helper", status="ok", detail={"name": fn.name, "kind": fn.kind}))

        model_fn = self.generate_model_code(blueprint, agent_context)
        generated.append(model_fn)
        trace.append(AgentTraceStep(step="generate_model", status="validated", detail={"name": model_fn.name}))
        if not dry_run:
            names = self.save_generated_function(model_fn, overwrite=force_rebuild)
            saved.append({"name": model_fn.name, "kind": model_fn.kind, "saved_names": names})
            trace.append(AgentTraceStep(step="save_model", status="ok", detail={"name": model_fn.name}))

        return {
            "event_type": event_type,
            "model_function_name": blueprint.model_function_name,
            "reused_existing_model": False,
            "created_or_updated": not dry_run,
            "blueprint": blueprint.model_dump(),
            "generated_functions": [fn.model_dump() for fn in generated],
            "saved": saved,
            "skipped": skipped,
            "dry_run": dry_run,
            "trace": [step.model_dump() for step in trace],
            "files": {"connectivity": str(CONNECTIVITY_FILE), "susceptibility": str(SUSCEPTIBILITY_FILE), "models": str(MODELS_FILE)},
        }

    def create_or_update_spatial_model(self, event_type: str, extra_context: Optional[Dict[str, Any]] = None, dry_run: bool = False, force_rebuild: bool = False) -> Dict[str, Any]:
        return self.create_event_model(event_type, extra_context=extra_context, dry_run=dry_run, force_rebuild=force_rebuild)

    def _load_generated_models_module(self):
        ensure_generated_files()
        importlib.invalidate_caches()
        import detection.particle_filter.spatial.generated_connectivity  # type: ignore
        import detection.particle_filter.spatial.generated_susceptibility  # type: ignore
        import detection.particle_filter.spatial.generated_models  # type: ignore
        importlib.reload(detection.particle_filter.spatial.generated_connectivity)
        importlib.reload(detection.particle_filter.spatial.generated_susceptibility)
        return importlib.reload(detection.particle_filter.spatial.generated_models)

    def score_event_spread(self, event_type: str, src_cell: Dict[str, Any], dst_cell: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> float:
        module = self._load_generated_models_module()
        fn_name = model_name_for_event(event_type)
        if not hasattr(module, fn_name):
            raise ValueError(f"No generated model function named {fn_name}. Create it first with create_event_model({event_type!r}).")
        fn = getattr(module, fn_name)
        return max(0.0, min(1.0, float(fn(src_cell, dst_cell, context or {}))))

    def run_event_model_at_location(
        self,
        event_type: str,
        lat: float,
        lon: float,
        radius_km: float,
        source_cell_key: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Fetch nearby cells for a runtime location and score the event model over those cells."""
        cells = self.sample_nearby_cells(lat, lon, radius_km, limit=10_000)
        if not cells:
            return {"event_type": event_type, "status": "no_cells", "scores": []}

        if source_cell_key is None:
            source_cell_key = min(cells, key=lambda k: float(cells[k].get("distance_km", math.inf) or math.inf))
        if source_cell_key not in cells:
            raise ValueError(f"source_cell_key {source_cell_key!r} was not found in nearby cells")

        src_cell = cells[source_cell_key]
        scores: List[Dict[str, Any]] = []
        for key, dst_cell in cells.items():
            if key == source_cell_key:
                continue
            score = self.score_event_spread(event_type, src_cell, dst_cell, context or {})
            scores.append({
                "cell_key": key,
                "score": score,
                "i": dst_cell.get("i"),
                "j": dst_cell.get("j"),
                "cell_lat": dst_cell.get("cell_lat"),
                "cell_lon": dst_cell.get("cell_lon"),
                "distance_km": dst_cell.get("distance_km"),
            })
        scores.sort(key=lambda x: x["score"], reverse=True)
        if top_k is not None:
            scores = scores[:top_k]
        return {
            "event_type": event_type,
            "model_function_name": model_name_for_event(event_type),
            "runtime_location": {"lat": lat, "lon": lon, "radius_km": radius_km},
            "source_cell_key": source_cell_key,
            "source_cell": src_cell,
            "scores": scores,
        }

    def smoke_test_event_model(self, event_type: str, lat: float, lon: float, radius_km: float = 2.0) -> Dict[str, Any]:
        try:
            result = self.run_event_model_at_location(event_type, lat, lon, radius_km, top_k=1, context={"source_event_probability": 1.0, "source_event_intensity": 1.0})
            if not result.get("scores"):
                return {"status": "skipped", "reason": "need at least two sampled cells"}
            return {"status": "ok", "top_score": result["scores"][0]}
        except Exception as e:
            return {"status": "error", "error": str(e)}


def _stub_get_nearby_cells(lat: float, lon: float, radius_km: float) -> Dict[str, Dict[str, Dict[str, Any]]]:
    return {
        "weather": {
            "0_0": {"i": 0, "j": 0, "cell_lat": lat, "cell_lon": lon, "distance_km": 0.0, "data": {"data_temp_f": 85, "wind_speed_mph": 14, "humidity_pct": 18, "wind_direction_deg": 270}},
            "0_1": {"i": 0, "j": 1, "cell_lat": lat, "cell_lon": lon + 0.01, "distance_km": 1.0, "data": {"data_temp_f": 88, "wind_speed_mph": 17, "humidity_pct": 15, "wind_direction_deg": 270}},
        },
        "population": {
            "0_0": {"i": 0, "j": 0, "cell_lat": lat, "cell_lon": lon, "distance_km": 0.0, "data": {"population": 2500, "population_density": 5000}},
            "0_1": {"i": 0, "j": 1, "cell_lat": lat, "cell_lon": lon + 0.01, "distance_km": 1.0, "data": {"population": 4500, "population_density": 8500}},
        },
        "elevation": {
            "0_0": {"i": 0, "j": 0, "cell_lat": lat, "cell_lon": lon, "distance_km": 0.0, "data": {"elevation_m": 120, "slope_deg": 6}},
            "0_1": {"i": 0, "j": 1, "cell_lat": lat, "cell_lon": lon + 0.01, "distance_km": 1.0, "data": {"elevation_m": 160, "slope_deg": 12}},
        },
        "roads": {
            "0_0": {"i": 0, "j": 0, "cell_lat": lat, "cell_lon": lon, "distance_km": 0.0, "data": {"road_count": 3, "major_road": True}},
            "0_1": {"i": 0, "j": 1, "cell_lat": lat, "cell_lon": lon + 0.01, "distance_km": 1.0, "data": {"road_count": 8, "major_road": True}},
        },
    }


# def _stub_get_layer_schema(layer_name: str) -> Dict[str, Any]:
#     examples = {
#         "weather": {"data_temp_f": 80, "wind_speed_mph": 10, "humidity_pct": 30, "wind_direction_deg": 270},
#         "roads": {"road_count": 5, "major_road": True, "nearest_road_km": 0.2},
#         "population": {"population": 1000, "population_density": 4000},
#         "elevation": {"elevation_m": 250, "slope_deg": 12, "aspect_deg": 180},
#     }
#     return examples.get(layer_name, {})








def create_spatial_manager(
    get_nearby_cells: Callable[[float, float, float], Dict[str, Dict[str, Dict[str, Any]]]] = get_nearby_cells,
    # get_layer_schema: Callable[[str], Dict[str, Any]] = _stub_get_layer_schema,
    model_name: str = "gpt-4o",
    temperature: float = 0.0,
    # known_layers: Sequence[str] = ("weather", "roads", "population", "elevation"),
    llm: Any = None,
) -> SpatialModelManager:
    return SpatialModelManager(get_nearby_cells, model_name, temperature, llm)


def _load_fastmcp_class():
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore
        return FastMCP
    except Exception:
        from fastmcp import FastMCP  # type: ignore
        return FastMCP


def create_mcp_server(manager: SpatialModelManager):
    FastMCP = _load_fastmcp_class()
    mcp = FastMCP("SpatialModelManager")

    @mcp.tool()
    def get_available_functions(include_sources: bool = False) -> str:
        """List generated connectivity, susceptibility, and model functions."""
        return json.dumps(manager.get_available_functions(include_sources), indent=2, default=str)

    @mcp.tool()
    def inspect_layer_schema(layer_name: str) -> str:
        """Return the example schema/data dictionary for a map layer."""
        return json.dumps(manager.get_layer_schema(layer_name), indent=2, default=str)

    @mcp.tool()
    def sample_nearby_cells(lat: float, lon: float, radius_km: float = 2.0, limit: int = 12) -> str:
        """Return runtime nearby cells. This is for execution/testing, not model creation."""
        return json.dumps(manager.sample_nearby_cells(lat, lon, radius_km, limit), indent=2, default=str)

    @mcp.tool()
    def plan_event_model(event_type: str, extra_context_json: str = "{}") -> str:
        """Plan an event model without using latitude/longitude and without saving code."""
        plan = manager.plan_event_model(event_type, json.loads(extra_context_json or "{}"))
        return plan.model_dump_json(indent=2)

    @mcp.tool()
    def create_event_model(event_type: str, extra_context_json: str = "{}", dry_run: bool = False, force_rebuild: bool = False, overwrite_helpers: bool = False) -> str:
        """Create or reuse an event model. Location-independent; no lat/lon arguments."""
        result = manager.create_event_model(event_type, json.loads(extra_context_json or "{}"), dry_run=dry_run, force_rebuild=force_rebuild, overwrite_helpers=overwrite_helpers)
        return json.dumps(result, indent=2, default=str)

    @mcp.tool()
    def run_event_model_at_location(event_type: str, lat: float, lon: float, radius_km: float, source_cell_key: str | None = None, context_json: str = "{}", top_k: int | None = None) -> str:
        """Execute an already-created event model at a runtime lat/lon by fetching nearby cells."""
        result = manager.run_event_model_at_location(event_type, lat, lon, radius_km, source_cell_key, json.loads(context_json or "{}"), top_k)
        return json.dumps(result, indent=2, default=str)

    @mcp.tool()
    def validate_and_save_function(kind: str, code: str, overwrite: bool = False) -> str:
        """Validate and save one pure Python generated function into the correct generated file."""
        if kind not in {"connectivity", "susceptibility", "model"}:
            raise ValueError("kind must be one of: connectivity, susceptibility, model")
        names = _function_names_from_code(code)
        if not names:
            raise ValueError("code must define at least one function")
        fn = GeneratedFunction(kind=kind, name=names[0], code=code)  # type: ignore[arg-type]
        saved_names = manager.save_generated_function(fn, overwrite=overwrite)
        return json.dumps({"saved_names": saved_names}, indent=2)

    # Backward-compatible MCP aliases. They now ignore location at creation time.
    @mcp.tool()
    def propose_spatial_model(event_type: str, extra_context_json: str = "{}") -> str:
        plan = manager.plan_event_model(event_type, json.loads(extra_context_json or "{}"))
        return plan.model_dump_json(indent=2)

    @mcp.tool()
    def create_or_update_spatial_model(event_type: str, extra_context_json: str = "{}", dry_run: bool = False, force_rebuild: bool = False) -> str:
        result = manager.create_event_model(event_type, json.loads(extra_context_json or "{}"), dry_run=dry_run, force_rebuild=force_rebuild)
        return json.dumps(result, indent=2, default=str)

    return mcp


if __name__ == "__main__":
    ensure_generated_files()
    manager = create_spatial_manager()
    manager.create_event_model("wildfire")


    # mcp = create_mcp_server(manager)
    # try:
    #     mcp.run(transport="http", host="127.0.0.1", port=8005)
    # except TypeError:
    #     mcp.run(transport="streamable-http", host="127.0.0.1", port=8005, mount_path="/mcp")
