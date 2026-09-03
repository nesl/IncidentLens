import argparse
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
import asyncio
from pydantic import BaseModel, Field
import math
from copy import deepcopy
import json
import os

import random
import asyncio

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles




# =============================
# LOAD CONFIG
# =============================
with open("./detection/config.json") as f:
    CONFIG = json.load(f)

LAT_MIN = CONFIG["lat_min"]
LON_MIN = CONFIG["lon_min"]
LAT_MAX = CONFIG["lat_max"]
LON_MAX = CONFIG["lon_max"]
CELL_KM = CONFIG["cell_km"]

# Compute grid scaling
EARTH_KM_PER_DEG_LAT = 111.0
LAT_DEG = CELL_KM / EARTH_KM_PER_DEG_LAT
LAT_MID = (LAT_MIN + LAT_MAX) / 2
LON_DEG = CELL_KM / (EARTH_KM_PER_DEG_LAT * math.cos(math.radians(LAT_MID)))

def calculate_deg(cell_km=CELL_KM):

    lat_deg = cell_km / EARTH_KM_PER_DEG_LAT
    lat_mid = (LAT_MIN + LAT_MAX) / 2
    lon_deg = cell_km / (EARTH_KM_PER_DEG_LAT * math.cos(math.radians(lat_mid)))

    return lat_deg, lon_deg


def _cell_bounds_from_index(i, j, cell_km=CELL_KM):
    """Return Leaflet-style [[lat1, lon1], [lat2, lon2]] bounds for one grid cell."""
    lat_deg, lon_deg = calculate_deg(cell_km)
    lat1 = LAT_MIN + int(i) * lat_deg
    lon1 = LON_MIN + int(j) * lon_deg
    return [[lat1, lon1], [lat1 + lat_deg, lon1 + lon_deg]]

def _grid_shape_for_cell_km(cell_km=CELL_KM):
    """Return approximate (num_rows, num_cols) for the configured grid/cell size."""
    lat_deg, lon_deg = calculate_deg(cell_km)
    rows = int(math.ceil((LAT_MAX - LAT_MIN) / lat_deg))
    cols = int(math.ceil((LON_MAX - LON_MIN) / lon_deg))
    return max(0, rows), max(0, cols)


def _cell_index_in_bounds(i, j, cell_km=CELL_KM):
    """Return True when a grid index is inside the configured map extent."""
    rows, cols = _grid_shape_for_cell_km(cell_km)
    try:
        i = int(i)
        j = int(j)
    except Exception:
        return False
    return 0 <= i < rows and 0 <= j < cols


def _filter_in_bounds_cells(cells, cell_km=CELL_KM):
    """Drop out-of-bounds grid cells instead of letting them reach the frontend."""
    kept = []
    skipped = 0
    for cell in cells or []:
        try:
            i = int(cell.get("i"))
            j = int(cell.get("j"))
        except Exception:
            skipped += 1
            continue
        if _cell_index_in_bounds(i, j, cell_km):
            kept.append(cell)
        else:
            skipped += 1
    return kept, skipped


def _convex_hull_latlon(points):
    """Monotonic-chain convex hull over (lat, lon) points, returned as [lat, lon]."""
    # Use x=lon, y=lat for orientation tests. De-duplicate points first.
    pts = sorted({(float(lon), float(lat)) for lat, lon in points})
    if len(pts) <= 1:
        return [[pts[0][1], pts[0][0]]] if pts else []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper = []
    for pt in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    hull = lower[:-1] + upper[:-1]
    return [[lat, lon] for lon, lat in hull]

def polygon_coordinates_from_cells(cells, cell_km=CELL_KM):
    """Trace a convex outer polygon around grid cells and fill the middle.

    This uses every selected cell corner, not just centers, so a single cell becomes
    its rectangle and multiple cells become the convex outer envelope requested for
    the incident-coverage overlay.
    """
    corners = []
    for cell in cells or []:
        try:
            i = int(cell.get("i"))
            j = int(cell.get("j"))
        except Exception:
            continue
        if not _cell_index_in_bounds(i, j, cell_km):
            continue
        (lat1, lon1), (lat2, lon2) = _cell_bounds_from_index(i, j, cell_km)
        corners.extend([(lat1, lon1), (lat1, lon2), (lat2, lon2), (lat2, lon1)])
    return _convex_hull_latlon(corners)

# Initialize particle filter
# grid_pf = GridParticleFilter(grid_shape(), num_particles=100)



# =============================

class LatLonPoint(BaseModel):
    lat: float
    lon: float
    color_intensity: int = 100 # value of 0-100 for intensity of color
    color: str = "red"
    text: str = ""

class IndexPoint(BaseModel):
    i: int
    j: int
    color_intensity: int = 100 # value of 0-100 for intensity of color
    color: str = "red"
    text: str = ""
    data: dict = Field(default_factory=dict) # this is for any additional data we want to store in the cell (e.g. for provenance)

class HighlightBatchRequest(BaseModel):
    layer_name: str
    cell_km: float
    data: list[IndexPoint]
    # None means "do not change this layer's current visibility".
    # New layers default to visible=True unless this is explicitly set.
    visible: Optional[bool] = None

class LayerVisibilityRequest(BaseModel):
    layer_name: str
    visible: bool

class ClearLayerRequest(BaseModel):
    layer_name: str
    # None means preserve current layer visibility if the layer already exists.
    visible: Optional[bool] = None

class ClearVisualizationRequest(BaseModel):
    # Preserve static map-context layers by default so the hypothesis proposal can
    # still read population/elevation/building/road context from the grid.
    preserve_static_layers: bool = True
    static_layer_names: Optional[List[str]] = None

class PolygonFromCellsItem(BaseModel):
    polygon_id: str = "incident_coverage"
    # List of grid-cell dictionaries with at least i and j. Extra fields are ignored.
    cells: list[dict] = Field(default_factory=list)
    color_intensity: int = 70
    color: str = "#00E5FF"
    fill_opacity: float = 0.32
    stroke_opacity: float = 0.85
    weight: int = 2
    text: str = ""
    data: dict = Field(default_factory=dict)

class HighlightPolygonFromCellsRequest(BaseModel):
    layer_name: str
    cell_km: float = CELL_KM
    polygons: list[PolygonFromCellsItem] = Field(default_factory=list)
    # None means preserve existing visibility if the layer already exists.
    visible: Optional[bool] = None

app = FastAPI()

app.mount("/static", StaticFiles(directory="detection/visualization"), name="static")

@app.get("/")
def serve_index():
    return FileResponse("detection/visualization/index.html")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

clients: List[WebSocket] = []
active_cells = {}  # (i, j) -> intensity


# =============================
# DISPLAY PRIORITY
# =============================
# Lower-priority layers are rendered first. Higher-priority layers are rendered
# later and therefore appear visually above lower-priority layers in Leaflet.
# This is important for source hypotheses: they should remain visible even when
# they overlap a dense ground-truth/region layer.
DEFAULT_LAYER_DISPLAY_PRIORITY = 100
LOW_PRIORITY_LAYER_KEYWORDS = (
    "ground_truth",
    "groundtruth",
    "gt",
    "truth",
    "region",
)
HIGH_PRIORITY_LAYER_KEYWORDS = (
    "source_hypotheses",
    "source_hypothesis",
    "hypotheses",
    "hypothesis",
    "particles",
    "particle",
)

# Candidate incidents/clusters should render above individual hypotheses.
CLUSTER_LAYER_KEYWORDS = (
    "candidate_incidents",
    "candidate_incident",
    "incident_clusters",
    "incident_cluster",
    "clusters",
    "cluster",
    "discovered_incidents",
    "discovered_incident",
)

# Final incident predictions should render above candidate clusters and source
# hypotheses, because they are the highest-level user-facing result.
PREDICTION_LAYER_KEYWORDS = (
    "incident_predictions",
    "incident_prediction",
    "final_incidents",
    "final_incident",
    "predicted_incidents",
    "predicted_incident",
    "prediction",
)

# Composite incident layers render above individual final predictions so the
# membership/grouping overlay is visible when toggled on.
COMPOSITION_LAYER_KEYWORDS = (
    "incident_compositions",
    "incident_composition",
    "composite_incidents",
    "composite_incident",
    "compositions",
    "composition",
    "operational_complex",
)

# Layers that should remain stored when full_pipeline.py clears the visualization
# on startup. These are static context layers supplied through the API; dynamic
# incident/hypothesis/ground-truth overlays are removed.
DEFAULT_STATIC_VISUALIZATION_LAYERS = {
    "population",
    "elevation",
    "elevation_meters",
    "cikr",
    "buildings",
    "roads",
}


def _env_truthy(value, *, default=True):
    if value is None:
        return bool(default)
    return str(value).strip().lower() not in {"0", "false", "no", "off", "disabled"}


# Display overlays are enabled by default.  Disable them when this server is
# being used as an inference/context server only: static map-prior layers remain
# stored/queryable through /grid/get_cells, while dynamic display overlays such
# as ground truth, sensor observations, hypotheses, clusters, predictions, and
# composition layers are accepted as no-ops.
DISPLAY_OVERLAYS_ENABLED = _env_truthy(os.environ.get("GRID_SERVER_DISPLAY_OVERLAYS"), default=True)


class DisplayOverlayModeRequest(BaseModel):
    enabled: bool
    clear_dynamic_layers: bool = True


def is_static_layer_name(layer_name) -> bool:
    normalized = str(layer_name or "").strip().lower()
    static_names = {str(x).strip().lower() for x in DEFAULT_STATIC_VISUALIZATION_LAYERS}
    if normalized in static_names:
        return True
    # Allow static layer variants such as population_density or roads_major.
    return any(normalized.startswith(name + "_") for name in static_names)


def display_overlay_allowed_for_layer(layer_name) -> bool:
    return bool(DISPLAY_OVERLAYS_ENABLED or is_static_layer_name(layer_name))


def display_overlay_disabled_response(layer_name, *, mode, input_cells=None, input_polygons=None):
    payload = {
        "status": "ok",
        "mode": mode,
        "layer_name": str(layer_name),
        "display_overlays_enabled": bool(DISPLAY_OVERLAYS_ENABLED),
        "overlay_dropped": True,
        "reason": "display_overlays_disabled_dynamic_layer_noop",
    }
    if input_cells is not None:
        payload["input_cells"] = int(input_cells)
        payload["stored_cells"] = 0
    if input_polygons is not None:
        payload["input_polygons"] = int(input_polygons)
        payload["stored_polygons"] = 0
    return payload


def layer_display_priority(layer_name: str) -> int:
    """Return a stable display priority for a layer name.

    Ground-truth/region layers are intentionally low priority. Hypothesis and
    particle layers are intentionally high priority so they are drawn on top.
    Candidate clusters render above hypotheses, and final incident predictions
    render above both.
    """
    normalized = str(layer_name or "").strip().lower()

    for keyword in COMPOSITION_LAYER_KEYWORDS:
        if keyword in normalized:
            return 1300

    for keyword in PREDICTION_LAYER_KEYWORDS:
        if keyword in normalized:
            return 1200

    for keyword in CLUSTER_LAYER_KEYWORDS:
        if keyword in normalized:
            return 1100

    for keyword in HIGH_PRIORITY_LAYER_KEYWORDS:
        if keyword in normalized:
            return 1000

    for keyword in LOW_PRIORITY_LAYER_KEYWORDS:
        if normalized == keyword or normalized.startswith(keyword + "_") or normalized.endswith("_" + keyword) or keyword in normalized:
            return 10

    return DEFAULT_LAYER_DISPLAY_PRIORITY



class Grid:
    
    # A grid is made up of multiple layers
    #  each layer may operate at a different resolution/cell size
    #  
    def __init__(self):
        # self.grid_resolutions = {}  # This is keys of "cell_km" and layer names (e.g. population)

        self.layer_names = [] # This is all layer names


        # layer_name : {
        #         {(i,j): values}
        # }
        self.layer_cells = {}

        # layer_name -> bool. A hidden layer remains stored/queryable in
        # layer_cells, but is omitted from the WebSocket display stream.
        self.layer_visible = {}

        # layer_name -> {"i_j": display-info}. These zero-intensity records are
        # emitted for cells removed from dynamic layers. They are useful for
        # frontends that update cells incrementally rather than clearing and
        # redrawing the whole snapshot on every WebSocket message.
        self.layer_tombstones = {}

        # layer_name -> {polygon_id: polygon-info}. Polygon layers are used for
        # incident-coverage hulls derived from predicted source cells.
        self.layer_polygons = {}

        # Summary of the most recent add_batch/add_polygons call, including cells
        # skipped because they were outside the configured grid extent.
        self.last_add_summary = {}

        self.prov_connections = []  # this is [parent, child] for layer names to determine provenance


    # Get items
    def get_layer_cells(self):
        return self.layer_cells

    def get_layer_visibility(self):
        return dict(self.layer_visible)

    def get_layer_metadata(self):
        return {
            layer_name: {
                "visible": self.layer_visible.get(layer_name, True),
                "num_cells": len(self.layer_cells.get(layer_name, {})),
                "num_polygons": len(self.layer_polygons.get(layer_name, {})),
                "display_priority": layer_display_priority(layer_name),
            }
            for layer_name in self.layer_names
        }

    def remove_dynamic_layer_if_present(self, layer_name):
        """Remove one dynamic display layer while preserving static map-prior layers."""
        if is_static_layer_name(layer_name):
            return {"removed": False, "reason": "static_layer_preserved"}
        removed_cells = len(self.layer_cells.get(layer_name, {}))
        removed_polygons = len(self.layer_polygons.get(layer_name, {}))
        if layer_name in self.layer_names:
            self.layer_names = [name for name in self.layer_names if name != layer_name]
        self.layer_cells.pop(layer_name, None)
        self.layer_polygons.pop(layer_name, None)
        self.layer_tombstones.pop(layer_name, None)
        self.layer_visible.pop(layer_name, None)
        self.prov_connections = [
            (parent, child)
            for parent, child in self.prov_connections
            if parent != layer_name and child != layer_name
        ]
        return {"removed": bool(removed_cells or removed_polygons), "removed_cells": removed_cells, "removed_polygons": removed_polygons}

    def remove_all_dynamic_layers(self):
        """Remove all non-static overlay layers and keep map-prior layers available."""
        removed = []
        for layer_name in list(self.layer_names):
            if is_static_layer_name(layer_name):
                continue
            summary = self.remove_dynamic_layer_if_present(layer_name)
            removed.append({"layer_name": layer_name, **summary})
        return removed

    def set_layer_visibility(self, layer_name, visible):
        # Allow UI controls to toggle a layer before the producer has populated
        # it. When data arrives later, add_batch/add_polygons preserves this
        # visibility setting unless explicitly overwritten.
        if layer_name not in self.layer_names:
            self.layer_names.append(layer_name)
        self.layer_cells.setdefault(layer_name, {})
        self.layer_polygons.setdefault(layer_name, {})

        self.layer_visible[layer_name] = bool(visible)
        return self.get_layer_metadata()[layer_name]


    # Add to our grid object
    def add_batch(self, req: HighlightBatchRequest):
        layer_name = req.layer_name
        cell_km = req.cell_km
        points = req.data

        lat_deg, lon_deg = calculate_deg(cell_km)

        if layer_name not in self.layer_names:
            self.layer_names.append(layer_name)

        if layer_name not in self.layer_cells:
            self.layer_cells[layer_name] = {}

        # Visibility is layer-level, not cell-level. Hidden layers are still
        # stored and queryable; they are just not returned to the frontend for
        # display. Existing layer visibility is preserved unless req.visible is
        # explicitly provided.
        if layer_name not in self.layer_visible:
            self.layer_visible[layer_name] = True if req.visible is None else bool(req.visible)
        elif req.visible is not None:
            self.layer_visible[layer_name] = bool(req.visible)

        skipped_out_of_bounds = 0
        for p in points:
            if not _cell_index_in_bounds(p.i, p.j, cell_km):
                skipped_out_of_bounds += 1
                continue

            index_str = f"{p.i}_{p.j}"

            self.layer_cells[layer_name][index_str] = {
                "color_intensity": p.color_intensity,
                "text": p.text,
                "color": p.color,
                "lat_deg": lat_deg,
                "lon_deg": lon_deg,
                "data": p.data
            }
            # If a previously removed cell becomes active again, stop emitting
            # its zero-intensity removal marker.
            self.layer_tombstones.get(layer_name, {}).pop(index_str, None)

        self.last_add_summary = {
            "layer_name": layer_name,
            "input_cells": len(points or []),
            "stored_cells": len(self.layer_cells.get(layer_name, {})),
            "skipped_out_of_bounds": skipped_out_of_bounds,
        }
        return dict(self.last_add_summary)

    def add_polygons(self, req: HighlightPolygonFromCellsRequest, *, replace=True):
        """Add or replace polygon overlays for a layer.

        The request supplies grid cells. The server computes the convex outer hull
        using its own grid configuration, so clients do not need to know lat/lon
        bounds or cell-degree conversions.
        """
        layer_name = req.layer_name
        if layer_name not in self.layer_names:
            self.layer_names.append(layer_name)
        if layer_name not in self.layer_polygons or replace:
            self.layer_polygons[layer_name] = {}

        if layer_name not in self.layer_visible:
            if req.visible is None and ("polygon_coverage" in str(layer_name).lower() or "incident_coverage" in str(layer_name).lower()):
                self.layer_visible[layer_name] = False
            else:
                self.layer_visible[layer_name] = True if req.visible is None else bool(req.visible)
        elif req.visible is not None:
            self.layer_visible[layer_name] = bool(req.visible)

        skipped_out_of_bounds_total = 0
        for polygon in req.polygons:
            in_bounds_cells, skipped_out_of_bounds = _filter_in_bounds_cells(polygon.cells, req.cell_km)
            skipped_out_of_bounds_total += skipped_out_of_bounds
            coords = polygon_coordinates_from_cells(in_bounds_cells, req.cell_km)
            if len(coords) < 3:
                continue
            polygon_id = str(polygon.polygon_id or f"polygon_{len(self.layer_polygons[layer_name])}")
            self.layer_polygons[layer_name][polygon_id] = {
                "id": polygon_id,
                "coordinates": coords,
                "color_intensity": polygon.color_intensity,
                "color": polygon.color,
                "fill_opacity": polygon.fill_opacity,
                "stroke_opacity": polygon.stroke_opacity,
                "weight": polygon.weight,
                "text": polygon.text,
                "data": polygon.data,
                "num_source_cells": len(in_bounds_cells or []),
                "skipped_out_of_bounds_cells": skipped_out_of_bounds,
            }

        self.last_add_summary = {
            "layer_name": layer_name,
            "input_polygons": len(req.polygons or []),
            "stored_polygons": len(self.layer_polygons.get(layer_name, {})),
            "skipped_out_of_bounds_cells": skipped_out_of_bounds_total,
        }
        return dict(self.last_add_summary)

    def add_prov(self, parent, child):

        if parent not in self.layer_names:
            print("Parent not in existing grid layers")
        if child not in self.layer_names:
            print("Child not in existing grid layers")
        
        self.prov_connections.append((parent,child))
        
        # print(self.prov_connections)


    def mark_layer_cells_removed(self, layer_name, removed_cells):
        """Remember removed cells as zero-intensity tombstones for display clients."""
        if not removed_cells:
            return
        self.layer_tombstones.setdefault(layer_name, {})
        for index_str, info in removed_cells.items():
            tombstone = dict(info)
            tombstone["color_intensity"] = 0
            tombstone["text"] = ""
            tombstone["remove"] = True
            self.layer_tombstones[layer_name][index_str] = tombstone

    def clear_visualization(self, preserve_static_layers=True, static_layer_names=None):
        """Clear dynamic visualization layers while optionally preserving static context."""
        static_names = set(static_layer_names or DEFAULT_STATIC_VISUALIZATION_LAYERS)
        preserved_names = []
        removed_names = []
        removed_cells_by_layer = {}

        for layer_name in list(self.layer_names):
            if preserve_static_layers and layer_name in static_names:
                preserved_names.append(layer_name)
                continue
            removed_names.append(layer_name)
            removed_cells_by_layer[layer_name] = dict(self.layer_cells.get(layer_name, {}))

        for layer_name, removed_cells in removed_cells_by_layer.items():
            self.mark_layer_cells_removed(layer_name, removed_cells)

        self.layer_names = [name for name in self.layer_names if name in preserved_names]
        self.layer_cells = {name: cells for name, cells in self.layer_cells.items() if name in preserved_names}
        self.layer_polygons = {name: polys for name, polys in self.layer_polygons.items() if name in preserved_names}
        self.layer_visible = {name: visible for name, visible in self.layer_visible.items() if name in preserved_names}
        self.prov_connections = [
            (parent, child)
            for parent, child in self.prov_connections
            if parent in preserved_names and child in preserved_names
        ]
        return {
            "removed_layers": removed_names,
            "preserved_layers": preserved_names,
            "removed_cells": sum(len(cells) for cells in removed_cells_by_layer.values()),
        }

    # Each cell may have multiple layers. For display, return all visible
    # layer cells in deterministic render order rather than collapsing to one
    # cell. This lets a high-priority hypothesis layer be drawn over a lower
    # priority ground-truth layer when they overlap.
    def get_visible_cells(self):
        visible_cells = []

        # Python sort is stable, so layers with the same priority keep their
        # insertion order. Low priority layers render first; high priority
        # layers render last and appear on top in the frontend.
        ordered_layers = sorted(
            self.layer_names,
            key=lambda layer_name: (layer_display_priority(layer_name), self.layer_names.index(layer_name)),
        )

        for layer_name in ordered_layers:
            if not self.layer_visible.get(layer_name, True):
                continue

            priority = layer_display_priority(layer_name)
            active_indices = set(self.layer_cells.get(layer_name, {}))
            for index_str, info in self.layer_cells.get(layer_name, {}).items():
                try:
                    i_str, j_str = index_str.split("_")
                except ValueError:
                    continue

                visible_cells.append(
                    {
                        "i": int(i_str),
                        "j": int(j_str),
                        "v": info["color_intensity"],
                        "t": info["text"],
                        "c": info.get("color", "red"),
                        "lad": info.get("lat_deg"),
                        "lod": info.get("lon_deg"),
                        "layer": layer_name,
                        "z": priority,
                    }
                )

            # Emit zero-intensity records for removed cells. Frontends that
            # redraw from the full snapshot will ignore this; frontends that
            # update incrementally can use it to hide stale red particle cells.
            for index_str, info in self.layer_tombstones.get(layer_name, {}).items():
                if index_str in active_indices:
                    continue
                try:
                    i_str, j_str = index_str.split("_")
                except ValueError:
                    continue
                visible_cells.append(
                    {
                        "i": int(i_str),
                        "j": int(j_str),
                        "v": 0,
                        "t": "",
                        "c": info.get("color", "red"),
                        "lad": info.get("lat_deg"),
                        "lod": info.get("lon_deg"),
                        "layer": layer_name,
                        "z": priority,
                        "remove": True,
                    }
                )

            for polygon_id, info in self.layer_polygons.get(layer_name, {}).items():
                visible_cells.append(
                    {
                        "kind": "polygon",
                        "id": polygon_id,
                        "coordinates": info.get("coordinates", []),
                        "v": info.get("color_intensity", 30),
                        "t": info.get("text", ""),
                        "c": info.get("color", "lightgreen"),
                        "fillOpacity": info.get("fill_opacity", 0.22),
                        "strokeOpacity": info.get("stroke_opacity", 0.85),
                        "weight": info.get("weight", 2),
                        "layer": layer_name,
                        "z": priority,
                        "data": info.get("data", {}),
                    }
                )

        return visible_cells


curr_grid = Grid()


# -----------------------------
# WebSocket
# -----------------------------
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    clients.append(ws)
    try:
        while True:
            await ws.receive_text()
    except:
        clients.remove(ws)


# -----------------------------
# Broadcast
# -----------------------------
async def broadcast():
    # data = [
    #     {
    #         "i": i,
    #         "j": j,
    #         "v": info["color_intensity"],
    #         "t": info["text"],
    #         "c": info.get("color", "red"),
    #         "lad": info.get("lat_deg"),
    #         "lod": info.get("lon_deg"),
    #     }
    #     for (i, j), info in active_cells.items()
    # ]
    data = curr_grid.get_visible_cells()
    # print(data)

    dead = []

    for ws in clients:
        try:
            await ws.send_json(data)
        except:
            dead.append(ws)

    for ws in dead:
        clients.remove(ws)

# -----------------------------
# Core logic
# -----------------------------
def latlon_to_index(lat, lon):
    i = int((lat - LAT_MIN) / LAT_DEG)
    j = int((lon - LON_MIN) / LON_DEG)
    return i, j





def haversine_km(lat1, lon1, lat2, lon2):
    """
    Great-circle distance between two lat/lon points.
    """

    r = 6371.0

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return r * c


def cell_center_latlon(
    i,
    j,
    lat_min,
    lon_min,
    lat_deg,
    lon_deg
):
    """
    Convert grid cell indices -> cell center lat/lon.
    """

    center_lat = lat_min + (i + 0.5) * lat_deg
    center_lon = lon_min + (j + 0.5) * lon_deg

    return center_lat, center_lon


def get_nearby_cells(
    lat: float,
    lon: float,
    radius_km: float
):
    """
    Returns nearby cells grouped by layer.

    Output:
    {
        layer_name: {
            "i_j": {
                ...cell info...,
                "distance_km": float,
                "cell_lat": float,
                "cell_lon": float,
                "i": int,
                "j": int
            }
        }
    }
    """

    layer_cells = curr_grid.get_layer_cells()

    result = {}

    for layer_name, cells in layer_cells.items():

        if not cells:
            result[layer_name] = {}
            continue

        layer_result = {}

        for key, cell_info in cells.items():

            try:
                i, j = map(int, key.split("_"))
            except:
                continue

            lat_deg = cell_info["lat_deg"]
            lon_deg = cell_info["lon_deg"]

            # These should exist globally/configured somewhere
            lat_min = LAT_MIN
            lon_min = LON_MIN

            cell_lat, cell_lon = cell_center_latlon(
                i,
                j,
                lat_min,
                lon_min,
                lat_deg,
                lon_deg
            )

            distance_km = haversine_km(
                lat,
                lon,
                cell_lat,
                cell_lon
            )

            if distance_km <= radius_km:

                new_info = deepcopy(cell_info)

                new_info["distance_km"] = distance_km
                new_info["cell_lat"] = cell_lat
                new_info["cell_lon"] = cell_lon
                new_info["i"] = i
                new_info["j"] = j

                layer_result[key] = new_info

        result[layer_name] = layer_result

    return result

# async def highlight_cell(i, j):
#     active_cells.add((i, j))
#     await broadcast()



# async def highlight_point(lat, lon, value=100, text="", color="red"):

#     # global dirty
#     i, j = latlon_to_index(lat, lon)

#     # obs = text_to_observation(text)

#     # result = grid_pf.update_cell(i, j, obs)

#     active_cells[(i, j)] = {
#         "color_intensity": value, # result["intensity"],
#         "text": text, # f"{result['type']} ({result['intensity']}%)",
#         "color": color
#     }
#     # dirty = True

async def broadcaster_loop():
    while True:
        await broadcast()
        await asyncio.sleep(0.1)

# -----------------------------
# HTTP endpoint (lat/lon input)
# -----------------------------
# @app.post("/highlight")
# async def highlight(point: LatLonPoint):
#     await highlight_point(
#         point.lat,
#         point.lon,
#         point.color_intensity,
#         point.text,
#         point.color
#     )
#     return {"status": "ok"}

# @app.post("/highlight_batch")
# async def highlight_batch(points: list[LatLonPoint]):
#     for p in points:
#         i, j = latlon_to_index(p.lat, p.lon)
#         active_cells[(i, j)] = {
#             "color_intensity": p.color_intensity,
#             "text": p.text,
#             "color": p.color
#         }
#     return {"status": "ok"}

@app.post("/highlight_batch_direct")
async def highlight_batch(req: HighlightBatchRequest):

    if not display_overlay_allowed_for_layer(req.layer_name):
        return display_overlay_disabled_response(
            req.layer_name,
            mode="display_overlay_disabled_noop",
            input_cells=len(req.data or []),
        )

    summary = curr_grid.add_batch(req)
    await broadcast()

    return {
        "status": "ok",
        "layer_name": req.layer_name,
        "display_overlays_enabled": bool(DISPLAY_OVERLAYS_ENABLED),
        "visible": curr_grid.get_layer_visibility().get(req.layer_name, True),
        **(summary or {}),
    }

@app.post("/highlight_batch_replace")
async def highlight_batch_replace(req: HighlightBatchRequest):
    """Replace an entire layer with the provided cells.

    This is useful for dynamic particle/hypothesis layers: particles that are
    pruned from the active set disappear from the map because the old layer
    contents are cleared before the new batch is inserted.
    """
    layer_name = req.layer_name

    if not display_overlay_allowed_for_layer(layer_name):
        removal_summary = curr_grid.remove_dynamic_layer_if_present(layer_name)
        return {
            **display_overlay_disabled_response(
                layer_name,
                mode="display_overlay_disabled_replace_noop",
                input_cells=len(req.data or []),
            ),
            **removal_summary,
        }

    if layer_name not in curr_grid.layer_names:
        curr_grid.layer_names.append(layer_name)
    previous_cells = dict(curr_grid.layer_cells.get(layer_name, {}))
    curr_grid.layer_cells[layer_name] = {}

    # Do not let removed cells linger in incremental frontends. Cells that are
    # re-added by curr_grid.add_batch(req) below will have their tombstones
    # discarded automatically.
    curr_grid.mark_layer_cells_removed(layer_name, previous_cells)

    if layer_name not in curr_grid.layer_visible:
        curr_grid.layer_visible[layer_name] = True if req.visible is None else bool(req.visible)
    elif req.visible is not None:
        curr_grid.layer_visible[layer_name] = bool(req.visible)

    summary = curr_grid.add_batch(req)
    await broadcast()

    return {
        "status": "ok",
        "mode": "replace",
        "layer_name": layer_name,
        "num_cells": len(curr_grid.layer_cells.get(layer_name, {})),
        "visible": curr_grid.get_layer_visibility().get(layer_name, True),
        **(summary or {}),
    }


@app.post("/grid/highlight_polygon_from_cells_replace")
async def highlight_polygon_from_cells_replace(req: HighlightPolygonFromCellsRequest):
    """Replace a polygon layer with convex hulls built from grid cells."""
    if not display_overlay_allowed_for_layer(req.layer_name):
        removal_summary = curr_grid.remove_dynamic_layer_if_present(req.layer_name)
        return {
            **display_overlay_disabled_response(
                req.layer_name,
                mode="display_overlay_disabled_polygon_noop",
                input_polygons=len(req.polygons or []),
            ),
            **removal_summary,
        }

    summary = curr_grid.add_polygons(req, replace=True)
    await broadcast()
    return {
        "status": "ok",
        "mode": "polygon_from_cells_replace",
        "layer_name": req.layer_name,
        "display_overlays_enabled": bool(DISPLAY_OVERLAYS_ENABLED),
        "num_polygons": len(curr_grid.layer_polygons.get(req.layer_name, {})),
        "visible": curr_grid.get_layer_visibility().get(req.layer_name, True),
        **(summary or {}),
    }

@app.post("/grid/clear_layer")
async def clear_layer(req: ClearLayerRequest):
    """Remove all cells in one layer without deleting the layer metadata."""
    layer_name = req.layer_name
    if layer_name not in curr_grid.layer_names:
        curr_grid.layer_names.append(layer_name)

    previous_cells = dict(curr_grid.layer_cells.get(layer_name, {}))
    curr_grid.layer_cells[layer_name] = {}
    curr_grid.layer_polygons[layer_name] = {}
    curr_grid.mark_layer_cells_removed(layer_name, previous_cells)
    if layer_name not in curr_grid.layer_visible:
        curr_grid.layer_visible[layer_name] = True if req.visible is None else bool(req.visible)
    elif req.visible is not None:
        curr_grid.layer_visible[layer_name] = bool(req.visible)

    await broadcast()
    return {
        "status": "ok",
        "layer_name": layer_name,
        "num_cells": 0,
        "visible": curr_grid.get_layer_visibility().get(layer_name, True),
    }

@app.post("/grid/clear_visualization")
async def clear_visualization(req: ClearVisualizationRequest):
    """Clear dynamic visualization overlays, usually when full_pipeline.py restarts."""
    result = curr_grid.clear_visualization(
        preserve_static_layers=req.preserve_static_layers,
        static_layer_names=req.static_layer_names,
    )
    await broadcast()
    return {"status": "ok", "display_overlays_enabled": bool(DISPLAY_OVERLAYS_ENABLED), **result}

@app.post("/add_provenance")
async def add_provenance(req: List[str]):

    parent, child = req
    curr_grid.add_prov(parent, child)

    
    return {"status": "ok"}

@app.get("/grid/get_cells")
def get_cells():
    """
    Return all stored grid cells, including hidden layers.
    """
    return curr_grid.get_layer_cells()

@app.get("/grid/get_visible_cells")
def get_visible_cells():
    """
    Return only cells from layers currently marked visible.
    This is the same policy used by the WebSocket display stream.
    """
    return curr_grid.get_visible_cells()

@app.get("/grid/layers")
def get_layers():
    return curr_grid.get_layer_metadata()

@app.post("/grid/layer_visibility")
async def set_layer_visibility(req: LayerVisibilityRequest):
    try:
        layer_info = curr_grid.set_layer_visibility(req.layer_name, req.visible)
    except ValueError as e:
        return {"status": "error", "message": str(e)}

    await broadcast()
    return {
        "status": "ok",
        "layer_name": req.layer_name,
        **layer_info,
    }

# Alias with a more imperative name.
@app.post("/grid/set_layer_visibility")
async def set_layer_visibility_alias(req: LayerVisibilityRequest):
    return await set_layer_visibility(req)

@app.get("/grid/nearby_cells")
def nearby_cells(
    lat: float,
    lon: float,
    radius_km: float
):
    return get_nearby_cells(
        lat,
        lon,
        radius_km
    )


@app.get("/grid/display_overlays")
def get_display_overlays():
    return {
        "status": "ok",
        "display_overlays_enabled": bool(DISPLAY_OVERLAYS_ENABLED),
        "static_layer_names": sorted(DEFAULT_STATIC_VISUALIZATION_LAYERS),
    }


@app.post("/grid/display_overlays")
async def set_display_overlays(req: DisplayOverlayModeRequest):
    global DISPLAY_OVERLAYS_ENABLED
    DISPLAY_OVERLAYS_ENABLED = bool(req.enabled)
    removed_dynamic_layers = []
    if not DISPLAY_OVERLAYS_ENABLED and req.clear_dynamic_layers:
        removed_dynamic_layers = curr_grid.remove_all_dynamic_layers()
    await broadcast()
    return {
        "status": "ok",
        "display_overlays_enabled": bool(DISPLAY_OVERLAYS_ENABLED),
        "removed_dynamic_layers": removed_dynamic_layers,
        "static_layer_names": sorted(DEFAULT_STATIC_VISUALIZATION_LAYERS),
    }


@app.get("/config")
def get_config():
    rows, cols = _grid_shape_for_cell_km(CELL_KM)
    return {
        **CONFIG,
        "num_rows": rows,
        "num_cols": cols,
        "lat_deg": LAT_DEG,
        "lon_deg": LON_DEG,
        "display_overlays_enabled": bool(DISPLAY_OVERLAYS_ENABLED),
        "static_layer_names": sorted(DEFAULT_STATIC_VISUALIZATION_LAYERS),
    }
        # "lat_deg": LAT_DEG,
        # "lon_deg": LON_DEG
    # }


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(broadcaster_loop())
    # asyncio.create_task(simulation_loop())


# -----------------------------
# Run server
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Run the IncidentLens grid/map-prior server.")
    parser.add_argument("--host", default=os.environ.get("GRID_SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRID_SERVER_PORT", "8000")))
    parser.add_argument(
        "--display-overlays",
        dest="display_overlays",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable/disable dynamic display overlays. Enabled by default. When disabled, "
            "static map-prior layers remain stored/queryable for inference, but dynamic "
            "visualization layers are accepted as no-ops."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.display_overlays is not None:
        DISPLAY_OVERLAYS_ENABLED = bool(args.display_overlays)
    uvicorn.run(app, host=args.host, port=args.port)
