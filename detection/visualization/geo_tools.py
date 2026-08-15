import os
import osmnx as ox
from collections import defaultdict
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
import numpy as np
import requests
from shapely.geometry import box, Polygon, Point
from shapely.prepared import prep
import math
import json
from io import StringIO

# For CIKR
import geopandas as gpd
import pandas as pd
from pathlib import Path
from sklearn.neighbors import BallTree
import gzip
import io
import csv
from tqdm import tqdm

# For general data
from detection.det_tools import ToolStateAgent
from detection.particle_filter.prompts import lookup_data
import asyncio


### Load config
with open("./detection/config.json") as f:
    CONFIG = json.load(f)

LAT_MIN = CONFIG["lat_min"]
LON_MIN = CONFIG["lon_min"]
LAT_MAX = CONFIG["lat_max"]
LON_MAX = CONFIG["lon_max"]
CELL_KM = CONFIG["cell_km"]

LAYER_FILE = str(Path(__file__).resolve().parents[1] / "layer_schema.json")


# -----------------------------------------------------------------------------
# Static layer storage/display switches
# -----------------------------------------------------------------------------
# Static layers can be stored in the server grid without being displayed.
#
# Optional config.json entries:
#
#   "static_layers": {
#       "population": true,
#       "elevation": true,
#       "cikr": true,
#       "roads": true
#   },
#   "map_layers": {
#       "population": false,
#       "elevation": false,
#       "cikr": false,
#       "roads": false
#   }
#
# static_layers controls which layers are computed/stored.
# map_layers controls which stored layers are visible on the map.
DEFAULT_STATIC_LAYER_SWITCHES = {
    "population": True,
    "elevation": True,
    "cikr": True,
    "roads": True,
}

DEFAULT_MAP_LAYER_SWITCHES = {
    "population": False,
    "elevation": False,
    "cikr": False,
    "roads": False,
    "weather": False,
    "region": False,
}


def get_static_layer_switches(overrides=None):
    """
    Return switches for deciding which static layers should be computed and
    stored in the server grid. These layers may still be hidden from display.

    Priority:
        1. DEFAULT_STATIC_LAYER_SWITCHES
        2. CONFIG["static_layers"] if present
        3. explicit overrides passed to this function
    """
    switches = dict(DEFAULT_STATIC_LAYER_SWITCHES)

    config_switches = CONFIG.get("static_layers", {})
    if isinstance(config_switches, dict):
        for key, value in config_switches.items():
            if key in switches:
                switches[key] = bool(value)
            else:
                print(f"WARNING: unknown static layer switch in config: {key}")

    if overrides:
        for key, value in overrides.items():
            if key in switches:
                switches[key] = bool(value)
            else:
                print(f"WARNING: unknown static layer override: {key}")

    return switches


def get_map_layer_switches(overrides=None):
    """
    Return layer switches for deciding which optional layers to send to the map.

    Priority:
        1. DEFAULT_MAP_LAYER_SWITCHES
        2. CONFIG["map_layers"] if present
        3. explicit overrides passed to this function
    """
    switches = dict(DEFAULT_MAP_LAYER_SWITCHES)

    config_switches = CONFIG.get("map_layers", {})
    if isinstance(config_switches, dict):
        for key, value in config_switches.items():
            if key in switches:
                switches[key] = bool(value)
            else:
                print(f"WARNING: unknown map layer switch in config: {key}")

    if overrides:
        for key, value in overrides.items():
            if key in switches:
                switches[key] = bool(value)
            else:
                print(f"WARNING: unknown map layer override: {key}")

    return switches


def is_layer_enabled(layer_name, switches):
    return bool(switches.get(layer_name, False))


def print_layer_switches(switches):
    enabled = [name for name, value in switches.items() if value]

    if enabled:
        print("Enabled map layers:", ", ".join(enabled))
    else:
        print("No optional map layers enabled. Nothing will be highlighted.")



# # Compute grid scaling
# LAT_DEG = CELL_KM / 111.0
# LAT_MID = (LAT_MIN + LAT_MAX) / 2
# LON_DEG = CELL_KM / (111.0 * math.cos(math.radians(LAT_MID)))


def calculate_deg(cell_km=CELL_KM):

    lat_deg = cell_km / 111.0
    lat_mid = (LAT_MIN + LAT_MAX) / 2
    lon_deg = cell_km / (111.0 * math.cos(math.radians(lat_mid)))

    return lat_deg, lon_deg


def filter_csv_fields(csvfile: str, data_fields: list[str]) -> str:
    """
    Parse CSV text and return only:
    - requested columns
    - first row

    Returns CSV-formatted string.
    """

    df = pd.read_csv(csvfile)

    # Keep only requested columns that exist
    valid_fields = [c for c in data_fields if c in df.columns]

    if not valid_fields:
        raise ValueError("No requested fields found in CSV.")

    # Select first row + requested columns
    filtered_df = df.loc[[0], valid_fields]

    # Return as CSV string
    return filtered_df.to_csv(index=False)



def to_bearing(direction_or_angle):
    if isinstance(direction_or_angle, str):
        direction_to_bearing = {
            "north": 0,
            "northeast": 45,
            "east": 90,
            "southeast": 135,
            "south": 180,
            "southwest": 225,
            "west": 270,
            "northwest": 315
        }
        return direction_to_bearing[direction_or_angle.lower()]
    
    else:
        # assume numeric angle from your SVG
        return (90 - direction_or_angle) % 360

def query_to_area(query):
    gdf = ox.geocode_to_gdf(query)
    geom = gdf.geometry.iloc[0]

    if geom.geom_type in ["Polygon", "MultiPolygon"]:
        return geom

    gdf_proj = gdf.to_crs(epsg=3857)
    geom_proj = gdf_proj.geometry.iloc[0]

    if geom.geom_type == "Point":
        buffered = geom_proj.buffer(300)
    elif geom.geom_type == "LineString":
        buffered = geom_proj.buffer(200)
    else:
        raise ValueError("Unsupported geometry")

    return gdf_proj.set_geometry([buffered]).to_crs(epsg=4326).geometry.iloc[0]


def generate_grid_from_geom(bounds, cell_km=1):
    minx, miny, maxx, maxy = bounds

    # use SAME grid definition as server
    lat_step, lon_step = calculate_deg(cell_km)

    # compute index range (aligned to global grid)
    i_min = int((miny - LAT_MIN) / lat_step)
    i_max = int((maxy - LAT_MIN) / lat_step)

    j_min = int((minx - LON_MIN) / lon_step)
    j_max = int((maxx - LON_MIN) / lon_step)

    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
            lat_min = LAT_MIN + i * lat_step
            lon_min = LON_MIN + j * lon_step
            lat_max = lat_min + lat_step
            lon_max = lon_min + lon_step

            yield (i, j, lat_min, lon_min, lat_max, lon_max)


def destination_point(lat, lon, bearing_deg, distance_km):
    R = 6371.0  # Earth radius in km

    lat1 = math.radians(lat)
    lon1 = math.radians(lon)
    bearing = math.radians(bearing_deg)

    d = distance_km / R

    lat2 = math.asin(
        math.sin(lat1)*math.cos(d) +
        math.cos(lat1)*math.sin(d)*math.cos(bearing)
    )

    lon2 = lon1 + math.atan2(
        math.sin(bearing)*math.sin(d)*math.cos(lat1),
        math.cos(d) - math.sin(lat1)*math.sin(lat2)
    )

    return math.degrees(lat2), math.degrees(lon2)

def make_cone(lat, lon, bearing, fov_deg, distance_km, cell_km=1):
    half = fov_deg / 2

    arc_length = 2 * math.pi * distance_km * (fov_deg / 360.0)

    steps = max(8, int(arc_length / cell_km))

    angles = [
        bearing - half + i * (fov_deg / steps)
        for i in range(steps + 1)
    ]

    arc_points = [
        destination_point(lat, lon, ang, distance_km)
        for ang in angles
    ]

    coords = (
        [(lon, lat)] +
        [(lon2, lat2) for lat2, lon2 in arc_points] +
        [(lon, lat)]
    )

    return Polygon(coords)

def make_circle(lat, lon, radius_km, cell_km=1):
    circumference = 2 * math.pi * radius_km

    # ensure enough resolution relative to grid size
    steps = max(12, int(circumference / cell_km))

    angles = [i * (360 / steps) for i in range(steps)]

    points = [
        destination_point(lat, lon, angle, radius_km)
        for angle in angles
    ]

    coords = [(lon2, lat2) for lat2, lon2 in points]

    return Polygon(coords)


def highlight_radius(lat, lon, radius_km, layername, text_info, cell_km=1):
    circle = make_circle(lat, lon, radius_km, cell_km=cell_km)

    batch = []

    for (i, j, lat_min, lon_min, lat_max, lon_max) in generate_grid_from_geom(circle.bounds, cell_km):

        cell_poly = box(lon_min, lat_min, lon_max, lat_max)

        if not cell_poly.intersects(circle):
            continue

        coverage = cell_poly.intersection(circle).area / cell_poly.area

        batch.append({
            "i": i,
            "j": j,
            "color_intensity": int(coverage * 100),
            "text": f"Radius {radius_km} km",
            "color": "green"
        })

    # requests.post("http://localhost:8000/highlight_batch_direct", json=batch)
    send_data(layername, cell_km, batch)


def get_cell_data(lat, lon, text, color, cell_km=0.25):

    lat_deg, lon_deg = calculate_deg(cell_km)
    i0 = int((lat - LAT_MIN) / lat_deg)
    j0 = int((lon - LON_MIN) / lon_deg)

    data = {
        "i": i0,
        "j": j0,
        "text": text,
        "color_intensity": 100,
        "color": color
    }

    return data

def highlight_cone(lat, lon, direction_or_bearing, fov, distance_km, layername, cell_km=1):
    bearing = to_bearing(direction_or_bearing)
    cone = make_cone(lat, lon, bearing, fov, distance_km, cell_km=cell_km)

    lat_deg, lon_deg = calculate_deg(cell_km)

    batch = []

    for (i, j, lat_min, lon_min, lat_max, lon_max) in generate_grid_from_geom(cone.bounds, cell_km):

        cell_poly = box(lon_min, lat_min, lon_max, lat_max)

        if not cell_poly.intersects(cone):
            continue

        coverage = cell_poly.intersection(cone).area / cell_poly.area

        batch.append({
            "i": i,
            "j": j,
            "color_intensity": int(coverage * 100),
            "text": f"FOV {bearing}",
            "color": "blue"
        })

    # requests.post("http://localhost:8000/highlight_batch_direct", json=batch)
    send_data(layername, cell_km, batch)

    # highlight origin cell using SAME grid system
    i0 = int((lat - LAT_MIN) / lat_deg)
    j0 = int((lon - LON_MIN) / lon_deg)

    data = [{
        "i": i0,
        "j": j0,
        "text": "cone origin",
        "color_intensity": 100,
        "color": "yellow"
    }]
    # requests.post("http://localhost:8000/highlight_batch_direct", json=data)

    
    send_data(layername, cell_km, data)


# def highlight_cell(lat, lon, text, intensity, color):

#     requests.post("http://localhost:8000/highlight", json={
#         "lat": lat,
#         "lon": lon,
#         "text": text,
#         "color_intensity": intensity,
#         "color": color
#     })


def highlight_region(
    query_area_name,
    layer_name,
    cell_km,
    region_data=None,
    color="orange",
    color_intensity=100,
    visible=True,
    add_to_json=True,
):
    if region_data is None:
        region_data = {}

    geo_region = query_to_area(query_area_name)

    points = []

    for (i, j, lat_min, lon_min, lat_max, lon_max) in generate_grid_from_geom(geo_region.bounds, cell_km):

        cell_poly = box(lon_min, lat_min, lon_max, lat_max)

        if not cell_poly.intersects(geo_region):
            continue

        points.append({
            "i": i,
            "j": j,
            "color_intensity": color_intensity,
            "color": color,
            "text": str(region_data),
            "data": region_data
        })
    # requests.post("http://localhost:8000/highlight_batch_direct", json=points)

    # layer_name = query_area_name + "_" + str(cell_km)
    send_data(layer_name, cell_km, points, add_to_json=add_to_json, visible=visible)

    return query_area_name


def highlight_geo(
    geom,
    layer_name,
    cell_km,
    region_data=None,
    color="orange",
    color_intensity=100,
    visible=True,
    add_to_json=True,
):
    if region_data is None:
        region_data = {}

    if geom is None or geom.is_empty:
        raise ValueError("Cannot highlight empty geometry")

    if not geom.is_valid:
        geom = geom.buffer(0)

    prepared_geom = prep(geom)

    points = []

    for (i, j, lat_min, lon_min, lat_max, lon_max) in generate_grid_from_geom(
        geom.bounds,
        cell_km
    ):
        cell_poly = box(lon_min, lat_min, lon_max, lat_max)

        if not prepared_geom.intersects(cell_poly):
            continue

        points.append({
            "i": i,
            "j": j,
            "color_intensity": color_intensity,
            "color": color,
            "text": str(layer_name),
            "data": region_data
        })

    send_data(layer_name, cell_km, points, add_to_json=add_to_json, visible=visible)
    return layer_name




def resample_population(src, lat_deg, lon_deg):
    # compute target transform (your grid)
    transform = rasterio.transform.from_origin(
        LON_MIN, LAT_MAX,
        lon_deg, lat_deg
    )

    out_shape = (
        int((LAT_MAX - LAT_MIN) / lat_deg),
        int((LON_MAX - LON_MIN) / lon_deg)
    )

    # print(out_shape)

    dst = np.empty(out_shape, dtype=np.float32)

    reproject(
        source=src.read(1),
        destination=dst,
        src_transform=src.transform,
        src_crs=src.crs,
        dst_transform=transform,
        dst_crs=src.crs,
        resampling=Resampling.average
    )

    dst /= 16

    return dst

def population_grid_with_resample(src_path, lat_deg, lon_deg):

    src = rasterio.open(src_path)
    dst = resample_population(src, lat_deg, lon_deg)

    grid = {}

    rows, cols = dst.shape

    for i in range(rows):
        for j in range(cols):
            val = dst[i, j]

            if np.isnan(val):
                continue

            grid[(i, j)] = val

    return grid



def make_json_safe(value):
    """
    Convert numpy/pandas scalar values and nested structures into JSON-safe
    Python values so layer_schema.json can be written reliably.
    """
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(v) for v in value]

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        if np.isnan(value):
            return None
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    # pandas NA / NaT / nan
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


def is_empty_schema_value(value):
    """
    Treat these values as less useful examples for layer_schema.json.
    """
    value = make_json_safe(value)
    return value is None or value == "" or value == 0 or value == 0.0 or value == [] or value == {}


def prefer_informative_value(old_value, new_value):
    """
    Keep a representative value for a schema field.
    Prefer a non-empty/non-zero value over an empty/zero value.
    """
    old_value = make_json_safe(old_value)
    new_value = make_json_safe(new_value)

    if is_empty_schema_value(old_value) and not is_empty_schema_value(new_value):
        return new_value

    return old_value


def merge_schema_dicts(existing, new):
    """
    Merge two schema/example dictionaries without dropping old fields.

    This is intentionally a union of keys. It preserves a representative
    example value for each key rather than summing counts.
    """
    if existing is None:
        existing = {}

    merged = dict(existing)

    for k, v in new.items():
        k = str(k)
        v = make_json_safe(v)

        if k not in merged:
            merged[k] = v
        else:
            merged[k] = prefer_informative_value(merged[k], v)

    return merged


def collect_schema_from_batch(batch):
    """
    Look across every grid cell in a layer batch and collect the union of
    all fields present in item['data'].

    This avoids sampling only data[0], which misses sparse CIKR/HIFLD
    sublayers that appear in other cells.
    """
    schema = {}

    for item in batch:
        if not isinstance(item, dict):
            continue

        item_data = item.get("data", {})

        if not isinstance(item_data, dict):
            continue

        schema = merge_schema_dicts(schema, item_data)

    return schema


def add_dict_to_json(json_path, key, new_dict):
    """
    Open or create a JSON file and merge a dictionary under the given key.

    Unlike the previous implementation, this preserves existing fields and
    adds any new fields seen in later batches.
    """
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    else:
        data = {}

    if not isinstance(data, dict):
        raise ValueError("JSON file must contain a dictionary at the top level.")

    existing = data.get(key, {})
    if not isinstance(existing, dict):
        existing = {}

    data[key] = merge_schema_dicts(existing, new_dict)

    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)

    return data


def send_data(layer_name, cell_km, data, add_to_json=True, visible=True):
    """
    Send a layer batch to the server.

    visible=True means the server should include this layer in the WebSocket
    display stream. visible=False means the layer is stored/queryable in the
    grid but hidden from the map until toggled on.
    """

    out_data = {
        "layer_name": layer_name,
        "cell_km": cell_km,
        "data": data,
        "visible": bool(visible),
    }

    r = requests.post("http://localhost:8000/highlight_batch_direct", json=out_data)
    r.raise_for_status()

    # Also save data to our layer file.
    # Important: collect schema from every cell in the batch instead of only
    # data[0]["data"], because sparse layers like CIKR/HIFLD may expose
    # different sublayers in different cells.
    if add_to_json:
        layer_schema = collect_schema_from_batch(data)

        if layer_schema:
            add_dict_to_json(LAYER_FILE, layer_name, layer_schema)

    return r.json()


def set_layer_visibility(layer_name, visible):
    """
    Toggle whether a stored server layer is displayed on the map.
    The data remains available through /grid/get_cells and /grid/nearby_cells.
    """
    r = requests.post(
        "http://localhost:8000/grid/layer_visibility",
        json={"layer_name": layer_name, "visible": bool(visible)},
    )
    r.raise_for_status()
    return r.json()


def show_layer(layer_name):
    return set_layer_visibility(layer_name, True)


def hide_layer(layer_name):
    return set_layer_visibility(layer_name, False)


def get_server_layers():
    r = requests.get("http://localhost:8000/grid/layers")
    r.raise_for_status()
    return r.json()

def read_geojson_maybe_gz_with_bbox(f, bbox_tuple):
    """
    Read only features intersecting bbox if possible.

    bbox_tuple should be:
        (min_lon, min_lat, max_lon, max_lat)
    """
    min_lon, min_lat, max_lon, max_lat = bbox_tuple
    region = box(min_lon, min_lat, max_lon, max_lat)

    # First try GeoPandas/GDAL bbox pushdown.
    # This is much faster when supported.
    try:
        # GDAL virtual filesystem for gzipped files
        if str(f).lower().endswith(".gz"):
            read_path = f"/vsigzip/{f}"
        else:
            read_path = f

        gdf = gpd.read_file(read_path, bbox=bbox_tuple)

    except Exception:
        # Fallback: your original behavior, then filter after loading.
        if str(f).lower().endswith(".gz"):
            with gzip.open(f, "rt", encoding="utf-8") as gz:
                gdf = gpd.read_file(io.StringIO(gz.read()))
        else:
            gdf = gpd.read_file(f)

        if gdf.empty:
            return gdf

        # Assume GeoJSON is lon/lat unless CRS says otherwise.
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs("EPSG:4326")

        gdf = gdf[
            gdf.geometry.notna()
            & gdf.geometry.intersects(region)
        ].copy()

    if gdf.empty:
        return gdf

    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    return gdf

def highlight_population(pop_src_path, layername, cell_km=CELL_KM, max_value=None, visible=True):

    lat_deg, lon_deg = calculate_deg(cell_km)
    cell_pop = population_grid_with_resample(pop_src_path, lat_deg, lon_deg)


    if max_value is None:
        max_value = max(cell_pop.values(), default=1)

    batch = []

    for (i, j), pop in cell_pop.items():
        intensity = int(100 * pop / max_value)

        batch.append({
            "i": i,
            "j": j,
            "color_intensity": intensity,
            "text": f"Pop: {int(pop)}",
            "color": "red",
            "data": {"population": int(pop)}
        })

    # layer_name = "population_"+str(cell_km)
    send_data(layername, cell_km, batch, visible=visible)

    return layername

    

def geom_to_points(geom, lat_deg):
    """
    Convert geometry into representative points aligned with grid system.
    """

    gtype = geom.geom_type

    # -------------------------
    # POINT
    # -------------------------
    if gtype == "Point":
        return [geom]

    # -------------------------
    # POLYGON / MULTIPOLYGON
    # -------------------------
    if gtype in ["Polygon", "MultiPolygon"]:
        return [geom.representative_point()]

    # -------------------------
    # LINESTRING / MULTILINESTRING (roads, rivers, etc.)
    # -------------------------
    if gtype in ["LineString", "MultiLineString"]:
        return densify_geometry(geom, lat_deg)

    # -------------------------
    # fallback
    # -------------------------
    return [geom.representative_point()]



def densify_geometry(geom, lat_deg):
    points = []

    step = lat_deg * 0.5  # derived from grid resolution

    if geom.geom_type == "LineString":
        length = geom.length
        n = max(2, int(length / step))

        for i in range(n):
            points.append(geom.interpolate(i / (n - 1), normalized=True))

    elif geom.geom_type == "MultiLineString":
        for line in geom.geoms:
            points.extend(densify_geometry(line, lat_deg))

    return points

def load_hifld_layers(file_list, lon_min, lat_min, lon_max, lat_max):
    """
    Group files by layer type prefix and load only features intersecting
    the requested bounding box.

    bbox is given as:
        lon_min, lat_min, lon_max, lat_max
    """
    layers = defaultdict(list)

    for f in file_list:
        fname = Path(f).name
        prefix = fname.split("_2025")[0]
        layers[prefix].append(f)

    bbox_tuple = (lon_min, lat_min, lon_max, lat_max)

    gdfs = {}
    print("Setting up HIFLD Layers")

    for layer_name, files in tqdm(layers.items()):
        gdf_list = []

        for f in tqdm(files):
            gdf = read_geojson_maybe_gz_with_bbox(f, bbox_tuple)

            # This is the important skip
            if not gdf.empty:
                gdf_list.append(gdf)

        if gdf_list:
            gdfs[layer_name] = pd.concat(gdf_list, ignore_index=True)

    return gdfs


def filter_files_by_manifest(manifest_csv, lon_min, lat_min, lon_max, lat_max):
    df = pd.read_csv(manifest_csv)

    overlaps = (
        (df["max_lon"] >= lon_min) &
        (df["min_lon"] <= lon_max) &
        (df["max_lat"] >= lat_min) &
        (df["min_lat"] <= lat_max)
    )

    return df.loc[overlaps, "file"].tolist()

def features_to_grid(layers_dict, cell_km):
    cell_counts = defaultdict(lambda: defaultdict(int))

    grid_bounds = box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)

    lat_deg, lon_deg = calculate_deg(cell_km)
    all_layer_names = []

    for layer_name, gdf in layers_dict.items():
        if gdf.empty:
            continue

        abbreviated_layer_name = layer_name.split("/")[-1]
        all_layer_names.append(abbreviated_layer_name)

        for geom in gdf.geometry:

            if not geom.intersects(grid_bounds):
                continue

            points = geom_to_points(geom, lat_deg)

            for pt in points:
                lat = pt.y
                lon = pt.x

                i = int((lat - LAT_MIN) / lat_deg)
                j = int((lon - LON_MIN) / lon_deg)

                if i < 0 or j < 0:
                    continue

                
                cell_counts[(i, j)][abbreviated_layer_name] += 1

    return cell_counts, all_layer_names



def features_to_grid_by_column(gdf, cell_km, layer_col="hifld_layer"):
    """
    Grid one GeoDataFrame while using a column value as the layer key.

    This is useful for regional HIFLD caches where many original HIFLD
    layers have been merged into one parquet file but the source layer name
    is preserved in `hifld_layer`.
    """
    cell_counts = defaultdict(lambda: defaultdict(int))

    grid_bounds = box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)

    lat_deg, lon_deg = calculate_deg(cell_km)

    if layer_col not in gdf.columns:
        raise ValueError(f"Missing layer column: {layer_col}")

    all_layer_names = sorted(
        str(x) for x in gdf[layer_col].dropna().unique().tolist()
    )

    for _, row in gdf.iterrows():
        geom = row.geometry

        if geom is None or geom.is_empty:
            continue

        if not geom.intersects(grid_bounds):
            continue

        source_layer_name = str(row[layer_col])

        points = geom_to_points(geom, lat_deg)

        for pt in points:
            lat = pt.y
            lon = pt.x

            i = int((lat - LAT_MIN) / lat_deg)
            j = int((lon - LON_MIN) / lon_deg)

            if i < 0 or j < 0:
                continue

            cell_counts[(i, j)][source_layer_name] += 1

    return cell_counts, all_layer_names

def sum_dicts(d1, d2):

    result = {}

    for key in set(d1) | set(d2):
        result[key] = d1.get(key, 0) + d2.get(key, 0)

    return result


def infer_hifld_layer_name(filepath):
    """
    Infer the HIFLD source layer from the filename.

    Example:
        "Hospitals_20250824_..." -> "Hospitals"
    """
    fname = Path(filepath).name
    return fname.split("_2025")[0]


def build_regional_hifld_cache(
    file_list,
    output_path,
    lon_min,
    lat_min,
    lon_max,
    lat_max,
):
    region = box(lon_min, lat_min, lon_max, lat_max)
    bbox_tuple = (lon_min, lat_min, lon_max, lat_max)

    clipped = []

    for f in tqdm(file_list):
        try:
            if str(f).lower().endswith(".gz"):
                read_path = f"/vsigzip/{f}"
            else:
                read_path = f

            gdf = gpd.read_file(read_path, bbox=bbox_tuple)

            if gdf.empty:
                continue

            if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
                gdf = gdf.to_crs("EPSG:4326")

            gdf = gdf[
                gdf.geometry.notna()
                & gdf.geometry.intersects(region)
            ].copy()

            if not gdf.empty:
                # Keep the source layer name so downstream schema generation can
                # expose all CIKR/HIFLD subtypes, while avoiding mixed-type
                # attribute columns that can break parquet writes.
                gdf["hifld_layer"] = infer_hifld_layer_name(f)
                gdf = gdf[["hifld_layer", "geometry"]].copy()
                clipped.append(gdf)

        except Exception as e:
            print(f"Failed on {f}: {e}")

    if not clipped:
        print("No matching features found.")
        return None

    out = pd.concat(clipped, ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs="EPSG:4326")

    out.to_parquet(output_path, index=False)

    print(f"Saved {len(out)} features to {output_path}")
    return out


def hifld_cache_has_source_layers(parquet_filepath, layer_col="hifld_layer"):
    """
    Return True only if an existing parquet cache contains the source-layer
    column needed to avoid collapsing all HIFLD/CIKR features into one schema key.
    """
    if not os.path.exists(parquet_filepath):
        return False

    try:
        cols = pd.read_parquet(parquet_filepath, columns=[layer_col]).columns
        return layer_col in cols
    except Exception:
        try:
            gdf = gpd.read_parquet(parquet_filepath)
            return layer_col in gdf.columns
        except Exception:
            return False


def inspect_hifld_cache(parquet_filepath, layer_col="hifld_layer", n=20):
    """
    Small debugging helper. Use this when layer_schema.json still shows only
    {"buildings": 1} or {"roads": 10}.
    """
    if not os.path.exists(parquet_filepath):
        print(f"Cache does not exist: {parquet_filepath}")
        return None

    gdf = gpd.read_parquet(parquet_filepath)
    print("columns:", list(gdf.columns))
    print("rows:", len(gdf))

    if layer_col in gdf.columns:
        print(gdf[layer_col].value_counts().head(n))
    else:
        print(
            f"WARNING: missing '{layer_col}'. This is a stale cache built by "
            "the old code, so highlight_cikr() will collapse everything under "
            "the single layer name you pass in. Rebuild the cache."
        )

    return gdf


def ensure_regional_hifld_cache(
    file_list,
    output_path,
    lon_min,
    lat_min,
    lon_max,
    lat_max,
    force_rebuild=False,
):
    """
    Build or rebuild the regional cache if it is missing or stale.

    A stale cache is one that lacks the 'hifld_layer' column. Those old caches
    contain only geometry, so downstream schema generation cannot recover the
    original CIKR sublayer names.
    """
    needs_rebuild = force_rebuild or not hifld_cache_has_source_layers(output_path)

    if needs_rebuild:
        if os.path.exists(output_path):
            print(f"Removing stale HIFLD cache: {output_path}")
            os.remove(output_path)

        return build_regional_hifld_cache(
            file_list=file_list,
            output_path=output_path,
            lon_min=lon_min,
            lat_min=lat_min,
            lon_max=lon_max,
            lat_max=lat_max,
        )

    print(f"Using existing HIFLD cache with source layers: {output_path}")
    return gpd.read_parquet(output_path)


def reset_layer_schema_entries(layer_names=None, json_path=LAYER_FILE):
    """
    Remove stale layer_schema.json entries, for example old collapsed entries:
        {"buildings": {"buildings": 1}}

    Pass layer_names=["buildings", "roads"] to reset only those, or None to
    clear the whole schema file.
    """
    if not os.path.exists(json_path):
        return {}

    with open(json_path, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            data = {}

    if layer_names is None:
        data = {}
    else:
        for name in layer_names:
            data.pop(name, None)

    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)

    return data


def highlight_cikr(
    parquet_filepath,
    cell_km,
    layername,
    color="purple",
    require_source_layers=False,
    visible=True,
):
    """
    Highlight cached HIFLD/CIKR features.

    If the parquet cache contains 'hifld_layer', counts are broken down by the
    original source layer names, e.g. Hospitals, Fire Stations, Power Plants.

    If the parquet cache does not contain 'hifld_layer', this function can only
    count everything under the single `layername` you pass in. Set
    require_source_layers=True when you expect CIKR sublayers and want a clear
    error instead of a silently collapsed schema.
    """
    gdf = gpd.read_parquet(parquet_filepath)

    if "hifld_layer" in gdf.columns:
        cell_counts, all_layer_names = features_to_grid_by_column(
            gdf,
            cell_km=cell_km,
            layer_col="hifld_layer"
        )
    else:
        msg = (
            f"Cache '{parquet_filepath}' does not contain 'hifld_layer'. "
            f"All features will be collapsed under '{layername}'. "
            "Delete/rebuild this cache with build_regional_hifld_cache() or "
            "ensure_regional_hifld_cache()."
        )
        if require_source_layers:
            raise ValueError(msg)
        print("WARNING:", msg)

        layers_gdf = {layername: gdf}
        cell_counts, all_layer_names = features_to_grid(
            layers_gdf,
            cell_km=cell_km
        )

    temp_layer_dict = {x: 0 for x in all_layer_names}
    batch = []

    totals = {
        (i, j): sum(layer_counts.values())
        for (i, j), layer_counts in cell_counts.items()
    }

    max_total = max(totals.values(), default=1)

    for (i, j), total in totals.items():
        intensity = int(100 * total / max_total)

        layer_breakdown = cell_counts[(i, j)]
        layer_total = sum_dicts(temp_layer_dict, layer_breakdown)

        batch.append({
            "i": i,
            "j": j,
            "color_intensity": intensity,
            "text": str(layer_breakdown),
            "color": color,
            "data": layer_total
        })

    send_data(layername, cell_km, batch, visible=visible)

    return layername

def summarize_grid(grid):
    out = {}

    for (i, j), vals in grid.items():
        out[(i, j)] = {
            "mean": float(np.mean(vals)),
            "max": float(np.max(vals)),
            "min": float(np.min(vals))
        }

    return out

def dem_to_grid(src_path, cell_km):

    src = rasterio.open(src_path)

    grid = defaultdict(list)

    data = src.read(1)
    transform = src.transform
    nodata = src.nodata

    rows, cols = data.shape

    lat_deg, lon_deg = calculate_deg(cell_km)

    for r in range(rows):
        for c in range(cols):

            val = data[r, c]

            if nodata is not None and val == nodata:
                continue
            if np.isnan(val):
                continue

            lon, lat = rasterio.transform.xy(transform, r, c)

            # 🔥 direct grid mapping (no N_I / N_J needed)
            i = int((lat - LAT_MIN) / lat_deg)
            j = int((lon - LON_MIN) / lon_deg)

            # optional clip to your region
            if lat < LAT_MIN or lat > LAT_MAX:
                continue
            if lon < LON_MIN or lon > LON_MAX:
                continue

            grid[(i, j)].append(val)

    grid_aggregated = summarize_grid(grid)

    return grid_aggregated

def highlight_elevation(src_path, cell_km, visible=True):

    grid = dem_to_grid(src_path, cell_km)

    batch = []

    max_elev = max(v["max"] for v in grid.values())

    for (i, j), stats in grid.items():
        intensity = int(100 * stats["max"] / max_elev)

        batch.append({
            "i": i,
            "j": j,
            "color_intensity": intensity,
            "color": "brown",
            "text": f"{stats['mean']:.0f}m",
            "data": {"elevation_meters": stats["mean"]}
        })

    # requests.post("http://localhost:8000/highlight_batch_direct", json=batch)
    send_data("elevation_meters", cell_km, batch, visible=visible)


def send_provenance_data(parent_name, child_name):
    requests.post("http://localhost:8000/add_provenance", json=[parent_name, child_name])


def read_layers_from_server():
    r = requests.get("http://localhost:8000/grid/get_cells")
    return r.json()

def get_nearby_cells(lat: float, lon: float, radius_km: float):
    r = requests.get(
        "http://localhost:8000/grid/nearby_cells",
        params={
            "lat": lat,
            "lon": lon,
            "radius_km": radius_km
        }
    )

    r.raise_for_status()

    return r.json()


# -----------------------------------------------------------------------------
# One-call static layer setup
# -----------------------------------------------------------------------------
def list_files_if_dir_exists(directory):
    """
    Return full paths for files inside a directory. If the directory is missing,
    print a warning and return an empty list instead of crashing.
    """
    if not os.path.isdir(directory):
        print(f"WARNING: directory does not exist: {directory}")
        return []

    return [
        os.path.join(directory, x)
        for x in os.listdir(directory)
        if not x.startswith(".")
    ]


def setup_static_layers(
    static_layer_switch_overrides=None,
    display_layer_switch_overrides=None,
    cell_km=0.25,
    force_rebuild=False,
    reset_schema_for_stored=False,
    population_raster_path="detection/geo_data/usa_pop_2025_CN_1km_R2025A_UA_v1.tif",
    elevation_raster_path="detection/geo_data/elevation/15arc.tiff",
    cikr_dir="detection/geo_data/HIFLD/cikr",
    cikr_cache_filepath="detection/geo_data/HIFLD/cikr_la_cache.parquet",
    roads_dir="detection/geo_data/HIFLD/roads",
    roads_cache_filepath="detection/geo_data/HIFLD/roads_la_cache.parquet",
):
    """
    Compute/store static layers in the server grid with independent display
    control.

    This intentionally ignores weather and region. It only handles:
        - population
        - elevation
        - cikr / buildings
        - roads

    Config behavior:
        CONFIG["static_layers"] controls which layers are computed/stored.
        CONFIG["map_layers"] controls which stored layers are visible.

    If CONFIG["static_layers"] is omitted, all four static layers default to
    stored. If CONFIG["map_layers"] is omitted, all four default to hidden.

    Example config.json:
        "static_layers": {
            "population": true,
            "elevation": true,
            "cikr": true,
            "roads": true
        },
        "map_layers": {
            "population": false,
            "elevation": false,
            "cikr": true,
            "roads": false
        }

    Example direct call:
        setup_static_layers(
            static_layer_switch_overrides={
                "population": True,
                "elevation": True,
                "cikr": True,
                "roads": True,
            },
            display_layer_switch_overrides={
                "population": False,
                "elevation": False,
                "cikr": False,
                "roads": False,
            },
        )

    Returns:
        dict with stored layer names and visibility information.
    """
    if not os.path.exists("detection/geo_data"):
        os.makedirs("detection/geo_data", exist_ok=True)

    store_switches = get_static_layer_switches(static_layer_switch_overrides)
    display_switches = get_map_layer_switches(display_layer_switch_overrides)

    static_layer_names = ["population", "elevation", "cikr", "roads"]
    layers_to_store = [
        name for name in static_layer_names
        if is_layer_enabled(name, store_switches)
    ]

    if layers_to_store:
        print("Static layers to store:", ", ".join(layers_to_store))
    else:
        print("No static layers selected for storage.")
        return {"stored_layers": [], "visibility": {}}

    if reset_schema_for_stored:
        schema_names_to_reset = []
        if "population" in layers_to_store:
            schema_names_to_reset.append("population")
        if "elevation" in layers_to_store:
            schema_names_to_reset.append("elevation_meters")
        if "cikr" in layers_to_store:
            schema_names_to_reset.append("buildings")
        if "roads" in layers_to_store:
            schema_names_to_reset.append("roads")

        reset_layer_schema_entries(schema_names_to_reset)

    stored_layers = []
    visibility = {}

    if "population" in layers_to_store:
        visible = is_layer_enabled("population", display_switches)
        if os.path.exists(population_raster_path):
            highlight_population(
                population_raster_path,
                layername="population",
                cell_km=cell_km,
                visible=visible,
            )
            stored_layers.append("population")
            visibility["population"] = visible
        else:
            print(f"WARNING: population raster not found: {population_raster_path}")

    if "elevation" in layers_to_store:
        visible = is_layer_enabled("elevation", display_switches)
        if os.path.exists(elevation_raster_path):
            highlight_elevation(
                elevation_raster_path,
                cell_km=cell_km,
                visible=visible,
            )
            stored_layers.append("elevation_meters")
            visibility["elevation_meters"] = visible
        else:
            print(f"WARNING: elevation raster not found: {elevation_raster_path}")

    if "cikr" in layers_to_store:
        visible = is_layer_enabled("cikr", display_switches)
        building_files = list_files_if_dir_exists(cikr_dir)

        if building_files:
            ensure_regional_hifld_cache(
                building_files,
                output_path=cikr_cache_filepath,
                lon_min=LON_MIN,
                lat_min=LAT_MIN,
                lon_max=LON_MAX,
                lat_max=LAT_MAX,
                force_rebuild=force_rebuild,
            )

            highlight_cikr(
                cikr_cache_filepath,
                cell_km=cell_km,
                layername="buildings",
                require_source_layers=True,
                visible=visible,
            )
            stored_layers.append("buildings")
            visibility["buildings"] = visible
        else:
            print(f"WARNING: no CIKR files found in: {cikr_dir}")

    if "roads" in layers_to_store:
        visible = is_layer_enabled("roads", display_switches)
        road_files = list_files_if_dir_exists(roads_dir)

        if road_files:
            ensure_regional_hifld_cache(
                road_files,
                output_path=roads_cache_filepath,
                lon_min=LON_MIN,
                lat_min=LAT_MIN,
                lon_max=LON_MAX,
                lat_max=LAT_MAX,
                force_rebuild=force_rebuild,
            )

            highlight_cikr(
                roads_cache_filepath,
                cell_km=cell_km,
                layername="roads",
                require_source_layers=True,
                visible=visible,
            )
            stored_layers.append("roads")
            visibility["roads"] = visible
        else:
            print(f"WARNING: no road files found in: {roads_dir}")

    print("Stored static layers:", stored_layers)
    print("Visible static layers:", [name for name, is_visible in visibility.items() if is_visible])

    return {
        "stored_layers": stored_layers,
        "visibility": visibility,
    }


def setup_enabled_static_layers(
    layer_switch_overrides=None,
    cell_km=0.25,
    force_rebuild=False,
    reset_schema_for_enabled=False,
    **kwargs,
):
    """
    Backward-compatible wrapper.

    Historically, `map_layers` meant "compute and display". The new behavior is
    split: static_layers controls storage, map_layers controls visibility. This
    wrapper treats layer_switch_overrides as both storage and display switches.
    Prefer setup_static_layers() for new code.
    """
    if layer_switch_overrides is None:
        layer_switch_overrides = get_map_layer_switches()

    return setup_static_layers(
        static_layer_switch_overrides=layer_switch_overrides,
        display_layer_switch_overrides=layer_switch_overrides,
        cell_km=cell_km,
        force_rebuild=force_rebuild,
        reset_schema_for_stored=reset_schema_for_enabled,
        **kwargs,
    )


if __name__ == "__main__":
    # Single entrypoint for static layers. It stores layers based on
    # CONFIG["static_layers"] and displays them based on CONFIG["map_layers"].
    # Weather and region are ignored by design.
    setup_static_layers()
