import os
import pandas as pd
import json 
# from detection.visualization.geo_tools import get_cell_data, send_data
import requests
import math
from pathlib import Path
import gzip

import xml.etree.ElementTree as ET

### Load config
with open("./detection/config.json") as f:
    CONFIG = json.load(f)

LAT_MIN = CONFIG["lat_min"]
LON_MIN = CONFIG["lon_min"]
LAT_MAX = CONFIG["lat_max"]
LON_MAX = CONFIG["lon_max"]
CELL_KM = CONFIG["cell_km"]



def calculate_deg(cell_km=CELL_KM):

    lat_deg = cell_km / 111.0
    lat_mid = (LAT_MIN + LAT_MAX) / 2
    lon_deg = cell_km / (111.0 * math.cos(math.radians(lat_mid)))

    return lat_deg, lon_deg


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

def send_data(layer_name, cell_km, data, add_to_json=True):

    out_data = {
        "layer_name": layer_name,
        "cell_km": cell_km,
        "data": data
    }

    requests.post("http://localhost:8000/highlight_batch_direct", json=out_data)


# Get locations of air sensors
def get_air_sensors(color, cell_km, location_filepath = "extractor_modules/air/nearby_purpleair_sensors.csv"):

    """
    Open the air sensor CSV and return it as a pandas DataFrame.
    """
    try:
        df = pd.read_csv(location_filepath, header=None)
        
        data_batch = []

        for _, row in df.iterrows():
            sensor_id = int(row.iloc[0])
            lat = float(row.iloc[1])
            lon = float(row.iloc[2])

            cell_text = "air_" + str(sensor_id)

            cell_data = get_cell_data(lat, lon, cell_text, color, cell_km=cell_km)
            data_batch.append(data_batch)

        return data_batch

    except FileNotFoundError:
        print(f"CSV file not found: {location_filepath}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return pd.DataFrame()


# Get locations of cameras
def get_alertcali_sensors(color, cell_km, data_folder="pulled_data/alertcalifornia/20260401"):

    root_dir = Path(data_folder)
    data_batch = []

    for sensor_folder in root_dir.iterdir():
        if not sensor_folder.is_dir():
            continue

        sensor_name = sensor_folder.name

        # Find any .location file directly inside this sensor folder
        location_files = list(sensor_folder.glob("*.location"))

        if not location_files:
            continue

        # Just use the first one found
        location_file = location_files[0]

        try:
            line = location_file.read_text(encoding="utf-8").strip()

            lat_str, lon_str, angle_str = line.split(",")

            lat, lon = float(lat_str), float(lon_str)
            angle = float(angle_str)
            cell_text = "alertcalifornia"

            cell_data = get_cell_data(lat, lon, cell_text, color, cell_km=cell_km)
            data_batch.append(cell_data)

        except Exception as e:
            print(f"Skipping {location_file}: {e}")

    return data_batch


def get_cctv_sensors(color, cell_km, cam_location_file="extractor_modules/cctv/cctv.kml"):

    kml_filepath = Path(cam_location_file)

    tree = ET.parse(kml_filepath)
    root = tree.getroot()

    data_batch = []

    # KML files usually have a namespace, so this handles both namespaced
    # and non-namespaced KML.
    for placemark in root.findall(".//{*}Placemark"):
        name_elem = placemark.find("{*}name")
        coords_elem = placemark.find(".//{*}Point/{*}coordinates")

        if name_elem is None or coords_elem is None:
            continue

        camera_name = name_elem.text.strip() if name_elem.text else ""

        coords_text = coords_elem.text.strip()
        parts = coords_text.split(",")

        # KML coordinate order is lon,lat,alt
        lon = float(parts[0])
        lat = float(parts[1])
        alt = float(parts[2]) if len(parts) > 2 else None

        cell_text = "cctv_" + camera_name

        cell_data = get_cell_data(lat, lon, cell_text, color, cell_km=cell_km)
        data_batch.append(cell_data)
        


    return data_batch


def get_weather_sensors(color, cell_km, owm_filepath="extractor_modules/weather/owm_locations.txt"):

    txt_filepath = Path(owm_filepath)
    data_batch = []

    with txt_filepath.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]

            if len(parts) < 3:
                print(f"Skipping line {line_num}: not enough fields")
                continue

            try:
                lat = float(parts[-2])
                lon = float(parts[-1])

                name = ", ".join(parts[:-2])

                cell_text = name
                cell_data = get_cell_data(lat, lon, cell_text, color, cell_km=cell_km)
                data_batch.append(cell_data)

            except ValueError:
                print(f"Skipping line {line_num}: could not parse lat/lon: {line}")

    return data_batch


def get_traffic_sensors(color, cell_km, traffic_filepath="kg_construction/pem_7_stations.txt"):

    df = pd.read_csv(traffic_filepath, sep="\t")
    locations = df[["ID", "Name", "Latitude", "Longitude"]].copy()

    data_batch = []
    for _, row in locations.iterrows():
        sensor_id = row["ID"]
        name = row["Name"]
        lat = float(row["Latitude"])
        lon = float(row["Longitude"])

        if pd.notna(lat) and pd.notna(lon):
            cell_text = name
            cell_data = get_cell_data(lat, lon, cell_text, color, cell_km=cell_km)
            data_batch.append(cell_data)

    return data_batch


if __name__ == "__main__":

    cell_km = 0.25
    # air_data = get_air_sensors("blue", cell_km)
    # send_data("air data", cell_km, air_data )

    # alert_cam_data = get_alertcali_sensors("red", cell_km)
    # send_data("alert_california", cell_km, alert_cam_data )

    # cctv_data = get_cctv_sensors("orange", cell_km)
    # send_data("cctv", cell_km, cctv_data )

    # weather_data = get_weather_sensors("yellow", cell_km)
    # send_data("weather", cell_km, weather_data)

    # traffic_data = get_traffic_sensors("gray", cell_km)
    # send_data("traffic", cell_km, traffic_data)