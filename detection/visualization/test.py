# example usage inside your system
import requests
import time
import os
import math
import json

from detection.visualization.server import latlon_to_index
from detection.det_tools import ToolStateAgent, clip_emergency_similarity

def move_latlon(lat, lon, direction, distance_m=1000):
    bearings = {
        "north": 0,
        "northeast": 45,
        "east": 90,
        "southeast": 135,
        "south": 180,
        "southwest": 225,
        "west": 270,
        "northwest": 315
    }
    
    R = 6371000  # Earth radius (m)
    theta = math.radians(bearings[direction.lower()])
    
    phi1 = math.radians(lat)
    lambda1 = math.radians(lon)
    
    d_by_R = distance_m / R
    
    phi2 = math.asin(
        math.sin(phi1) * math.cos(d_by_R) +
        math.cos(phi1) * math.sin(d_by_R) * math.cos(theta)
    )
    
    lambda2 = lambda1 + math.atan2(
        math.sin(theta) * math.sin(d_by_R) * math.cos(phi1),
        math.cos(d_by_R) - math.sin(phi1) * math.sin(phi2)
    )
    
    return math.degrees(phi2), math.degrees(lambda2)

def parse_img(filepath):

    # Location data
    location = filepath.split("(")[1].split(")")[0]
    lat,lon = location.split("_")[:2]
    lat = float(lat)
    lon = float(lon)

    # Step
    step = int(filepath.split("_")[-2])

    # Direction, if present
    if "Facing" in filepath:
        direction = filepath.split("Facing")[1].split("_")[0]
        lat,lon = move_latlon(lat, lon, direction.strip().lower(), distance_m=1000)

    if "_input" in filepath:
        return None
    

    return lat, lon, step
    
def parse_text(filepath):

    with open(filepath, "r") as f:
        text = f.read()

    return text


def parse_gt(simulated_data_dir, filepath):

    with open(os.path.join(simulated_data_dir, filepath), "r") as f:
        data = json.load(f)
    
    loc_info = [] # (location name, lat, lon)
    location_data = data["locations"]
    for loc_name in location_data.keys():
        lat, lon = location_data[loc_name]
        loc_info.append((lat, lon, loc_name))

    step = int(filepath.split("_")[1].split(".json")[0])
    
    return loc_info, step
    


def direct_map_insert(tool_agent, session_data, data_dir):
    
    lat,lon = session_data[1:3]
    data_type = session_data[0]

    # grid_i, grid_j = latlon_to_index(lat, lon)
    # filepath = "simulator/generated/" + session_data[3]
    filepath = os.path.join(data_dir, session_data[3])

    out_text = clip_emergency_similarity(tool_agent, filepath, "image")
    intensity = 100

    requests.post("http://localhost:8000/highlight", json={
        "lat": lat,
        "lon": lon,
        "text": out_text,
        "color_intensity": intensity,
        "color": "orange"
    })

def insert_gt(tool_agent, session_data):

    gt_data = session_data[1]
    # Iterate through each location and add it
    for loc_tup in gt_data:

        lat,lon = loc_tup[0], loc_tup[1]
        loc_name = loc_tup[2]

        requests.post("http://localhost:8000/highlight", json={
        "lat": lat,
        "lon": lon,
        "text": loc_name,
        "color_intensity": 100,
        "color": "blue"
    })



if __name__ == "__main__":

    # Open the generation directory
    simulated_data_dir = "simulator/generated/test1"
    simulated_data_files = os.listdir(simulated_data_dir)

    sessions = {}
    tool_agent = ToolStateAgent()

    # Iterate through each file and organize into steps
    for filepath in simulated_data_files:

        data_to_insert = []
        curr_step = -1

        if ".png" in filepath:
            img_data = parse_img(filepath)
            if img_data:
                lat, lon, step = img_data
                curr_step = step
                data_to_insert = ("image", lat, lon, filepath)
                
        
        if ".json" in filepath and "gt" in filepath:
            gt_loc_list, step = parse_gt(simulated_data_dir, filepath)
            curr_step = step
            data_to_insert = ("gt", gt_loc_list)

        # Add session info
        if curr_step > 0:
            if curr_step not in sessions:
                sessions[curr_step] = [data_to_insert]
            else:
                sessions[curr_step].append(data_to_insert)


    
    # Iterate through each session
    session_nums = sorted(list(sessions.keys()))
    for i in session_nums:
        
        # Go through every data and add it to the map
        for data in sessions[i]:
        
            if data[0] == "image":
                direct_map_insert(tool_agent, data, simulated_data_dir)
            elif data[0] == "gt":
                # Add ground truth
                insert_gt(tool_agent, data)


        input() # Pause before continuing




