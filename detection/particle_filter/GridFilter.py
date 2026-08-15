# grid_filter.py
import os
import json
import numpy as np
from collections import Counter
import math
import random
import time

from detection.particle_filter.particle_filter import SimpleParticleFilter
from detection.det_tools import ToolStateAgent
from detection.visualization.geo_tools import send_data, read_layers_from_server

# Spatial functions
from detection.particle_filter.spatial.spatial_manager import SpatialModelManager, create_spatial_manager


#####
# Initialize global stuff
#####
with open("./detection/config.json") as f:
    CONFIG = json.load(f)

    LAT_MIN = CONFIG["lat_min"]
    LON_MIN = CONFIG["lon_min"]
    LAT_MAX = CONFIG["lat_max"]
    LON_MAX = CONFIG["lon_max"]
    CELL_KM = CONFIG["cell_km"]

    # Compute grid scaling
    LAT_DEG = CELL_KM / 111.0
    LAT_MID = (LAT_MIN + LAT_MAX) / 2
    LON_DEG = CELL_KM / (111.0 * math.cos(math.radians(LAT_MID)))


def grid_shape():
    n_i = int((LAT_MAX - LAT_MIN) / LAT_DEG)
    n_j = int((LON_MAX - LON_MIN) / LON_DEG)
    return (n_i, n_j)

def latlon_to_index(lat, lon, cell_km=CELL_KM):

    lat_deg = cell_km / 111.0
    lat_mid = (LAT_MIN + LAT_MAX) / 2
    lon_deg = cell_km / (111.0 * math.cos(math.radians(lat_mid)))


    i = int((lat - LAT_MIN) / lat_deg)
    j = int((lon - LON_MIN) / lon_deg)
    return i, j


def normalize_transition_likelihoods(emergency_type, out_dir="detection/particle_filter/transitions"):

    transition_filepath = os.path.join(out_dir, emergency_type+".json")
    with open(transition_filepath, "r") as f:
        transition_data = json.load(f)

    filtered = {k: v for k, v in transition_data.items() if k != emergency_type}
    total = sum(filtered.values())

    if total == 0:
        raise ValueError("Sum of likelihoods is zero; cannot normalize.")

    return {k: v / total for k, v in filtered.items()}


def get_transitions(out_dir="detection/particle_filter/transitions"):
    # Get all transition files and organize them into a dict
    transition_type_files = os.listdir(out_dir)
    transition_dict = {} # emergency_type : transition probabilities
    for t_file in transition_type_files:
        emergency_type = t_file.split(".json")[0]
        normalized_values = normalize_transition_likelihoods(emergency_type)
    
        transition_dict[emergency_type] = normalized_values
    return transition_dict


def get_params(param_type, out_dir="detection/particle_filter/parameters"):

    param_filepath = os.path.join(out_dir, param_type+".json")
    with open(param_filepath, "r") as f:
        param_data = json.load(f)
    
    return param_data

def iter_grid_indices(grid_shape):
    n_i, n_j = grid_shape
    for i in range(n_i):
        for j in range(n_j):
            yield i, j

class GridParticleFilter:
    def __init__(self, grid_shape, initialize_time, num_particles=100):
        self.num_particles = num_particles

        # Initialize the tool state agent
        agent = ToolStateAgent()

        # Initialize the spatial model manager
        self.spatial_manager = create_spatial_manager()
    

        # Get important info
        # Get transitions
        self.transitions = get_transitions()

        # Get decay rates
        self.decay_rates = get_params("decay")

        # Get spatial data
        # self.spatial_strengths = get_params("spatial")

        # obtain the number of cells in (row, cols)
        self.grid_shape = grid_shape

        # Initialize particle filters for each grid cell
        self.grid = {}
        for i,j in iter_grid_indices(self.grid_shape):
            self.grid[(i,j)] = SimpleParticleFilter(agent, 
                                                    self.transitions,
                                                    self.decay_rates,
                                                    self.spatial_manager,
                                                    initialize_time,
                                                    self.num_particles, CONFIG)
    

    # update for simplefilter (observation, obs_type, grid, cell_coords, curr_time)
    def add_observation(self, observation, obs_type, lat, lon, curr_time, cell_km=CELL_KM):
        
        # Get grid index
        i,j = latlon_to_index(lat, lon)
        # Update particle filter
        self.grid[(i,j)].update(observation, obs_type, self, (i,j), curr_time)

        # Update visualization
        self.update_visualization((i,j), lat, lon, curr_time, cell_km)

    # Update for visualization software
    def update_visualization(self, cell_key, lat, lon, curr_time, cell_km):

        # Get cell particle filter info
        top_particles, summed_weights = self.grid[cell_key].top_particles()

        text = str(top_particles)
        intensity = int(summed_weights*100)

        layer_name = "particle filter"
        data = [
            {
                "i": cell_key[0],
                "j": cell_key[1],
                "color_intensity": intensity,
                "text": text,
                "color": "yellow",
            }
        ]

        send_data(layer_name, cell_km, data)




def test_observation(grid_pf, time_offset):

    data = "A devastating wildfire has ignited in Culver City,Los Angeles,resulting in the destruction of several buildings. The wildfire broke out on the afternoon of May 20,2025 amid warm,dry conditions which had been persistent throughout the month,making the area more vulnerable to such incidents. Firefighters are on the scene battling the blaze and residents in the nearby counties are being advised to evacuate to prevent any loss of life. Throughout California,the spring of 2025 has been warmer and drier than normal. Consequently,fire activity has been trending above normal,with Los Angeles county being significantly affected. Official sources indicate that further details about the incident,including the number of acres burnt and the containment efforts, will be released in the coming hours."

    grid_pf.add_observation(data, "text", 34.102, -118.287, time.time()+time_offset, cell_km=CELL_KM)

if __name__ == "__main__":

    # Initialize particle filter
    grid_pf = GridParticleFilter(grid_shape(), time.time(), num_particles=100)

    # Add some data
    # grid_pf.add_observation(
    #     "simulator/test/g1.png",
    #     "image",
    #     34.102, -118.287,
    #     time.time()+100
    # )

    offset = 1000
    while True:
        test_observation(grid_pf, offset)
        offset += 1000
        input("next iteration...")


    print("done")

        


