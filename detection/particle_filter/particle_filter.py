# particle_filter.py
import os
import json
import numpy as np
from collections import Counter, defaultdict
import math
import random

from detection.det_tools import ToolStateAgent, measurement_model
from detection.particle_filter.prompts import get_transitions

# This is a particle filter which operates at the level of a grid cell
# The motion model is made up of:
# - temporal consistency (within cell transition model)
# - neighbor influence (cross cell impact)
# - human designed priors based on knowledge (e.g. marathon in this grid)
# state is just incident type
# Temporal consistency measured using hazard style decay, though this approximation is doing a lot of lifting since it implicitly encodes things like emergency response, weather context, environment

# Spatial influence based on weighted count of neighbors and also inherent spreadability of the incident (e.g. wildfire likely to spread, shooting is not spread), with neighbors having distance weighting (purely based on distance).

# Knowledge injection represented as a combination of a C(i, t) where t is time and i is the incident type and overall measures likelihood of incident occurring given the knowledge.


# def normalize_transition_likelihoods(emergency_type, out_dir="detection/particle_filter/transitions"):

#     transition_filepath = os.path.join(out_dir, emergency_type+".json")
#     with open(transition_filepath, "r") as f:
#         transition_data = json.load(f)

#     filtered = {k: v for k, v in transition_data.items() if k != emergency_type}
#     total = sum(filtered.values())

#     if total == 0:
#         raise ValueError("Sum of likelihoods is zero; cannot normalize.")

#     return {k: v / total for k, v in filtered.items()}


# def get_transitions(out_dir="detection/particle_filter/transitions"):
#     # Get all transition files and organize them into a dict
#     transition_type_files = os.listdir(out_dir)
#     transition_dict = {} # emergency_type : transition probabilities
#     for t_file in transition_type_files:
#         emergency_type = t_file.split(".json")[0]
#         normalized_values = normalize_transition_likelihoods(emergency_type)
    
#         transition_dict[emergency_type] = normalized_values
#     return transition_dict


# def get_params(param_type, out_dir="detection/particle_filter/parameters"):

#     param_filepath = os.path.join(out_dir, param_type+".json")
#     with open(param_filepath, "r") as f:
#         param_data = json.load(f)
    
#     return param_data


class SimpleParticleFilter:
    def __init__(self, detection_agent, transitions, decay_rates, spatial_manager, initialize_time, num_particles=100, CONFIG=None):
        self.num_particles = num_particles
        self.particles = self.initialize_particles() # List of (particle state/type, weight)
        
        # Get event types
        self.agent = detection_agent
        self.emergency_types = self.agent.emergency_types

        # Get transitions
        self.transitions = transitions # get_transitions()

        # Get decay rates
        self.decay_rates = decay_rates# get_params("decay")

        # Get spatial data
        self.spatial_manager = spatial_manager # get_params("spatial")

        # Injected bias
        self.bias_model = {s:1.0 for s in self.emergency_types}

        # Time parameter for last update
        self.last_updated = initialize_time

        self.LAT_MIN = CONFIG["lat_min"]
        self.LON_MIN = CONFIG["lon_min"]
        self.LAT_MAX = CONFIG["lat_max"]
        self.LON_MAX = CONFIG["lon_max"]
        self.CELL_KM = CONFIG["cell_km"]

        # Compute grid scaling
        self.LAT_DEG = self.CELL_KM / 111.0
        self.LAT_MID = (self.LAT_MIN + self.LAT_MAX) / 2
        self.LON_DEG = self.CELL_KM / (111.0 * math.cos(math.radians(self.LAT_MID)))


    def initialize_particles(self, frac_no_event=0.8):
        num_particles = self.num_particles

        num_no_event = int(frac_no_event * num_particles)
        particles = [["no event", 1/self.num_particles] for _ in range(num_no_event)]

        remaining_events = num_particles - num_no_event
        # Add diversity
        particles.extend([["wildfire", 1/self.num_particles] for _ in range(remaining_events)])

        return particles

        

    # Each model operates on a single particle
    def temporal_consistency_model(self, curr_time, prev_state):
        # We'll use a hazard style decay
        # Note - no event should not have a decay rate, but not really sure how to implement it yet

        time_diff = (curr_time - self.last_updated) / 3600 # Hours

        # Calculate likelihood of staying vs leaving using decay rate
        decay_rate = self.decay_rates[prev_state]
        stay_probability = math.exp(-decay_rate * time_diff)
        leave_probability = 1.0 - stay_probability

        probs = {}  # probability distribution of events occurring
        probs[prev_state] = stay_probability

        # If we've never used this state for transition, prompt LLM
        #  and update the transitions
        if prev_state not in self.transitions:
            print(str(prev_state) + " not in transitions, updating via LLM")
            data_dict = get_transitions(self.agent.llm, self.emergency_types, prev_state)

            self.transitions[prev_state] = data_dict
            print("Updating transitions for " + str(prev_state))



        # Normalizing factor
        total = sum(self.transitions[prev_state].get(s,0.0) for s in self.emergency_types if s != prev_state)

        for s in self.emergency_types: # Iterate through all states to get probabilities
            if s != prev_state:
                if total > 0:
                    probs[s] = leave_probability * (
                        self.transitions[prev_state].get(s, 0.0) / total
                    )
                else:
                    probs[s] = leave_probability / (len(self.emergency_types) - 1)
        
        return probs


    def index_to_latlon(self, i: int, j: int) -> tuple[float, float]:
        """
        Convert grid index (i, j) to the center lat/lon of that cell.
        """
        lat = self.LAT_MIN + (i + 0.5) * self.LAT_DEG
        lon = self.LON_MIN + (j + 0.5) * self.LON_DEG
        return lat, lon

    # Grid is the GridFilter object
    def spatial_model(self, grid, cell_coords):

        i,j = cell_coords


        lat, lon = self.index_to_latlon(i, j)

        probs = {}
        for s in self.emergency_types:
            print("Spatial model for event type " + str(s) + " at location " + str((lat, lon)))
            # This will create the event model if it doesn't exist
            self.spatial_manager.create_event_model(s)

            
            result = self.spatial_manager.run_event_model_at_location(
                event_type=s,
                lat=lat,
                lon=lon,
                radius_km=self.CELL_KM * 2.0,
                top_k=20,
            )

            print("For event type " + str(s) + ", got spatial model result: " + str(result))

            for item in result["scores"]:
                ni = item["i"]
                nj = item["j"]
                spatial_score = item["score"]
        

        # create_event_model()
        #  Don't forget to add the source strength

        # i, j = cell_coords
        # rows, cols = grid.grid_shape
        # # Iterate through nearby cells (only the up,down,left,right cells)
        # directions = [(-1,0), (1,0), (0,-1), (0,1)]

        # neighbor_counts = {s: 0.0 for s in self.emergency_types} # dict of emergency type : total strength across neighbors

        # # Iterate across neighbors and add up emergency counts/strength
        # for di, dj in directions:
        #     ni, nj = i + di, j + dj

        #     if 0 <= ni < rows and 0 <= nj < cols:
        #         neighbor = grid.grid[(ni,nj)]

        #         # Iterate through neighbor's particle probabilities
        #         # This is {event_type : frac_of_all_particles}
        #         state_probs = neighbor.get_state_probs()
        #         for s in state_probs.keys():
        #             neighbor_counts[s] += state_probs[s]
        
        # scores = {}
        # for s in self.emergency_types:
        #     scores[s] = math.exp(self.spatial_strengths.get(s,0.0) * neighbor_counts[s])

        # Might use a different weighting depending on spatial characteristics
        
        return scores
        
    def get_state_probs(self):

        # Iterate through all particles and count them up
        counts = {}
        for part in self.particles:
            particle_state = part[0]
            if particle_state in counts:
                counts[particle_state] += 1
            else:
                counts[particle_state] = 1
        
        # Normalize
        normalized_counts = {s: counts[s] / self.num_particles for s in counts.keys()}

        return normalized_counts

    def inject_bias(self, bias_model):
        self.bias_model = bias_model
    
    def reset_bias(self):
        self.bias_model = {s:1.0 for s in self.emergency_types}


    def sample_state(self, prob_dict):
        r = random.random()
        cumulative = 0.0

        for s, p in prob_dict.items():
            cumulative += p
            if r <= cumulative:
                return s

        return s  # fallback


    def motion_model_for_particle(self, prev_state, grid, cell_coords, curr_time):
        
        temporal_probs = self.temporal_consistency_model(curr_time, prev_state)
        spatial_probs = self.spatial_model(grid, cell_coords)
        contextual_probs = self.bias_model

        combined = {}
        for s in self.emergency_types:
            combined[s] = (
                temporal_probs.get(s, 0.0)
                * spatial_probs.get(s, 0.0)
                * contextual_probs.get(s, 0.0)
            )
        
        total = sum(combined.values())
        combined = {s: v / total for s, v in combined.items()}

        return self.sample_state(combined)

    # Resample particles with replacement
    def resample(self, particles):
        weights = [p[1] for p in particles]

        cumulative = []
        s = 0.0
        for w in weights:
            s += w
            cumulative.append(s)

        new_particles = []

        for _ in range(self.num_particles):
            r = random.random()
            for i, c in enumerate(cumulative):
                if r <= c:
                    new_particles.append([
                        particles[i][0], 1.0 / self.num_particles
                    ])
                    break

        return new_particles


    def update(self, observation, obs_type, grid, cell_coords, curr_time):
        
        # Update motion model for each particle
        for p in self.particles:
            p[0] = self.motion_model_for_particle(p[0], grid, cell_coords, curr_time)
        
        # Get weight for each particle
        for p in self.particles:
            p[1] = measurement_model(self.agent, observation, obs_type)[p[0]]

        # normalize
        total_weight = sum(p[1] for p in self.particles)
        if total_weight == 0:
            for p in self.particles:
                p[1] = 1.0 / self.num_particles
        else:
            for p in self.particles:
                p[1] /= total_weight
        
        # Resample particles
        self.particles = self.resample(self.particles)

    
    def top_particles(self, top_k=3):

        # Get the top k counts of cells
        agg_counts = defaultdict(float)
        for em_type, prob in self.particles:
            agg_counts[em_type] += prob

        top_k = sorted(agg_counts.items(), key=lambda x: x[1], reverse=True)[:top_k]
        # print(top_k)

        summed_weights = top_k[0][1]

        return top_k, summed_weights



def test_case1():
    # Make up some test case
    pass


if __name__ == "__main__":

    test = SimpleParticleFilter()

    # Test particle filter for single grid point
    test_case1()
    