import os

from utilities.util import get_config

import json
from fastmcp import FastMCP
from typing import Tuple, List, Literal
from pydantic import BaseModel
import uuid
import math

# For population estimates:
import rasterio
import numpy as np
from math import radians, sin, cos, sqrt, atan2

# For CIKR stuff
import geopandas as gpd
import pandas as pd
from pathlib import Path
from sklearn.neighbors import BallTree
from collections import defaultdict
import gzip
import io
import csv


# CLIP and embedding stuff
import clip
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

# LLM stuff
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from openai import OpenAI

# Agent stuff
# For agentic stuff
from langchain.agents import create_agent
from langchain_community.tools import Tool, DuckDuckGoSearchRun, DuckDuckGoSearchResults
from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
import requests
from bs4 import BeautifulSoup
from typing import get_type_hints
import ast

mcp = FastMCP(name="Incident Detection Tools")
SCRIPT_DIR = Path(__file__).resolve().parent

EARTH_RADIUS_KM = 6371
DRIVE_API = "https://www.googleapis.com/drive/v3/files"
trees = None
raster_path = "detection/usa_pop_2025_CN_1km_R2025A_UA_v1.tif"

def tool_check(tools):

    for t in tools:
        func = getattr(t, "func", None)
        if not func:
            continue
        try:
            get_type_hints(func, include_extras=True)
        except Exception as e:
            print(f"\n❌ Tool failed type-hint eval: {t.name}")
            print("Function:", func)
            print("Error:", repr(e))

@tool
def read_webpage(url):
    """Reads content of a webpage given a url
    
    Args:
        url: the url of the website to read from
    
    """
    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    r = requests.get(url, headers=headers, timeout=10)
    soup = BeautifulSoup(r.text, "html.parser")

    # remove scripts/styles
    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    return text[:5000]

class ToolStateAgent:
    _instance = None

    def __init__(self):
        self.config = get_config()
        self.neo4j_config = self.config["neo4j_config"]
        uri = self.neo4j_config["uri"]
        username = self.neo4j_config["username"]
        password = self.neo4j_config["password"]

        ToolStateAgent._instance = self

        ### Load CLIP model and preprocessor
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)

        # Get emergency terms 
        print("Getting text embeddings for emergency types...")
        emergency_file = SCRIPT_DIR / "filtered_incidents.txt"
        self.emergency_types = []
        with open(emergency_file, "r") as f:
            self.emergency_types = [line.strip() for line in f if line.strip()]

        # Get CLIP embeddings for emergency types
        text_tokens = clip.tokenize(self.emergency_types).to(self.device)
        with torch.no_grad():
            self.clip_emergency_embeddings = self.clip_model.encode_text(text_tokens)

        # Get sentence embedding model
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=self.device)
        
        # Get sentence embeddings for emergency types
        self.sentence_embeddings = self.sentence_model.encode(self.emergency_types, normalize_embeddings=True)

        # Add LLM client
        openai = self.config["openai"]
        openai_api_key = openai["api"]
        # langsmith_api_key = self.config["langsmith"]["api"]

        # Set up langsmith
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        # os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
        os.environ["OPENAI_API_KEY"] = openai_api_key

        self.llm = ChatOpenAI(model="gpt-4", temperature=0)

        # Set up agent

        # search_tool = DuckDuckGoSearchRun()
        search_tool = search_tool = DuckDuckGoSearchResults(
            name="duckduckgo_search",
            max_results=5
        )

        # tools = [read_webpage]
        tools = [search_tool, read_webpage]
        tool_check(tools)

        # openai_client = OpenAI(api_key=api_key)
        self.lookup_agent = create_agent(
            "openai:gpt-4",        # the model
            tools
        )

    @classmethod
    def get_driver(cls):
        return cls._instance.driver
    
    @classmethod
    def get_img_edit_server(cls):
        return cls._instance.img_edit_server




def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2 * EARTH_RADIUS_KM * atan2(sqrt(a), sqrt(1-a))

@mcp.tool(
    name="population_within_radius",           # Custom tool name for the LLM
    description="Returns the estimated population for an area given by a location and radius in KM" # Custom description
)
def population_within_radius(lat: float, lon: float, radius_km: int):

    global raster_path

    with rasterio.open(raster_path) as src:

        # Rough degree radius
        deg_radius = radius_km / 111.0

        # Bounding box
        min_lat = lat - deg_radius
        max_lat = lat + deg_radius
        min_lon = lon - deg_radius
        max_lon = lon + deg_radius

        # Convert bbox to raster window
        row_min, col_min = src.index(min_lon, max_lat)
        row_max, col_max = src.index(max_lon, min_lat)

        window = rasterio.windows.Window.from_slices(
            (row_min, row_max+1),
            (col_min, col_max+1)
        )

        data = src.read(1, window=window)
        transform = src.window_transform(window)

        nodata = src.nodata

        total_pop = 0

        for r in range(data.shape[0]):
            for c in range(data.shape[1]):

                val = data[r, c]

                if nodata is not None and val == nodata:
                    continue

                if np.isnan(val):
                    continue

                lon_pix, lat_pix = rasterio.transform.xy(transform, r, c)

                if haversine(lat, lon, lat_pix, lon_pix) <= radius_km:
                    total_pop += val

        return total_pop


# Tool for estimating CIKR in an area (point and radius)
def load_hifld_layers(file_list):
    """
    Group files by layer type prefix and load all chunks for each layer.
    Handles .geojson.gz by decompressing first.
    """
    layers = defaultdict(list)

    # Group files by layer prefix (everything before _2025...)
    for f in file_list:
        fname = f.split("\\")[-1]  # get filename
        prefix = fname.split("_2025")[0]  # layer name
        layers[prefix].append(f)

    # Load each layer
    gdfs = {}
    for layer_name, files in layers.items():
        print("Setting up layer " + layer_name)
        gdf_list = []
        for f in files:
            if f.lower().endswith(".gz"):
                # Decompress gzipped GeoJSON into memory
                with gzip.open(f, "rt", encoding="utf-8") as gz:
                    gdf_list.append(gpd.read_file(io.StringIO(gz.read())))
            else:
                gdf_list.append(gpd.read_file(f))
        if gdf_list:
            gdf = pd.concat(gdf_list, ignore_index=True)
            gdfs[layer_name] = gdf
    return gdfs

def prepare_balltrees(layers_dict):
    """
    For each GeoDataFrame, create a BallTree for fast radius queries.
    Works for Point, Polygon, or MultiPolygon geometries by using centroids.
    """
    global trees
    for layer_name, gdf in layers_dict.items():
        if gdf.empty:
            continue
        # Use centroid if geometry is not a Point
        centroids = gdf.geometry.centroid
        coords = np.array([[pt.y, pt.x] for pt in centroids])
        tree = BallTree(np.radians(coords), metric='haversine')
        trees[layer_name] = (tree, coords)
    return trees

@mcp.tool(
    name="count_cikr",           # Custom tool name for the LLM
    description="Returns a dictionary which counts different types of critical infrastructure for a given location and radius in KM" # Custom description
)
def count_cikr(lat: float, lon: float, radius_km: int):
    """
    Count number of points within radius_km for each layer
    """

    global trees

    counts = {}
    radius_rad = radius_km / EARTH_RADIUS_KM
    query_point = np.radians([[lat, lon]])
    for layer_name, (tree, coords) in trees.items():
        indices = tree.query_radius(query_point, r=radius_rad)[0]
        counts[layer_name] = len(indices)
    return counts


# Tool for estimating time duration of the event so far...likely part of the ISM



def get_all_similarities(agent, similarity_scores):
    result = {}
    for i, score in enumerate(similarity_scores):
        result[agent.emergency_types[i]] = score.item()

    return result

# This is softmax style
def normalize_similarity_scores(scores_dict, temperature=1.0):
    # apply temperature + exponentiate (softmax)
    exp_scores = {
        k: math.exp(v / temperature)
        for k, v in scores_dict.items()
    }
    
    total = sum(exp_scores.values())
    
    return {
        k: v / total
        for k, v in exp_scores.items()
    }
    

# Tool for getting clip similarity
# Depending on the type, data is treated as either an image path or text string
def img_emergency_similarity(agent, data: str, type="image"):

    # if type == "image":
    image = agent.clip_preprocess(Image.open(data)).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        embedding =  agent.clip_model.encode_image(image)
    # elif type == "text":
    #     text_tokens = clip.tokenize(data).to(agent.device)
    #     with torch.no_grad():
    #         embedding = agent.clip_model.encode_text(text_tokens)

    similarity = (embedding @ agent.clip_emergency_embeddings.T).squeeze(0)

    return get_all_similarities(agent, similarity)

    


# Tool for getting sentence embedding similiarity
def sentence_emergency_similarity(agent, data: str):

    embedding = agent.sentence_model.encode([data], normalize_embeddings=True)

    similarity = embedding @ agent.sentence_embeddings.T

    return get_all_similarities(agent, torch.tensor(similarity[0]))

def parse_ts_similiarity(agent, output_str, output_tags):

    output_start, output_end = output_tags
    # Get relevant output
    to_parse = output_str.split(output_start)[1].split(output_end)[0]

    data_dict = ast.literal_eval(to_parse)
    
    # Iterate through each item, make sure it matches the emergnecy list
    out_dict = {}
    for x in data_dict.keys():
        if x in agent.emergency_types:
            out_dict[x] = data_dict[x]

    return out_dict


# Tool for getting time series similarity
def timeseries_emergency_similarity(agent, data: str):

    output_start = "<OUTPUT>"
    output_end = "</OUTPUT>"

    formatting_instructions = "Please structure your output in between the " + output_start + " and " + output_end + " tags.  Please output data in the form of a dictionary, with the emergency type being the key and the value being the correlation between the given data and that emergency type.  Please make sure that any keys you use match the exact spelling of the given emergency type list.  "

    prompt = PromptTemplate(
        template="I will give you a list of emergency types.  Your objective is to identify how correlated a given set set of data is to each emergency type,with values being between [0-1].  Here is the emergency type list: {emergency_types_list}.  The data is {curr_data}.  Note that you do not have to assign values to all emergency types, just the ones that you believe are relevant, with 0 being irrelevant and 1 being most relevant (and values in between like 0.5 representing some degree of relevance).    {formatting_instructions}",
        input_variables=["emergency_types_list", "curr_type", "formatting_instructions"],
    )
    prompt = prompt.format(emergency_types_list=agent.emergency_types, formatting_instructions=formatting_instructions, curr_data=data)

    response = agent.llm.invoke(prompt)
    # print(response.content)

    return parse_ts_similiarity(agent, response.content, [output_start, output_end])


def get_top_k(scores_dict, k=5):
    # sort by score (descending)
    sorted_items = sorted(scores_dict.items(), key=lambda x: x[1], reverse=True)
    
    # take top k
    top_k = dict(sorted_items[:k])
    
    return top_k


def measurement_model(agent, obs, data_type):

    weights = None

    if data_type == "image":
        weights = img_emergency_similarity(agent, obs)
    elif data_type == "text":
        weights = sentence_emergency_similarity(agent, obs)
    elif data_type == "ts":
        weights = timeseries_emergency_similarity(agent, obs)
        # print(weights)
    
    # Normalize the weights
    normalized_scores = normalize_similarity_scores(weights)
    
    return normalized_scores




if __name__ == "__main__":

    # Set up tool state agent
    agent = ToolStateAgent()


    # pop_estimate = population_within_radius("detection/usa_pop_2025_CN_1km_R2025A_UA_v1.tif", 37.7749, -122.4194, 5)
    # print(pop_estimate)

    # root_link = "https://drive.google.com/drive/folders/1NrRRmW0JroWBXnLO6zICwgkoqhuhNTI0"

    # Query example: San Francisco, 5 km radius

    # print("Setting up HIFLD trees")

    # Note - COFC is for freight stations
    # trees = {}
    # hifld_dir = "detection\HIFLD"
    # hifld_files = [os.path.join(hifld_dir,x) for x in os.listdir(hifld_dir)]
    # layers_gdf = load_hifld_layers(hifld_files)
    # trees = prepare_balltrees(layers_gdf)

    # lat, lon = 37.7749, -122.4194
    # radius_km = 5
    # print("counting CIKR")
    # cikr_counts = count_cikr(lat, lon, radius_km, trees)
    # print(cikr_counts)

    # Test with clip similarity
    # similarity = measurement_model(agent, "simulator/test/g1.png", "image")

    # similarity = measurement_model(agent, "A devastating wildfire has ignited in Culver City,Los Angeles,resulting in the destruction of several buildings. The wildfire broke out on the afternoon of May 20,2025 amid warm,dry conditions which had been persistent throughout the month,making the area more vulnerable to such incidents. Firefighters are on the scene battling the blaze and residents in the nearby counties are being advised to evacuate to prevent any loss of life. Throughout California,the spring of 2025 has been warmer and drier than normal. Consequently,fire activity has been trending above normal,with Los Angeles county being significantly affected. Official sources indicate that further details about the incident,including the number of acres burnt and the containment efforts, will be released in the coming hours.", "text")
    # print(get_top_k(similarity))

    example_ts_data = "row_id,time,sensor_name,latitude,longitude,location_description,data_temp_f,data_weather_description,data_humidity,data_wind_mps \n \
958264,2025-05-20T15:00:00,CulverCity_Sensor_1,34.0219,-118.4814,'Culver City, Los Angeles',85,hot and dry,10,5.2"
    similarity = measurement_model(agent, example_ts_data, "ts")
    print(get_top_k(similarity))


    # mcp.run(transport="http", port=8000, path="/detection")
