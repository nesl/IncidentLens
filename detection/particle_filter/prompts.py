
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from openai import OpenAI

from detection.det_tools import ToolStateAgent
from utilities.util import get_config

import os
import json
import ast

from langchain_core.messages.tool import ToolMessage
from langchain_core.messages.ai import AIMessage


def get_relevant_messages(agent_response):
    """Extract tool/assistant messages without depending on benchmark code."""

    tool_messages = []
    ai_messages = []

    #
    for x in agent_response["messages"]:

        # Check if tool message or ai message
        if isinstance(x, ToolMessage):
            # print(vars(x))
            tool_messages.append({"content": x.content, "name":x.name})
        elif isinstance(x, AIMessage):
            ai_messages.append(x.content)
    
    return tool_messages, ai_messages


def parse_lookup(message, output_tags):

    output_start, output_end = output_tags
    # Get relevant output
    to_parse = message.split(output_start)[1].split(output_end)[0]

    data_dict = ast.literal_eval(to_parse)

    return data_dict

# Code for looking up weather for a region
async def lookup_data(agent, area_desc, time_desc, data_fields, example=None):

    output_start_tag = "<OUTPUT>"
    output_end_tag = "</OUTPUT>"

    prompt = PromptTemplate(
        template="Your goal is to identify some important data for a given area name.  For example, if your fields are something like air quality in pm2.5, then you should use your web search abilities and webpage reading abilities.  Make sure you are looking for information for the relevant given spatial area and time description (e.g. if you are given the area UCLA and May, then you should look for information relevant to that location and time of year).  If the information is not available, it's fine to generalize from past information or related areas.  Now I will give the data:  You are looking for {data_fields} in the area of {area_desc} and this time: {time_desc}.  \n",
        input_variables=["data_fields", "area_desc", "time_desc"],
    )

    prompt = prompt.format(data_fields=str(data_fields), area_desc=area_desc, time_desc=time_desc)

    formatting = "Please structure your results within the " + output_start_tag + " and " + output_end_tag + " tags.  You should format your results in a dictionary structure with each data field as a key, along with its corresponding value.  Outside of those tags, add a reasoning for why you chose those values. Do not include more information than is necessary - if the values are meant to be float, do not include additional string information like 'approximately'.  Importantly, when you call tools, please use tool names without the 'functions.' prefix.  For example, if you are using 'functions.read_webpage', it is incorrect.  The correct way would be to directly use 'read_webpage'" 

    prompt = prompt + formatting

    if example:
        example_description = "If it helps, you may also make use of this example, though it is not guaranteed to be the same time and location as requested. " + str(example)

        prompt = prompt + example


    response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": prompt}]}
    )

    tool_messages, ai_messages = get_relevant_messages(response)
    # print(ai_messages[-1])
    return parse_lookup(ai_messages[-1], [output_start_tag, output_end_tag])


def parse_transition(output_str, output_tags, curr_type, out_dir="detection/particle_filter/transitions"):

    output_start, output_end = output_tags
    # Get relevant output
    to_parse = output_str.split(output_start)[1].split(output_end)[0]

    to_parse = "{" + to_parse.split("{")[1] # This gets rid of anything prior to '{'
    # print(to_parse)

    data_dict = ast.literal_eval(to_parse)
    # data_dict = data[curr_type]

    # Save to file
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)
    filepath = os.path.join(out_dir, curr_type+".json")
    with open(filepath, "w") as f:
        json.dump(data_dict, f, indent=2)

    return data_dict



def get_transitions(llm: ChatOpenAI, emergency_types_list, curr_type):

    # Transitions generated on the fly - so we only generate probabilities for a single row (given an event, get transition probabilities to other events just for that event, not all 225).  Trying to generate the full table at once seems to just produce patterns of 0.01.  I'm also allowing it to focus only on the nonzero transitions (e.g. it can ignore many other incidents if it wants, so the output doesn't have to be the full 225 types)

    output_start = "<OUTPUT>"
    output_end = "</OUTPUT>"

    print("Get transition probabilities for " + curr_type)

    formatting_instructions = "Please structure your output in between the " + output_start + " and " + output_end + " tags.  You should format your output using a single line, starting with the name of the current emergency followed by a colon and then a dictionary structure consisting of the names of other emergencies and the likelihood of transitioning to them from 0-1.  The number of values should be equal to the number events - think of it as creating a transition matrix with each value corresponding to an emergency event.  So for example, if my emergency is 'other event', then you should describe the transition probabilities to alternate events like so:{'other event':0.1, 'active shooting situation':0.2,...}  You do not need to normalize across all events (e.g. the values in a row do not need to sum up to 1), you just need to make sure the likelihoods make sense. Your output does not need to include all 225 emergency types, just the ones with nonzero likelihood."

    prompt = PromptTemplate(
        template="I will give you a list of emergency types and events.  Your objective is to identify the likelihood of transitioning between the current emergency type: {curr_type}, and all other events, with likelihoods being between [0-1].  Here is the event list: {emergency_types_list}.  {formatting_instructions}",
        input_variables=["emergency_types_list", "curr_type", "formatting_instructions"],
    )
    prompt = prompt.format(emergency_types_list=emergency_types_list, formatting_instructions=formatting_instructions, curr_type=curr_type)

    response = llm.invoke(prompt)
    
    data_dict = parse_transition(response.content, [output_start, output_end], curr_type)

    return data_dict


def parse_param(output_str, output_tags, param_type, save_to_file=True, out_dir="detection/particle_filter/parameters"):

    output_start, output_end = output_tags
    # Get relevant output
    to_parse = output_str.split(output_start)[1].split(output_end)[0]

    data_dict = ast.literal_eval(to_parse)

    if save_to_file:
        # Save to file
        if not os.path.exists(out_dir):
            os.mkdir(out_dir)
        filepath = os.path.join(out_dir, param_type+".json")
        with open(filepath, "w") as f:
            json.dump(data_dict, f, indent=2)
    
    return data_dict


def get_decay(llm: ChatOpenAI, emergency_types_list):

    # Get decay rate for all emergency types

    output_start = "<OUTPUT>"
    output_end = "</OUTPUT>"

    print("Get decay factor")

    formatting_instructions = "Please structure your output in between the " + output_start + " and " + output_end + " tags.  You should format your output using a single line, starting with a dictionary structure consisting of the names of all emergencies and the decay rate.  As you can imagine, smaller numbers will mean longer lived events - so giving wildfire a decay rate of 0.01 and giving traffic a decay rate of 0.1 makes sense since wildfires decay slower than traffic.  The number of rates you come up with should be equal to the number of events - think of it as creating a matrix with each value corresponding to an emergency event.  So for example {'other event':0.1, 'active shooting situation':0.2,...}."

    prompt = PromptTemplate(
        template="I will give you a list of emergency types and events.  Your objective is to identify the decay rate which we should use in a hazard style decay for all events in this list: {emergency_types_list}.  The hazard style decay we are using is measured by exp(-decay_rate * change in time in hours).  You are only responsible for producing a reasonable decay rate for each type of event.  {formatting_instructions}",
        input_variables=["emergency_types_list", "curr_type", "formatting_instructions"],
    )
    prompt = prompt.format(emergency_types_list=emergency_types_list, formatting_instructions=formatting_instructions)

    response = llm.invoke(prompt)
    
    parse_param(response.content, [output_start, output_end], "decay")



def get_neighbor_strength(llm: ChatOpenAI, emergency_types_list):

    # Get neighbor strength

    output_start = "<OUTPUT>"
    output_end = "</OUTPUT>"

    print("Get neighbor strength")

    formatting_instructions = "Please structure your output in between the " + output_start + " and " + output_end + " tags.  You should format your output using a single line, starting with a dictionary structure consisting of the names of all emergencies and the spatial influence value.  So for example {'other event':0.1, 'active shooting situation':0,...}.  In this case, we can say that other event does have some small degree of influence to nearby areas, while active shooting situation has no influence on nearby areas."

    prompt = PromptTemplate(
        template="I will give you a list of emergency types and events.  Your objective is to produce a value which reflects the spatial influence an event has on nearby areas.  These are the events we are interested in: {emergency_types_list}.  You are responsible for producing a reasonable spatial influence value for each type of event, ranging from 0 to 1 where 0 means no influence and 1 means high influence. These values are used to identify the likelihood of events spreading from one geographic region to another, where regions are divided into 1km cells.  So you should think about whether the event is likely to spread to a neighboring 1km cell.  {formatting_instructions}",
        input_variables=["emergency_types_list", "curr_type", "formatting_instructions"],
    )
    prompt = prompt.format(emergency_types_list=emergency_types_list, formatting_instructions=formatting_instructions)

    response = llm.invoke(prompt)
    
    parse_param(response.content, [output_start, output_end], "spatial")



def get_bias(llm: ChatOpenAI, emergency_types_list, context):

    # Get neighbor strength

    output_start = "<OUTPUT>"
    output_end = "</OUTPUT>"

    print("Get context bias")

    formatting_instructions = "Please structure your output in between the " + output_start + " and " + output_end + " tags.  You should format your output using a single line, starting with a dictionary structure consisting of the names of any relevant emergencies and the degree of influence produced by the type of emergency given the context.  So for example {'other event':0.1, 'active shooting situation':0,...}.  Always include the type of emergency event called 'no event' as it allows us to normalize likelihoods with respect to the possibility that no event is occurring."

    prompt = PromptTemplate(
        template="I will give you a list of emergency types and events, as well as some context.  Your objective is to use the context and identify if any of the emergency types and events are made more likely by its occurrence.  These are the events we are interested in: {emergency_types_list}.  Here's the context: {context}. You are responsible for producing a value for any relevant type of event, ranging from 0 to 1 where 0 means no influence and 1 means high influence.  For example, if there's a marathon occurring in the context, then you are more likely to see the event of type traffic.  {formatting_instructions}",
        input_variables=["emergency_types_list", "context", "formatting_instructions"],
    )
    prompt = prompt.format(emergency_types_list=emergency_types_list, formatting_instructions=formatting_instructions, context=context)

    response = llm.invoke(prompt)
    
    bias = parse_param(response.content, [output_start, output_end], "bias", save_to_file=False)

    return bias


# Get values for neighbor influence and general context injection

if __name__ == "__main__":

    config = get_config()
    openai = config["openai"]
    openai_api_key = openai["api"]
    langsmith_api_key = config["langsmith"]["api"]

    # Set up langsmith
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
    os.environ["OPENAI_API_KEY"] = openai_api_key

    llm = ChatOpenAI(model="gpt-4", temperature=0)

    detection_agent = ToolStateAgent()
    emergency_types = detection_agent.emergency_types


    # Test things
    get_transitions(llm, emergency_types, "no event")
    # get_decay(llm, emergency_types)
    # get_neighbor_strength(llm, emergency_types)
    # print(get_bias(llm, emergency_types, context="dry weather and vegetation in surrouding areas"))
