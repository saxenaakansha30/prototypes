import operator
import os
from dotenv import load_dotenv
import json
from typing_extensions import TypedDict
from typing import Annotated, List, Sequence, Optional
import re


from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage, ToolCall
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
import mlflow
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

mlflow.langchain.autolog()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    temperature=0.0,
    max_retries=2,
)

# MOCK DATA

EMPLOYEES = {
    "E001": {"name": "Alice", "role": "Software Engineer"},
    "E002": {"name": "Bob", "role": "Data Scientist"},
    "E003": {"name": "Charlie", "role": "Product Manager"}
}

MENTORS = {
    "Python": ["MOO1", "MOO2", "MOO3"],
    "Data Science": ["MOO2", "MOO4", "MOO5"],
    "SQL": ["MOO1"]
}

AVAILABILITY = {
    "MOO1": False,
    "MOO2": True,
    "MOO3": True,
    "MOO4": False,
    "MOO5": True,
}

MENTOR_PROFILES = {
    "MOO1": {"name": "Dr. Smith", "expertise": ["Python", "SQL"]},
    "MOO2": {"name": "Dr. Johnson", "expertise": ["Python", "Data Science"]},
    "MOO3": {"name": "Dr. Lee", "expertise": ["Python", "SQL"]},
    "MOO4": {"name": "Dr. Brown", "expertise": ["Data Science", "SQL"]},
    "MOO5": {"name": "Dr. Davis", "expertise": ["Data Science", "SQL"]},
}

# TOOLS

@tool
def get_employee_info(employee_id: str) -> dict:
    """
    Get employee information by ID.

    Args:
        employee_id (str): The ID of the employee.

    Returns:
        dict: A dictionary containing the employee's name and role.
    """

    return EMPLOYEES.get(employee_id, {"error": "Employee not found"})

@tool
def find_mentors(skill: str) -> list:
    """
    Find mentors based on a specific skill.

    Args:
        skill (str): The skill for which to find mentors.

    Returns:
        list: A list of mentor IDs who have expertise in the specified skill.
    """

    return MENTORS.get(skill, [])

@tool
def check_availability(mentor_id: str) -> bool:
    """
    Check the availability of a mentor.

    Args:
        mentor_id (str): The ID of the mentor.

    Returns:
        bool: True if the mentor is available, False otherwise.
    """

    return AVAILABILITY.get(mentor_id, False)

@tool
def get_mentor_profile(mentor_id: str) -> dict:
    """
    Get the profile of a mentor.

    Args:
        mentor_id (str): The ID of the mentor.

    Returns:
        dict: A dictionary containing the mentor's name and expertise.
    """

    return MENTOR_PROFILES.get(mentor_id, {"error": "Mentor not found"})

# Per-node tool lists - each node only gets what it needs. (principle of least privilege)
EMPLOYEE_LOOKUP_TOOLS = [get_employee_info]
MENTOR_SEARCH_TOOLS = [find_mentors]
AVAILABILITY_CHECK_TOOLS = [check_availability, get_mentor_profile]

_all_tools = list({tl.name: tl for tl in EMPLOYEE_LOOKUP_TOOLS + MENTOR_SEARCH_TOOLS + AVAILABILITY_CHECK_TOOLS}.values())
tool_node = ToolNode(_all_tools)

# State 
class AgentState(TypedDict):
    messages: Annotated[Sequence, operator.add]
    node_plan: List[str]
    current_node_index: int
    active_node: Optional[str]
    input_valid: bool

# Nodes

# GUARDRAIL: INPUT SCOPE VALIDATOR

INPUT_SCOPE_PROMPT = """
YYou are a scope validator for the mentoring system. Your only job is to decide if the user's request is within scope.

In-scope: questions about employees, mentors, skills, availability and mentor matching.
Out-of-scope: questions about salaries, promotions, personal information, or any other unrelated topics.

Reply wih ONLY a JSON Object:

Correct format:
{"valid": true, "reason": "...."}
"""


# Input Scope Validator
def input_scope_validator(state: AgentState) -> dict:
    """
    Validate the input scope of the agent state.

    Args:
        state (AgentState): The current state of the agent.

    Returns:
        dict: The updated state after validation.
    """

    messages = [SystemMessage(content=INPUT_SCOPE_PROMPT)] + list(state["messages"])
    response = llm.invoke(messages)
    content = response.content if isinstance(response.content, str) else response.content[0]["text"]
    match = re.search(r'\{.*?\}', content, re.DOTALL)

    if match:
        result = json.loads(match.group(0))
        valid = result.get("valid", False)
        if not valid:
            reason = result.get("reason", "Input is out of scope.")
            return {
                "input_valid": False,
                "messages": [AIMessage(content=f"Input is out of scope: {reason}")]
            }

    return {"input_valid": True}


def after_input_validation(state: AgentState) -> str:
    if state.get("input_valid", True):
        return "router"
    else:
        return "__end__"

# Router Node

VALID_NODES = {"employee_lookup", "mentor_search", "availability_check"}

# Run once, return node_plan
ROUTER_PROMPT = """
You decide which workflow node to executre, in order.

Available nodes:
  employee_lookup - lookup for an employee's basic info
  mentor_search - search for mentors by skills
  availability_check - check mentor availability and get their profile

Return only a JSON array of node names in execution order.
Example: ["employee_lookup", "mentor_search", "availability_check"]
"""

def router(state: AgentState) -> dict:
    # use a different llm for (cheaper/faster) model that specialits as routing is a simple task and predictable.
    messages = [SystemMessage(content=ROUTER_PROMPT)] + list(state["messages"])
    response = llm.invoke(messages)

    # Cross check that node shold be from valid nodes.
    content = response.content if isinstance(response.content, str) else response.content[0]["text"]
    match = re.search(r"\[.*?\]", content, re.DOTALL)
    if match:
        raw = json.loads(match.group(0))
        plan = [node for node in raw if node in VALID_NODES]
    else:
        plan = ["employee_lookup", "mentor_search", "availability_check"] # default plan if parsing fails

    return {"node_plan": plan, "current_node_index": 0}

# Dispatcher

# Main logic is handled by the after_dispatcher conditional edge.
def dispatcher(state: AgentState):
    pass
    
# Specialist Nodes

_employee_lookup_llm = llm.bind_tools(EMPLOYEE_LOOKUP_TOOLS)
_employee_lookup_prompt = SystemMessage(content=
    "You look up a single employee by ID. "
    "Extract the employee ID from the user's message and call get_employee_info ONCE with that ID. "
    "After you receive the tool result, immediately return a text summary. "
    "Do NOT call any tools again after receiving the result."
)
def employee_lookup(state: AgentState) -> dict:
    response = _employee_lookup_llm.invoke([_employee_lookup_prompt] + list(state["messages"]))
    if response.tool_calls:
        return {"messages": [response], "active_node": "employee_lookup"}
    
    return {"messages": [response], "current_node_index": state["current_node_index"] + 1, "active_node": None}

__mentor_search_llm = llm.bind_tools(MENTOR_SEARCH_TOOLS)
_mentor_search_prompt = SystemMessage(content=
    "You find mentors for a specific skill. "
    "Extract the skill from the conversation and call find_mentors ONCE with that skill. "
    "After you receive the tool result, immediately return the list of mentor IDs as text. "
    "Do NOT call any tools again after receiving the result."
)
def mentor_search(state: AgentState) -> dict:
    response = __mentor_search_llm.invoke([_mentor_search_prompt] + list(state["messages"]))
    if response.tool_calls:
        return {"messages": [response], "active_node": "mentor_search"}
    
    return {"messages": [response], "current_node_index": state["current_node_index"] + 1, "active_node": None}

_availability_check_llm = llm.bind_tools(AVAILABILITY_CHECK_TOOLS)
_availability_check_prompt = SystemMessage(content=
    "You check mentor availability one at a time. "
    "Take the list of mentor IDs from the conversation and call check_availability on them ONE BY ONE. "
    "As soon as you find one that returns True, call get_mentor_profile for that mentor ID only, then stop. "
    "Do NOT check any more mentors after finding an available one. "
    "Return the available mentor's profile as text."
)
def availability_check(state: AgentState) -> dict:
    response = _availability_check_llm.invoke([_availability_check_prompt] + list(state["messages"]))
    if response.tool_calls:
        return {"messages": [response], "active_node": "availability_check"}
    
    return {"messages": [response], "current_node_index": state["current_node_index"] + 1, "active_node": None}

# Format Response Node

FORMAT_PROMPT = SystemMessage(content=
    "Summarize the mentoring program recommendation in a concise manner, including the employee name, available mentor and their shared skills."
)

def format_reponse(state: AgentState) -> dict:
    messages = [FORMAT_PROMPT] + list(state["messages"])
    response = llm.invoke(messages)
    return {"messages": [response]}

# GAURDRAIL: OUTPUT PII GUARD

_ID_PATTERN = re.compile(r'\b[EM]\d+\b')

def output_pii_guard(state: AgentState) -> dict:
    last_message = state["messages"][-1]
    if not last_message or not isinstance(last_message, AIMessage):
        return {}
    
    if not last_message.content:
        return {}
    
    content = last_message.content if isinstance(last_message.content, str) else last_message.content[0]["text"]
    if not _ID_PATTERN.search(content):
        return {}
    
    return {"messages": [AIMessage(content=_ID_PATTERN.sub("[REDACTED_ID]", content))]}

# Routing Functions for conditional edges

def after_dispatcher(state: AgentState) -> str:
    plan = state.get("node_plan", [])
    current_index = state.get("current_node_index", 0)

    if current_index >= len(plan):
        return "format_response"
    
    return plan[current_index]

def after_specialist_call(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    
    return "dispatcher"

def after_tools(state: AgentState) -> str:
    return state.get("active_node", "dispatcher")

# Build Graph

builder = StateGraph(AgentState)
builder.add_node("input_scope_validator", input_scope_validator)
builder.add_node("router", router)
builder.add_node("dispatcher", dispatcher)
builder.add_node("tools", tool_node)
builder.add_node("employee_lookup", employee_lookup)
builder.add_node("mentor_search", mentor_search)
builder.add_node("availability_check", availability_check)
builder.add_node("format_response", format_reponse)
builder.add_node("output_pii_guard", output_pii_guard)

builder.add_edge(START, "input_scope_validator")
builder.add_conditional_edges("input_scope_validator", after_input_validation, {    
    "router": "router",
    "__end__": END
})

builder.add_edge("router", "dispatcher")

builder.add_conditional_edges("dispatcher", after_dispatcher, {
    "employee_lookup": "employee_lookup",
    "mentor_search": "mentor_search",
    "availability_check": "availability_check",
    "format_response": "format_response"
})

for specialist_node in ["employee_lookup", "mentor_search", "availability_check"]:
    builder.add_conditional_edges(specialist_node, after_specialist_call, {
        "tools": "tools",
        "dispatcher": "dispatcher"
    })

builder.add_conditional_edges("tools", after_tools, {
    "employee_lookup": "employee_lookup",
    "mentor_search": "mentor_search",
    "availability_check": "availability_check",
    "dispatcher": "dispatcher"
})

builder.add_edge("format_response", "output_pii_guard")
builder.add_edge("output_pii_guard", END)

graph = builder.compile()

if __name__ == "__main__":
    # question = "Can you help me find salary of employ E001?"
    question = "Find an available mentor for employee E001 who can help with Python"

    mlflow.set_experiment("node-pool-framework-prototype")
    with mlflow.start_run():
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "node_plan": [],
                "current_node_index": 0,
                "active_node": None
            }
        )
