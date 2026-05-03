import os
from dotenv import load_dotenv
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage, ToolCall
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START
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

tools = [get_employee_info, find_mentors, check_availability, get_mentor_profile]
llm_with_tools = llm.bind_tools(tools)

# System Prompt

system_prompt = SystemMessage(content="""
You are a mentoring program assistant. When asked to find a mentor:
1. First get the employees information.
2. Find the mentors based on the requested skills.
3. Check the availability of the mentors one by one until you find an available mentor.
4. If you find an available mentor, return their profile.
1. Find the mentors based on the requested skills.
2. Check the availability of the mentors one by one until you find an available mentor.
3. If you find an available mentor, return their profile.

Always use the tools to look up real data. Do not guess.
"""
)

def assistant(state: MessagesState) -> dict:
    response = llm_with_tools.invoke([system_prompt] + state["messages"])

    return {"messages": [response]}

# Build Graph

builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))


builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")

graph = builder.compile()

if __name__ == "__main__":
    question = "Find an available mentor for employee E001 who can help with Python"

    mlflow.set_experiment("react-framework-prototype")
    with mlflow.start_run():
        result = graph.invoke(
            {
                "messages": [HumanMessage(content=question)]
            }
        )
