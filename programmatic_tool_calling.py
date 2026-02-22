"""
LangChain + Anthropic Programmatic Tool Calling Example

Demonstrates how Claude can write Python code inside a sandboxed container
that calls your tools as functions — avoiding model round-trips between
each tool invocation. This reduces latency and token consumption for
multi-tool workflows.

Requirements:
    pip install langchain-anthropic>=1.3.0 langgraph python-dotenv
    Create a .env file with: ANTHROPIC_API_KEY=sk-...
"""

import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain.agents import create_agent

# ---------------------------------------------------------------------------
# 1. Define tools with allowed_callers so Claude can invoke them from code
#    execution instead of making separate model round-trips.
# ---------------------------------------------------------------------------

SALES_DB = {
    "West": [
        {"product": "Widget A", "revenue": 45000, "units": 120},
        {"product": "Widget B", "revenue": 32000, "units": 85},
        {"product": "Widget C", "revenue": 18000, "units": 200},
    ],
    "East": [
        {"product": "Widget A", "revenue": 52000, "units": 140},
        {"product": "Widget B", "revenue": 28000, "units": 70},
        {"product": "Widget C", "revenue": 41000, "units": 310},
    ],
    "Central": [
        {"product": "Widget A", "revenue": 38000, "units": 95},
        {"product": "Widget B", "revenue": 55000, "units": 150},
        {"product": "Widget C", "revenue": 22000, "units": 180},
    ],
    "North": [
        {"product": "Widget A", "revenue": 29000, "units": 75},
        {"product": "Widget B", "revenue": 47000, "units": 125},
        {"product": "Widget C", "revenue": 33000, "units": 250},
    ],
}


@tool(extras={"allowed_callers": ["code_execution_20250825"]})
def query_sales(region: str) -> str:
    """Query the sales database for a specific region.

    Args:
        region: The region name (West, East, Central, North).

    Returns:
        JSON string with a list of product sales records, each containing
        'product' (str), 'revenue' (int), and 'units' (int).
    """
    data = SALES_DB.get(region)
    if data is None:
        return json.dumps({"error": f"Unknown region: {region}. Valid: {list(SALES_DB.keys())}"})
    return json.dumps(data)


@tool(extras={"allowed_callers": ["code_execution_20250825"]})
def get_available_regions() -> str:
    """Return the list of available sales regions.

    Returns:
        JSON array of region name strings.
    """
    return json.dumps(list(SALES_DB.keys()))


# ---------------------------------------------------------------------------
# 2. Configure the model with code execution enabled
# ---------------------------------------------------------------------------

llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    max_tokens=4096,
    betas=["advanced-tool-use-2025-11-20"],
    reuse_last_container=True,
)

# ---------------------------------------------------------------------------
# 3. Build a LangGraph ReAct agent with the code execution tool + our tools
# ---------------------------------------------------------------------------

# The code_execution tool is passed as a dict; our custom tools are passed
# alongside it. Claude will write Python that `await`s our tools inside
# the sandbox, processing results in-code without extra model round-trips.
agent = create_agent(
    model=llm,
    tools=[
        {"type": "code_execution_20250825", "name": "code_execution"},
        get_available_regions,
        query_sales,
    ],
)

# ---------------------------------------------------------------------------
# 4. Run the agent — Claude will programmatically query all regions in a
#    loop inside code execution and aggregate the results before responding.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Error: ANTHROPIC_API_KEY environment variable is not set.")

    query = (
        "Query sales data for ALL available regions, then tell me: "
        "1) Which region had the highest total revenue? "
        "2) Which product is the best seller across all regions by units? "
        "3) Provide a summary table of revenue by region."
    )

    print(f"User: {query}\n")
    print("=" * 70)

    result = agent.invoke({"messages": [{"role": "user", "content": query}]})

    # Print the final assistant message
    for msg in result["messages"]:
        if msg.type == "ai" and msg.content:
            if isinstance(msg.content, str):
                print(f"\nAssistant:\n{msg.content}")
            elif isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        print(f"\nAssistant:\n{block['text']}")
