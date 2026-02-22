# Anthropic Programmatic Tool Calling with LangChain

A working example of [Anthropic's Programmatic Tool Calling](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling) using LangChain.

## What is Programmatic Tool Calling?

With traditional tool calling, every tool invocation requires a full model round-trip:

    Model predicts tool call -> You execute it -> Feed result back -> Model predicts next call -> ...

**Programmatic tool calling** lets Claude write a Python script inside a sandboxed container that calls your tools as functions. Claude can loop, filter, and aggregate -- all without re-sampling the model between each tool call.

    Model writes Python script -> Script calls tools in a loop -> Only the final summary returns to the model

### Benefits

- **60-98% token reduction** -- intermediate tool results stay in the sandbox, not the context window
- **Lower latency** -- eliminates model round-trips for multi-tool workflows
- **Data processing** -- Claude filters/aggregates large results in code before summarizing

### Traditional vs Programmatic

| | Traditional | Programmatic |
|---|---|---|
| Query 4 regions | 5+ model round-trips | 1 round-trip |
| Intermediate data | Loaded into context | Stays in sandbox |
| Processing logic | Model reasons over raw JSON | Python code filters/aggregates |

## How This Example Works

The demo simulates a sales database with 4 regions (West, East, Central, North), each containing product revenue and unit data. When asked to analyze all regions, Claude:

1. Writes a Python script inside the code execution sandbox
2. The script calls `get_available_regions()` to discover regions
3. Loops over each region, calling `query_sales(region)` for each
4. Aggregates revenue and unit totals in Python
5. Returns only the final summary to the model context
6. Claude formats and presents the results

### Key Configuration

There are three pieces that enable programmatic tool calling:

**1. Mark tools as callable from the code execution sandbox:**

```python
@tool(extras={"allowed_callers": ["code_execution_20250825"]})
def query_sales(region: str) -> str:
    ...
```

**2. Enable the beta and container reuse on the model:**

```python
llm = ChatAnthropic(
    model="claude-sonnet-4-5-20250929",
    betas=["advanced-tool-use-2025-11-20"],
    reuse_last_container=True,
)
```

**3. Include the code execution tool alongside your custom tools:**

```python
agent = create_agent(
    model=llm,
    tools=[
        {"type": "code_execution_20250825", "name": "code_execution"},
        get_available_regions,
        query_sales,
    ],
)
```

## Setup

### Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com/)

### Install

```bash
pip install -r requirements.txt
```

### Configure

Create a `.env` file in the project root:

```text
ANTHROPIC_API_KEY=sk-ant-...
```

### Run

```bash
python programmatic_tool_calling.py
```

### Sample Output

The agent queries all 4 regions in a single code execution pass and returns:

> **Highest Revenue Region:** East with $121,000
>
> **Best Selling Product (by units):** Widget C with 940 total units
>
> | Region  | Total Revenue | Total Units |
> |---------|---------------|-------------|
> | East    | $121,000      | 520         |
> | Central | $115,000      | 425         |
> | North   | $109,000      | 450         |
> | West    | $95,000       | 405         |

## Compatible Models

| Model | Code Execution Version |
|---|---|
| Claude Sonnet 4.5 (`claude-sonnet-4-5-20250929`) | `code_execution_20250825` |
| Claude Opus 4.5 (`claude-opus-4-5-20251101`) | `code_execution_20250825` |
| Claude Sonnet 4.6 (`claude-sonnet-4-6`) | `code_execution_20260120` |
| Claude Opus 4.6 (`claude-opus-4-6`) | `code_execution_20260120` |

This example uses Sonnet 4.5 as the cheapest compatible model.

## Known Limitations

- **Streaming is broken** -- `astream()` returns empty `AIMessage` ([langchain#34406](https://github.com/langchain-ai/langchain/issues/34406)). Use `invoke()` instead.
- **Prompt caching conflict** -- cache middleware causes API errors with code execution blocks ([langchain#34542](https://github.com/langchain-ai/langchain/issues/34542)).
- Requires `langchain-anthropic >= 1.3.0`.

## References

- [Anthropic Programmatic Tool Calling Docs](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling)
- [LangChain ChatAnthropic Integration](https://docs.langchain.com/oss/python/integrations/chat/anthropic)
- [Anthropic Code Execution Tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/code-execution-tool)
