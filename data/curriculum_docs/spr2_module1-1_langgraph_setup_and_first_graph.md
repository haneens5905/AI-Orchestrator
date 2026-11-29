# Sprint 2, Module 1, Part 1: LangGraph Setup and Your First Graph

LangGraph is a framework (built on top of LangChain) for building AI workflows as a flowchart that the computer runs. The flowchart has a shared state, workers called nodes, and arrows called edges. Unlike a chain, the flowchart can branch and loop back.

## Why it matters

A LangChain chain is a one-way street: step A, then B, then C. That breaks down when an agent needs to take a different path depending on the situation (branching), go back and try again if the first result was bad (looping and self-correction), or keep track of information as it moves between steps (state). LangGraph models the app as a state machine. Routing, searching again when context is weak, regrading with a judge and pausing for human approval are all built on this idea.

## The core idea: an office with a shared order slip

| Shop | LangGraph | In code |
| --- | --- | --- |
| The order slip with its blanks | State | A TypedDict class |
| A desk with one job | Node | A Python function |
| An arrow that always goes A to B | Normal edge | add_edge |
| A fork where a rule picks the next desk | Conditional edge | add_conditional_edges |
| The blueprint of the whole shop | StateGraph | StateGraph(MyState) |
| The front door and the "order ready" counter | START and END | START, END |

## Key terms

- State: the shared blackboard (the order slip). It lists every variable the graph keeps track of, with its type.
- Node: one worker. It receives the current state, does one job (a Python function, a tool call or an LLM call) and returns the changes it wants to make.
- Normal edge: a fixed arrow. After node A, always go to node B.
- Conditional edge: a fork. A small router function reads the state and returns the name of the next node.
- StateGraph: the class used to define the state, register the nodes, draw the edges and compile the graph.
- TypedDict: a normal Python dictionary with a declared list of allowed keys and the type of each value. It is how you write the shape of the state.

```py
class WeatherState(TypedDict):
    weather_info: str      # blank 1 holds text
    classification: str    # blank 2 holds text
    response: str          # blank 3 holds text
```

## The five steps

1. Define the state: a TypedDict listing every variable the graph keeps.
2. Write the node functions: each takes the state and returns a dictionary with only the keys it wants to change.
3. Create the StateGraph with your state class and register each function with add_node("name", function).
4. Draw the edges: add_edge for fixed arrows, add_conditional_edges for forks. Start from START and finish at END.
5. Compile with .compile(), then run with .invoke({...}).

## Demo: a conditional weather graph

Goal: take a sentence about the weather and send the request to the hot-weather node or the cold-weather node.

```mermaid
flowchart TD
    S([START]) --> I[input_node]
    I --> R{route_weather}
    R -->|hot_node| H[hot_node]
    R -->|cold_node| C[cold_node]
    H --> E([END])
    C --> E
```

```py
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

# 1. Define State
class WeatherState(TypedDict):
    weather_info: str
    classification: str
    response: str

# 2. Define Node Functions
def input_node(state: WeatherState):
    # Simulated user input extraction
    return {"weather_info": state.get("weather_info", "")}

def hot_node(state: WeatherState):
    return {"response": "It's hot outside! Go to the beach or grab ice cream."}

def cold_node(state: WeatherState):
    return {"response": "It's cold outside! Stay indoors and enjoy hot chocolate."}

# 3. Define Conditional Routing Function
def route_weather(state: WeatherState) -> Literal["hot_node", "cold_node"]:
    info = state["weather_info"].lower()
    if "sunny" in info or "30" in info:
        return "hot_node"
    return "cold_node"

# 4. Assemble Graph
builder = StateGraph(WeatherState)
builder.add_node("input_node", input_node)
builder.add_node("hot_node", hot_node)
builder.add_node("cold_node", cold_node)

builder.add_edge(START, "input_node")
builder.add_conditional_edges(
    "input_node",
    route_weather,
    {"hot_node": "hot_node", "cold_node": "cold_node"}
)
builder.add_edge("hot_node", END)
builder.add_edge("cold_node", END)

graph = builder.compile()

# 5. Run Execution
result = graph.invoke({"weather_info": "It feels very sunny today!"})
print(result["response"])
```

### What each part does

- The state has three blanks. You start the run by filling in only weather_info. The other blanks stay empty until a node fills them. classification is declared but never used, to show that a state can hold extra variables.
- Every node takes the state as input and returns a dictionary with only the keys it wants to change. LangGraph merges that into the state. By default a returned key overwrites the old value, and keys you did not return are left alone. A node never edits the state directly. It only returns the patch.
- route_weather is the fork rule. It lowercases the text (so "Sunny" and "sunny" both match), checks for "sunny" or "30", and returns the name of the next node as text. Literal says it can only return one of those two names. The router is not a node: it does not write to the state, it only chooses the next node. The names it returns must match the names given to add_node exactly.
- StateGraph(WeatherState) creates the blueprint. add_node("hot_node", hot_node) registers a node: the first value is its name, the second is the function it runs. add_edge(START, "input_node") means new runs always begin at input_node. add_conditional_edges runs the router after input_node and uses its answer to look up the next node in the dictionary. add_edge(..., END) finishes the run.
- builder.compile() turns the blueprint into something runnable. You cannot call invoke on the builder itself. The result of invoke is the state as it looked when the run reached END.

## Looking at your graph

```py
from IPython.display import Image

Image(graph.get_graph().draw_mermaid_png())
```

Call this on the compiled graph, not on the builder. It works in a Jupyter notebook and usually needs an internet connection to draw the picture.

## Setup

WSL, Docker and Conda are mentioned for running LangGraph Studio on Windows, but ordinary development does not need them. What you need:

```bash
python -m venv venv
pip install langgraph langchain-openai
```

Then activate the virtual environment and keep your API key in a .env file, not in the code.

## Quick facts

- LangChain chains are one-directional. LangGraph graphs can branch and loop.
- Nodes return dictionary patches. LangGraph merges them into the state.
- Every path through the graph must end at END.
- You can draw a compiled graph with get_graph().draw_mermaid_png().

## Common mistakes

| Mistake | Fix |
| --- | --- |
| Changing the state directly inside a node | Return a new dictionary with only the keys you want to update |
| Calling invoke on the builder | Run graph = builder.compile() first, then call graph.invoke(...) |
| Returning a key that is not in the TypedDict | Make sure every returned key is declared in the state class |
| A router that returns a name that does not match any node | Use exactly the same text in add_node, the router and the mapping dictionary |
| Forgetting the arrow from a node to END | Give every node a way onward, finishing at END |

## Recap

LangGraph models an app as a state (a shared slip), nodes (desks that return patches) and edges (fixed arrows and conditional forks). You define the state, write the nodes, register them, draw the edges from START to END, then compile and invoke.
