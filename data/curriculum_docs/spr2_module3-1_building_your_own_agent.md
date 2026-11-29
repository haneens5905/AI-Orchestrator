# Sprint 2, Module 3, Part 1: Building Your Own Agent (LangGraph)

A LangGraph agent is a graph where the LLM itself decides what happens next: answer now, or call a tool first. In the ReAct pattern (Reason and Act), the agent reasons about the request, acts by calling a tool, reads the result, and repeats until it has everything it needs. Pydantic schemas keep the tool inputs valid, and a MemorySaver keeps each user's conversation separate.

## Why it matters

A graph with fixed branches (like the weather router) only handles the paths you wrote in advance. Real users ask things like "What is the weather in Paris, and if it is clear, book a table for 2 tomorrow at 7 PM?" The right steps depend on the answer to the first step. An agent handles this because the LLM chooses the next step each time.

## Key terms

- LangGraph agent: a graph where the LLM decides at run time which tool to call next, or whether to finish.
- ReAct: Reason and Act. The agent thinks about what it needs, calls a tool, reads the result (the observation), and repeats.
- ToolNode: the ready-made node that runs the tool the LLM asked for.
- MemorySaver: the checkpointer that saves the conversation under a thread ID.
- args_schema: a Pydantic model that describes the exact arguments a tool accepts, so the LLM must produce valid inputs.

## The ReAct loop

```mermaid
flowchart TD
    S([START]) --> A[agent: reason about the request]
    A --> D{Did the LLM ask for a tool?}
    D -->|Yes| T[tools: act and observe the result]
    D -->|No| E([END])
    T --> A
```

The rule that ends the loop: go to the tools node if the last message contains tool requests, otherwise end. For the Paris question, the loop runs twice: the agent asks for the weather tool, reads the sunny result, then asks for the booking tool, reads the confirmation, and finally writes one answer. The second tool call depends on the first result. A fixed branch cannot do that.

## The five steps

1. Define the tools with @tool and a Pydantic schema for their arguments.
2. Define the state with a messages list (using add_messages) and bind the tools to the LLM.
3. Build the graph: an agent node, a ToolNode, and the agent as the entry point.
4. Add the conditional edge should_continue from the agent, plus the edge from tools back to the agent.
5. Compile with a MemorySaver and run with .stream() or .invoke() and a thread_id.

## Demo 1: a tool with a validated input schema

```py
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class WeatherInput(BaseModel):
    city: str = Field(description="Target city name")
    units: str = Field(default="celsius", description="Temperature unit: celsius or fahrenheit")

@tool(args_schema=WeatherInput)
def get_weather(city: str, units: str = "celsius") -> dict:
    """Fetches the weather forecast for a specified city."""
    return {"city": city, "temperature": 22, "units": units, "condition": "Sunny"}
```

- WeatherInput is a Pydantic form that lists the tool's inputs: a required city and an optional units that defaults to celsius. The description of each field is shown to the LLM so it knows what to put there.
- @tool(args_schema=WeatherInput) attaches that form to the tool. If the LLM sends malformed arguments (a missing city, a number instead of text), validation catches it before your function runs.
- The docstring still matters. It tells the LLM what the tool is for and when to use it.
- The function is a stub. It always returns 22 and "Sunny". A real tool would call a weather API. It returns a dictionary, and the ToolNode converts it into the text of a ToolMessage.

## Demo 2: the routing function

```py
from typing import Literal
from langchain_core.messages import AIMessage

def should_continue(state: dict) -> Literal["tools", "__end__"]:
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "__end__"
```

- It reads the last message from the state. If there are no messages yet, it uses None.
- isinstance(last_message, AIMessage) checks that the last message came from the LLM. Only those can contain tool requests.
- If the AI message has tool calls, it returns "tools". Otherwise it returns "__end__", which is the text that LangGraph's END stands for.

## Putting it together

```py
from typing import TypedDict, Annotated, Sequence
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

tools = [get_weather]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

def call_model(state: AgentState):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "__end__": END})
workflow.add_edge("tools", "agent")

app = workflow.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "user-1"}}
for step in app.stream(
    {"messages": [HumanMessage(content="What is the weather in Paris?")]},
    config=config,
    stream_mode="values",
):
    step["messages"][-1].pretty_print()
```

- Because of the checkpointer and the thread ID, a follow-up like "and in Cairo?" in the same thread would see the earlier messages.
- stream_mode="values" prints the full message list after each step, so you can watch the loop: question, tool request, tool result, final answer.

## Quick facts

- ReAct stands for Reasoning and Acting.
- One question with several requests can lead to several tool calls in one run, one after another or together.
- Tools always route back to the agent, so the LLM can read the raw result.
- Thread IDs keep different conversations separate while each keeps its own saved memory.
- The agent decides when to stop, so a confused model can keep calling tools. Production agents set a limit on the number of steps (the recursion limit in the LangGraph docs).

## Common mistakes

| Mistake | Fix |
| --- | --- |
| No description or docstring on a tool | Write a clear one. The LLM uses it to decide when and how to call the tool |
| No edge from the tools node back to the agent | Add a normal edge from tools to agent so the LLM can read the result |
| Trusting the arguments the LLM produces | Give the tool an args_schema so malformed inputs are rejected |

## Recap

A LangGraph agent lets the LLM choose the next step. The ReAct loop alternates between the agent node (reason) and the tools node (act), ending when the LLM stops asking for tools. Pydantic schemas validate tool inputs, and MemorySaver with a thread ID keeps each conversation's memory.
