# Sprint 2, Module 2, Part 1: Integrating Tools With LangGraph

An LLM on its own can only produce text. To make it act (search the web, query a database, run code), you give it tools. In LangGraph, the LLM sits in an agent node, decides when it needs a tool, a ToolNode runs the tool, and the result goes back to the LLM. This loop repeats until the LLM has a final answer.

## Why it matters

A language model only knows its training data and cannot do anything in the real world by itself. With tools it can look up live data, call APIs, query a database and run code.

## Key terms

- @tool decorator: put it above a normal Python function to turn it into a tool the LLM can read about and call.
- Docstring: the description inside the function. The LLM reads it to decide when to use the tool, so it works like a prompt.
- bind_tools: tells the LLM which tools exist: llm.bind_tools(tools). Without it, the LLM never asks for a tool.
- ToolNode: a ready-made node that reads the tool request from the LLM's last message, runs the matching tool and returns the result.
- ToolMessage: the message that carries a tool's result back to the LLM.
- add_messages: a reducer, a rule for how to merge updates into the state. It appends new messages to the list instead of replacing the old ones.
- Conditional edge: the fork after the agent. Tool requested, go to the tools node. No tool requested, go to END.

## The big idea: the agent-tool loop

```mermaid
flowchart TD
    S([START]) --> A[agent: LLM with tools]
    A --> D{should_continue: did the LLM ask for a tool?}
    D -->|Yes| T[tools: ToolNode runs the tool]
    D -->|No| E([END])
    T --> A
```

The LLM does not run the tool. It only asks for it. The ToolNode runs it, and the result goes back to the LLM so it can write the final answer in words.

What the message list looks like for the question "What is 6 times 7?":

| Step | Message | What it holds |
| --- | --- | --- |
| 1 | HumanMessage | The user's question |
| 2 | AIMessage | No text, but a tool request: multiply_numbers(a=6, b=7) |
| 3 | ToolMessage | The tool's result: Result: 42.0 |
| 4 | AIMessage | The final answer in words |

HumanMessage, AIMessage and ToolMessage are LangChain's standard message types for conversations between a user, a model and tools.

## The six steps

1. Write the tool: a Python function with type hints and a clear docstring, decorated with @tool.
2. Bind the tools to the model: llm_with_tools = llm.bind_tools(tools).
3. Define the state with a messages list that uses add_messages.
4. Build the nodes: an agent node that calls the model, and a ToolNode(tools). Set the agent as the entry point.
5. Add the conditional edge from the agent using should_continue: tool requested goes to "tools", otherwise END.
6. Close the loop with an edge from tools back to agent, compile, and run with invoke or stream.

## Demo 1: a custom tool

```py
from langchain_core.tools import tool

@tool
def multiply_numbers(a: float, b: float) -> str:
    """Multiplies two numbers together and returns the product.
    Args:
        a: The first numeric factor.
        b: The second numeric factor.
    """
    return f"Result: {a * b}"

# Direct invocation test
result = multiply_numbers.invoke({"a": 6.0, "b": 7.0})
print(result)
```

- @tool wraps the function. LangChain reads its name, its type hints and its docstring, and builds a description the LLM can understand.
- The docstring is not decoration. If it is missing or vague, the LLM will not know when to use the tool or what the arguments mean.
- The function returns a string. A tool's result goes back to the LLM as text.
- A tool is not called like a normal function. You test it with .invoke({...}) and pass the arguments in a dictionary. This prints Result: 42.0.

## Demo 2: the state and the router

```py
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.graph import END

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState) -> str:
    messages = state["messages"]
    last_message = messages[-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END
```

- The state has one blank, messages: the whole conversation as a list.
- Annotated[..., add_messages] attaches a merge rule to that blank. Normally a returned key overwrites the old value. With add_messages, a returned message is added to the end of the list, so history is kept. Without it, each node would erase the earlier messages.
- should_continue looks at the last message. If the LLM asked for tools (tool_calls is not empty), it returns "tools". Otherwise it returns END. hasattr is a safety check: only AI messages have tool_calls.

## Demo 3: build and compile the graph

```py
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode

def call_model(state: AgentState):
    # Assumes llm_with_tools is initialized via llm.bind_tools(tools)
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

tools = [multiply_numbers]
tool_node = ToolNode(tools)

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)
workflow.set_entry_point("agent")

workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", END: END}
)
workflow.add_edge("tools", "agent")
app = workflow.compile()
```

- call_model is the agent node. It sends all the messages so far to the LLM and returns the reply wrapped in a list. Because of add_messages, that reply is appended to the history.
- ToolNode(tools) finds the tool request in the last AI message, runs the right tool, and adds a ToolMessage with the result.
- set_entry_point("agent") does the same as add_edge(START, "agent").
- add_edge("tools", "agent") closes the loop: after a tool runs, the result goes back to the LLM.

## Running it

```py
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)   # tell the LLM the tools exist

# run it
result = app.invoke({"messages": [HumanMessage(content="What is 6 times 7?")]})
print(result["messages"][-1].content)

# or watch every step as it happens
for step in app.stream({"messages": [HumanMessage(content="What is 6 times 7?")]}, stream_mode="values"):
    step["messages"][-1].pretty_print()
```

temperature=0 because agents and tools need steady decisions. stream shows each step (human message, tool request, tool result, final answer), which is the best way to see the loop working. invoke only gives the final state.

## Quick facts

- A tool's docstring acts as a prompt: without it the LLM cannot tell when to use the tool.
- add_messages appends new messages instead of replacing the history.
- A ToolNode runs every tool request in the last AI message and returns one ToolMessage for each.
- Sending the tools node straight to END is a mistake. The result must go back to the agent so the LLM can turn it into a final answer.
- If a tool can fail (a database query, running code), catch the error inside the tool and return a clear message instead of crashing the loop.

## Common mistakes

| Mistake | Fix |
| --- | --- |
| No docstring on an @tool function | Write a clear docstring: what the tool does, what each argument means and what it returns |
| An edge from the tools node straight to END | Send tools back to the agent so the LLM can read the result and answer |
| No add_messages on the messages list | Use Annotated[Sequence[BaseMessage], add_messages] so history is kept |
| Forgetting llm.bind_tools(tools) | Bind the tools before building the agent node, or the LLM will never ask for a tool |

## Recap

Decorate a function with @tool and a clear docstring, bind it to the LLM, and build a graph with an agent node, a ToolNode and a conditional edge that loops back until the LLM stops asking for tools. add_messages keeps the conversation history intact.
