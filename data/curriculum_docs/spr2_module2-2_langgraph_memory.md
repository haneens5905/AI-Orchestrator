# Sprint 2, Module 2, Part 2: LangGraph Memory

LangGraph memory means saving and managing what the agent knows. A checkpointer (MemorySaver) saves the state after every step under a thread ID, so each conversation has its own memory. On top of that, you can keep a scratchpad for temporary reasoning, trim old messages with a window, compress them into a summary, or store them in a vector database and recall them when needed.

## Why it matters

An agent that forgets the start of the conversation is useless, and one that stuffs the whole history into every prompt gets slow and expensive. Memory lets the agent stay consistent across turns, keep each user's conversation separate, and keep the prompt small. This is the same four-memory idea as in LangChain (buffer, window, summary, vector), now done the LangGraph way.

## Key terms

- MemorySaver: a checkpointer that saves a snapshot of the state after each step. It keeps the snapshots in the program's memory (RAM).
- Thread ID: a name for one conversation, such as "session-101". Each thread ID has its own saved history.
- Scratchpad: a state key (a list of notes or steps) used for temporary reasoning while a task is running.
- Window memory: only send the last N messages (or the last few thousand characters) to the LLM and drop older ones.
- Summarized memory: replace old messages with a short summary written by an LLM, and give that summary to the LLM instead.
- Vector recall memory: store old snippets as embeddings in a vector database and retrieve only the relevant ones when needed.

## How the pieces fit together

```mermaid
flowchart TD
    U[User message plus thread_id] --> L[Checkpointer loads the saved state for that thread]
    L --> A[Agent node]
    W[Window: last N messages] --> C[Context sent to the LLM]
    S[Summary of older messages] --> C
    V[Vector recall: relevant old snippets] --> C
    P[Scratchpad: temporary reasoning notes] --> C
    A --> C
    C --> M[LLM answers]
    M --> K[Checkpointer saves the new state under the same thread_id]
```

## The five steps

1. Define the state with a messages list that uses add_messages, plus any extra keys (like a scratchpad or a summary).
2. Create the StateGraph and a checkpointer such as MemorySaver().
3. Add the nodes and edges.
4. Compile with the checkpointer: builder.compile(checkpointer=checkpointer).
5. Run with a config that holds the thread ID: config = {"configurable": {"thread_id": "..."}}.

## Demo 1: checkpoint memory with a thread ID

```py
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

def agent_node(state: AgentState):
    # Echo or simulate model response
    last_msg = state["messages"][-1].content
    return {"messages": [AIMessage(content=f"Echoing: {last_msg}")]}

builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)

checkpointer = MemorySaver()
app = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "session-101"}}
res1 = app.invoke({"messages": [HumanMessage(content="Hello World")]}, config=config)
res2 = app.invoke({"messages": [HumanMessage(content="What is my previous message?")]}, config=config)
print(f"Total stored messages in thread: {len(res2['messages'])}")
```

- The state is just the message list with add_messages, so new messages are appended.
- agent_node is a fake model: it answers "Echoing: ...". The demo proves memory by counting saved messages, not by the answer.
- MemorySaver() is the checkpointer. Passing it to compile(checkpointer=...) turns on saving.
- config carries the thread ID. Every invoke with the same thread ID continues the same conversation. On the second call you only pass the new message. LangGraph loads the saved messages for that thread and adds yours.

Tracing the demo: call 1 stores Human and AI echo (2 messages). Call 2 stores the first two plus Human and AI echo (4). It prints "Total stored messages in thread: 4". With a different thread ID on the second call, it would print 2, because that thread would start empty.

## Demo 2: scratchpad multi-step reasoning

```py
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class PlanState(TypedDict):
    task: str
    scratchpad: list[str]
    intermediate_result: int
    final_answer: str

def think_node(state: PlanState):
    steps = ["Step 1: Parse input", "Step 2: Compute addition"]
    return {"scratchpad": steps}

def calculate_node(state: PlanState):
    # Simulate intermediate execution
    calc = 10 + 20
    return {"intermediate_result": calc}

def respond_node(state: PlanState):
    ans = f"Result {state['intermediate_result']} derived from {len(state['scratchpad'])} steps."
    return {"final_answer": ans}

workflow = StateGraph(PlanState)
workflow.add_node("think", think_node)
workflow.add_node("calculate", calculate_node)
workflow.add_node("respond", respond_node)

workflow.add_edge(START, "think")
workflow.add_edge("think", "calculate")
workflow.add_edge("calculate", "respond")
workflow.add_edge("respond", END)

app = workflow.compile()
output = app.invoke({"task": "Sum numbers", "scratchpad": [], "intermediate_result": 0, "final_answer": ""})
print(output["final_answer"])
```

- The scratchpad is just a normal state key (scratchpad: list[str]) where a node writes its working notes.
- think_node writes the plan steps. calculate_node stores an intermediate number (10 + 20 = 30). respond_node reads both from the state and builds the answer. Nodes do not call each other, they share the state.
- The output is "Result 30 derived from 2 steps."
- This graph has no checkpointer, so the scratchpad only lives during this one run. To keep it between runs you would compile with a checkpointer and a thread ID, as in Demo 1.

## The three ways to keep the context small

| Technique | How it works | Good for | Weakness |
| --- | --- | --- | --- |
| Window | Keep only the last N messages or a character limit | Short chats where only recent turns matter | Forgets older facts completely |
| Summary | An LLM writes a rolling summary of older messages and you send the summary plus recent messages | Long conversations | Costs an extra LLM call, and the summary may lose details |
| Vector recall | Embed old snippets, then retrieve the relevant ones for the current question | Very long histories with facts you may need later | Needs an embedding model and a vector database |

The token rule of thumb for windows: tokens are roughly the number of characters divided by 4. For example, 400 characters is about 100 tokens.

## Quick facts

- MemorySaver keeps checkpoints in the running program's memory, which is good for prototyping and tests. Everything is lost when the program stops. A database-backed checkpointer would survive restarts.
- add_messages appends messages instead of overwriting the list.
- app.stream returns the state step by step, so chat apps feel more responsive.
- Example: a support bot saves each customer's conversation under their account ID as the thread ID, so one customer never sees another's history.

## Common mistakes

| Mistake | Fix |
| --- | --- |
| Calling invoke without a thread ID when the graph has a checkpointer | Always pass {"configurable": {"thread_id": "..."}} |
| Using a plain list for messages without add_messages | Use Annotated[list, add_messages] so messages are appended |
| Sending the entire history to the LLM forever | Trim old messages or add a summarizing node once the list gets long |
| Reusing one thread ID for different users | Use one thread ID per user or session |

## Recap

Compile the graph with a checkpointer and call it with a thread ID, and each thread keeps its own saved conversation. A scratchpad is just a state key for working notes. Window, summary and vector recall are three ways to stop the history from growing too large.
