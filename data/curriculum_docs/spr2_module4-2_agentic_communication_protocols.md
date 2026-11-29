# Sprint 2, Module 4, Part 2: Agentic Communication Protocols

Agentic protocols are agreed formats for how AI systems talk. MCP (Model Context Protocol) standardizes how an agent finds and calls tools that live on a separate server. A2A (Agent-to-Agent) standardizes the messages agents send each other: who is sending, who should receive, what the task is, and the content. Like HTTP for the web, a shared format means the parts can be swapped and combined.

## Why it matters

Without a standard, every connection between an agent and a tool, or between two agents, needs its own custom glue code, which breaks easily. With standard formats you can reuse one tool server with many agents, add a new agent without rewriting the others, and read a log of exactly who said what to whom.

## Key terms

- MCP (Model Context Protocol): a standard for agents to discover and call tools that run on a server.
- A2A (Agent-to-Agent): a standard way for agents to hand tasks to each other using structured messages.
- JSON-RPC: a simple message format in JSON for calling a function on a remote server. MCP uses it.
- Input schema: a description of a tool's inputs (names, types, which are required) so an agent knows how to call it.
- Court pattern (agent negotiation): one agent reviews another agent's work and sends feedback until the result is good enough. This is the evaluator-optimizer loop.
- Conditional edge: the fork that sends a message to a different agent depending on the state.

## The two protocols side by side

| | MCP | A2A |
| --- | --- | --- |
| Connects | An agent and a tool server | One agent and another agent |
| Message format | JSON-RPC | A structured message with sender, recipient, task, type and content |
| Typical use | Web search, database or calculator tools hosted on a server | A router delegating to specialists, a judge reviewing a writer |
| Example | An agent asks the calculator tool to compute 25 * 4 | A router tells the data extractor agent to pull names from a text |

## The five steps

1. Write the tool functions as async functions, with docstrings and error handling.
2. Publish each tool's description and input schema, so agents can discover it.
3. Expose the tools through a JSON-RPC server (handshake, list the tools, run a tool).
4. Define the structure of messages between agents: sender, recipient, task, type and content.
5. Pass the messages between graph nodes with conditional edges, and collect the final results in a shared state.

## The flow

```mermaid
flowchart TD
    S([START]) --> R[router agent]
    R --> D{Which specialist should handle it?}
    D -->|Task type A| X[specialist agent A]
    D -->|Task type B| Y[specialist agent B]
    X --> Z[finalizer: combine the results]
    Y --> Z
    Z --> E([END])
```

Every arrow between agents carries a structured A2A message, so each hop can be logged and audited.

## Demo 1: a tool with an MCP-style schema

```py
import asyncio

async def calculate_expression(expression: str) -> str:
    """Safely evaluate a mathematical expression."""
    # Safe evaluation of basic arithmetic
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        return "Error: Invalid characters"
    return str(eval(expression, {"__builtins__": {}}))

tool_definition = {
    "name": "calculator",
    "description": "Evaluates basic mathematical expressions",
    "input_schema": {
      "type": "object",
      "properties": {
          "expression": {"type": "string", "description": "Math string, e.g. 25 * 4"}
      },
      "required": ["expression"]
    }
}

# Simulated async test execution
result = asyncio.run(calculate_expression("42 * 2"))
print(f"Tool: {tool_definition['name']}, Result: {result}")
```

- async def makes the function asynchronous: while one call waits, the server can handle others. That matters when many agents call tools at the same time.
- The function only allows digits, operators, brackets, dots and spaces. If anything else appears, it returns an error text instead of running it. Then eval(expression, {"__builtins__": {}}) calculates the expression with Python's built-in functions switched off.
- tool_definition is the tool's public description: its name, what it does, and its input schema in JSON Schema form. This is what an agent reads to learn how to call the tool.
- asyncio.run(...) runs the async function once for testing. It prints "Tool: calculator, Result: 84".
- The safety here is weaker than it looks. An expression like 9**9**9**9 uses only allowed characters and can freeze the computer by demanding a gigantic calculation. Do not use this pattern to run untrusted code. Running untrusted code needs a proper sandbox, such as a separate process with a time limit.

## Demo 2: structured agent-to-agent messages

```py
from typing import TypedDict, List

class A2AMessage(TypedDict):
    sender: str
    recipient: str
    task: str
    message_type: str
    content: str

def create_a2a_message(sender: str, recipient: str, task: str, msg_type: str, content: str) -> A2AMessage:
    return {
        "sender": sender,
        "recipient": recipient,
        "task": task,
        "message_type": msg_type,
        "content": content
    }

# Example: Router delegating to Data Extractor
message_log: List[A2AMessage] = []
routing_msg = create_a2a_message(
    sender="router",
    recipient="data_extractor",
    task="extract_entities",
    msg_type="routing_request",
    content="Contact: Jane Doe, Email: jane@example.com"
)
message_log.append(routing_msg)
print("Logged A2A Message:", message_log[0])
```

- A2AMessage is a TypedDict (like a state): a message with five fixed fields. Think of it as a labeled envelope: who it is from, who it is for, what the job is, what kind of message it is, and the text inside.
- create_a2a_message just builds one of these dictionaries, so every message has the same shape.
- message_log is a list that keeps every message. Printing it shows who sent what to whom, which is the audit trail.
- This is a simplified teaching version. The official A2A standard is larger than this five-field envelope. What matters is the idea: agreed fields instead of loose text, so the receiver can parse the message reliably.

## Quick facts

- Agentic protocols do for agents what HTTP did for websites: they give everyone the same rules.
- MCP uses JSON-RPC to format messages and call remote tools.
- A2A covers patterns like handing off tasks in parallel and a judge agent reviewing another agent's work.
- Tools on an MCP server should be async so simultaneous calls do not block each other.
- A missing or vague tool description means the agent cannot tell when to use the tool.
- Example: a web researcher agent gets news through an MCP tool server, sends its facts as A2A messages to a data analyst agent, which sends a structured JSON summary to a report writer agent.

## Common mistakes

| Mistake | Fix |
| --- | --- |
| Registering a tool with a vague or empty description | Say what the tool does, its limits and its arguments, so the agent can choose it correctly |
| Blocking (non-async) functions in a tool server | Use async and await so one slow call does not block the rest |
| Agents passing loose text to each other | Use a fixed structure with sender, recipient, message type and typed content |

## Recap

Agentic protocols standardize communication. MCP lets agents discover and call tools on a server using JSON-RPC and input schemas. A2A-style messages give agents a shared envelope (sender, recipient, task, type, content) so every hop can be parsed and logged. Tools need clear descriptions, and messages need a fixed structure.
