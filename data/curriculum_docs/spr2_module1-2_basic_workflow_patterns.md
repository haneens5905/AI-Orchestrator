# Sprint 2, Module 1, Part 2: Basic Workflow Patterns Using LangGraph

Instead of asking one giant prompt to plan, write and format everything at once, you split the job into small nodes in a graph. Each node does one narrow task and reads and writes a shared state. The way you connect the nodes gives you the standard workflow patterns: sequential, parallel, routing, orchestrator-worker and evaluator-optimizer.

## Why it matters

One big prompt that has to plan, draft and format at the same time gets worse as the output gets longer: the quality drops and the model starts making things up. Splitting the work into a graph gives you isolated failures (you know which node caused a problem), quality gates (a node can check another node's work before the user sees it), and speed and cost savings (independent tasks can run in parallel).

## Key terms

- StateGraph: holds your state, nodes and edges, and compiles them into a runnable app.
- Prompt chaining: breaking a big task into several small LLM calls, where each output feeds the next prompt.
- Conditional edge: a fork that picks the next node while the graph is running, based on a router function or a state value.
- Evaluator-optimizer: a generator node and an evaluator node in a loop. The evaluator criticizes the draft, the generator improves it, and this repeats until the draft is good enough or a limit is reached.
- Orchestrator-worker: a central planner LLM splits a request into subtasks, hands each one to a specialist worker, then combines the results.
- LLM-as-a-judge: using an LLM to score another model's output against a written rubric.

## The five patterns in plain words

| Pattern | Shape | Example |
| --- | --- | --- |
| Sequential (prompt chaining) | A, then B, then C | Write an outline, then write the article from it, then format it |
| Parallel | A and B run at the same time, then results are combined | Summarize three documents at once |
| Routing | A fork: a classifier picks one path | Complaint goes to one handler, product question to another |
| Orchestrator-worker | A planner splits the job and sends pieces to workers | A report with five sections, each written by a different worker |
| Evaluator-optimizer | A loop: generate, evaluate, improve, repeat | Draft an answer, have a judge review it, revise |

## The five steps (same as before)

1. Define the state: a TypedDict with every variable the nodes share.
2. Write a function for each node. It takes the state and returns a dictionary of changes.
3. Create the StateGraph and register each node with add_node().
4. Draw the edges: add_edge() for fixed arrows, add_conditional_edges() for forks and loops.
5. Call compile(), then invoke() with the starting state.

## Pattern 1: Routing (dynamic routing with conditional edges)

Goal: look at what the user asked and send it to the right handler.

```mermaid
flowchart TD
    S([Start]) --> C[LLM Intent Classifier]
    C --> D{Route Decision}
    D -->|FAQ| F[Handle FAQ]
    D -->|Complaint| M[Handle Complaint]
    D -->|Product| P[Handle Product]
    F --> E([End])
    M --> E
    P --> E
```

```py
from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

class RouterSchema(BaseModel):
    route: Literal["faq", "complaint", "product"] = Field(description="Classified query type")

class GraphState(TypedDict):
    query: str
    decision: str
    response: str

def route_intent(state: GraphState):
    # Simulated structured classifier output
    q = state["query"].lower()
    decision = "complaint" if "refund" in q else "product"
    return {"decision": decision}

def handle_complaint(state: GraphState):
    return {"response": "We apologize for the inconvenience and are processing your issue."}

def handle_product(state: GraphState):
    return {"response": "Here are the detailed product specifications for your request."}

def decide_branch(state: GraphState):
    return state["decision"]

workflow = StateGraph(GraphState)
workflow.add_node("router", route_intent)
workflow.add_node("complaint", handle_complaint)
workflow.add_node("product", handle_product)

workflow.add_edge(START, "router")
workflow.add_conditional_edges("router", decide_branch, {"complaint": "complaint", "product": "product"})
workflow.add_edge("complaint", END)
workflow.add_edge("product", END)

app = workflow.compile()
result = app.invoke({"query": "I need a refund for my order", "decision": "", "response": ""})
print(result["response"])
```

What each part does:

- GraphState has three blanks: the user's query, the router's decision and the final response.
- route_intent is a node. It reads the query and writes a decision into the state. Here it is simulated with a keyword check. In a real app an LLM makes this decision.
- decide_branch is the fork rule. It does not decide anything itself: it returns the decision that the router node already wrote, and that text is the name of the next node.
- The dictionary in add_conditional_edges maps each possible decision to a node name.
- Saving the decision in the state is useful because later nodes (and logs) can see why a path was taken. In the first graph (1.1) the fork function made the decision itself. Both styles work.
- RouterSchema is defined but not used in the demo. A real LLM classifier uses with_structured_output(RouterSchema) to force the LLM to answer with one of the allowed labels.

## Pattern 2: Evaluator-optimizer loop with an iteration guard

Goal: generate a draft, have it reviewed, and improve it until it is good enough, with a hard limit so it can never loop forever.

```mermaid
flowchart TD
    S([Start]) --> G[Generator]
    G --> V[Evaluator]
    V --> R{Acceptable, or 3 iterations reached?}
    R -->|Yes: finalize| E([End])
    R -->|No: refine| G
```

```py
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class LoopState(TypedDict):
    draft: str
    critique: str
    iterations: int
    is_acceptable: bool

def generator_node(state: LoopState):
    curr_iter = state.get("iterations", 0) + 1
    draft_text = f"Draft version {curr_iter}"
    if state.get("critique"):
        draft_text += f" addressing: {state['critique']}"
    return {"draft": draft_text, "iterations": curr_iter}

def evaluator_node(state: LoopState):
    passed = state["iterations"] >= 2
    critique = "Needs more detail" if not passed else "Ready"
    return {"is_acceptable": passed, "critique": critique}

def router_decision(state: LoopState):
    if state["is_acceptable"] or state["iterations"] >= 3:
        return "finalize"
    return "refine"

graph = StateGraph(LoopState)
graph.add_node("generator", generator_node)
graph.add_node("evaluator", evaluator_node)

graph.add_edge(START, "generator")
graph.add_edge("generator", "evaluator")
graph.add_conditional_edges("evaluator", router_decision, {"refine": "generator", "finalize": END})

app = graph.compile()
output = app.invoke({"draft": "", "critique": "", "iterations": 0, "is_acceptable": False})
print(f"Finalized after {output['iterations']} iterations: {output['draft']}")
```

What each part does:

- The state holds the current draft, the evaluator's critique, a counter called iterations and a yes/no flag is_acceptable.
- generator_node adds 1 to the counter, writes a new draft, and if there is a critique from last time it mentions it in the draft. In a real app this node calls an LLM.
- evaluator_node is the judge. In the demo it passes the draft once iterations reaches 2. In a real app this is the LLM-as-a-judge, scoring the draft against a rubric.
- router_decision returns "finalize" if the draft is acceptable or the counter reached 3. Otherwise it returns "refine". The mapping sends "refine" back to the generator (this arrow is the loop) and "finalize" to END.
- The iteration guard, `or state["iterations"] >= 3`, is the most important line. If the evaluator never approves, the loop still stops after 3 rounds. Without it, a judge that never says yes would loop forever and burn through the API budget.

Tracing the demo: round 1 writes "Draft version 1", the evaluator says not acceptable ("Needs more detail"), and the router goes back to the generator. Round 2 writes "Draft version 2 addressing: Needs more detail", the evaluator says acceptable, and the router finalizes. The final print is: Finalized after 2 iterations: Draft version 2 addressing: Needs more detail.

## Pattern 3: Orchestrator-worker

Goal: given a report topic, have one step plan the sections, another step write them, and a last step join them into one report.

```mermaid
flowchart TD
    S([START]) --> O[orchestrator: plans the sections]
    O --> W[llm_worker: writes each section]
    W --> Y[synthesizer: joins the sections]
    Y --> E([END])
```

```py
from typing_extensions import TypedDict
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

# The shape of the plan the AI must return
class Section(BaseModel):
    name: str
    description: str

class Plan(BaseModel):
    sections: list[Section]

# The shared state
class State(TypedDict):
    topic: str
    sections: list
    completed_sections: list
    final_report: str

def orchestrator(state: State):
    planner = llm.with_structured_output(Plan)
    response = planner.invoke([
        SystemMessage(content="Generate a plan for the report. List 3-5 logical sections for a clear, professional structure."),
        HumanMessage(content=f"Here is the report topic: {state['topic']}"),
    ])
    print("Report Sections:", response.sections)
    # Store sections as dicts for next step
    return {"sections": [s.dict() for s in response.sections]}

def llm_worker(state: State):
    completed_sections = []
    for section in state["sections"]:
        resp = llm.invoke([
            SystemMessage(content="Write a section of a report in markdown format. Use the section name and description."),
            HumanMessage(content=f"Section Name: {section['name']}\nDescription: {section['description']}"),
        ])
        completed_sections.append(resp.content)
    return {"completed_sections": completed_sections}

def synthesizer(state: State):
    completed = state["completed_sections"]
    completed_report = "\n\n---\n\n".join(completed)
    return {"final_report": completed_report}

graph = StateGraph(State)
graph.add_node("orchestrator", orchestrator)
graph.add_node("llm_worker", llm_worker)
graph.add_node("synthesizer", synthesizer)

graph.add_edge(START, "orchestrator")
graph.add_edge("orchestrator", "llm_worker")
graph.add_edge("llm_worker", "synthesizer")
graph.add_edge("synthesizer", END)

compiled_graph = graph.compile()

state = {
    "topic": "The Future of Artificial Intelligence in Healthcare",
    "sections": [],
    "completed_sections": [],
    "final_report": ""
}

result = compiled_graph.invoke(state)
print(result["final_report"])
```

What each part does:

- Section and Plan are Pydantic forms. A Plan is a list of sections, and each section has a name and a description. They tell the AI exactly what shape its plan must have.
- The orchestrator is the planner. llm.with_structured_output(Plan) makes the AI answer in the Plan shape, so you get a real Python object back instead of free text. It saves the sections in the state as plain dictionaries so the next node can read them with section["name"].
- llm_worker goes through the planned sections, asks the AI to write each one in markdown, and collects the texts in a list. resp.content is the text of each reply.
- The synthesizer does not use the AI. It joins the written sections with a divider line into one report string.
- The edges are a straight line. The "orchestrator-worker" part is that the plan is decided by the AI at run time: the number and names of the sections are not hard-coded.
- temperature=0.0 keeps the planning stable. .dict() still works but newer Pydantic versions prefer .model_dump().
- llm.with_structured_output(SomeModel) is the tool for getting a validated Python object instead of text, for example an intent classifier with a Literal label or a judge's score.

## Quick facts

- Splitting a big prompt into nodes prevents the quality loss that happens when the context gets saturated.
- Use temperature 0 for routing and evaluator nodes, so the decision is the same every time.
- Without an explicit iteration limit, an evaluator-optimizer loop can run forever and exhaust your token budget.
- LangGraph can run nodes in parallel when several nodes leave the same upstream node. If two parallel nodes write to the same state key, a reducer is needed to merge the results.

## Common mistakes

| Mistake | Fix |
| --- | --- |
| No hard iteration limit in an evaluator-optimizer loop | Keep a counter in the state and add a fallback exit, for example stop after 3 rounds |
| A node returns a plain string | Return a dictionary whose keys exist in the TypedDict |
| Letting free text from an LLM decide the route | Force a structured answer with a Pydantic model and Literal labels so only valid routes are possible |
| Using an expensive LLM judge for simple format checks | Check the format with Pydantic or plain Python first, and only send valid output to the LLM judge for quality review |

## Recap

Split big LLM jobs into small nodes that share one state. Routing sends a request down the right path with a conditional edge. The evaluator-optimizer loop generates, judges and refines, and always has a counter that forces it to stop.
