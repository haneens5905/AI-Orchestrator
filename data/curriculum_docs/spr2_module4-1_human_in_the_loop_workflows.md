# Sprint 2, Module 4, Part 1: Human-in-the-Loop Workflows

Human-in-the-loop (HITL) means the AI does not have the last word on risky decisions. The graph pauses at a checkpoint, shows a human what it is about to do, waits for approval, and then continues from exactly where it stopped. In LangGraph this uses interrupt to pause and a checkpointer (MemorySaver) with a thread ID to remember the paused state.

## Why it matters

LLMs make mistakes, and in some domains one mistake is very costly: money, health or a job placement. A human gate stops an error before it reaches the user. It also gives you a record of human decisions that can be used later to improve the system.

## Key terms

- Pre-publish gate: a step where a human must approve, edit or reject something before it is released. Typical reviewer actions: approve, reject, or send back for regeneration.
- Escalation fallback: an automatic rule that hands the case to a human when the AI is too risky or not confident enough.
- Labeling station: a step where humans correct or label AI outputs, so you collect good data for improving the model later.
- Graph interrupt: a pause. The graph stops at a node and waits until a human gives input.
- Memory checkpointer: the saved snapshot of the state (MemorySaver). It is what lets the paused graph continue later.
- Thread ID: the name of the conversation or case. You must use the same one to resume.

## The escalation rule

Escalate to a human if the risk is above the allowed level, or the confidence is below the required level. Both parts matter. A confident but risky decision needs a human. A low-risk decision the AI is unsure about also needs a human.

## The flow

```mermaid
flowchart TD
    S([START]) --> A[AI produces a decision with a risk score and a confidence score]
    A --> D{Risk too high or confidence too low?}
    D -->|Yes| H[review node: interrupt and wait for a human]
    H --> F[finalize the decision using the human verdict]
    D -->|No| F
    F --> E([END])
```

## The six steps

1. Define the state: task input, the AI's outputs (score, confidence), an escalation flag and a slot for the human's decision.
2. Write the evaluation node and a router that checks the thresholds.
3. Put an interrupt(...) call inside the human-review node. It pauses the graph and shows the human the relevant data.
4. Compile the graph with a MemorySaver so the paused state is saved under the thread ID.
5. Run the graph with a thread ID. It runs until it hits the interrupt, then stops.
6. When the human decides, run the graph again with the same thread ID and the human's answer. It continues to the end.

## Demo 1: the escalation router

```py
def check_escalation_router(state: dict) -> str:
    risk_score = state.get("risk_score", 0.0)
    confidence = state.get("confidence", 1.0)
    risk_threshold = state.get("risk_threshold", 0.60)
    confidence_threshold = 0.70

    # Trigger human intervention if risk is too high or certainty is too low
    if risk_score > risk_threshold or confidence < confidence_threshold:
        return "escalate_to_human"
    return "finalize_decision"
```

- It reads the risk score and the confidence from the state. If a value is missing, it uses a safe default (risk 0, confidence 1), which means "no escalation". In a high-stakes system you may prefer to escalate when the scores are missing.
- The risk threshold is 0.60 unless the state says otherwise. The confidence threshold is fixed at 0.70.
- It returns the name of the next node, like every router.

| Risk | Confidence | Result |
| --- | --- | --- |
| 0.90 | 0.50 | escalate_to_human (risk too high) |
| 0.20 | 0.90 | finalize_decision |
| 0.50 | 0.60 | escalate_to_human (confidence too low) |

## Demo 2: interrupt and resume

```py
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

class PipelineState(TypedDict):
    content: str
    human_approved: bool

def review_node(state: PipelineState) -> dict:
    # Interrupt execution and surface data for human evaluation
    decision = interrupt({"prompt": "Review content", "content": state["content"]})
    return {"human_approved": decision.get("approved", False)}

builder = StateGraph(PipelineState)
builder.add_node("review", review_node)
builder.set_entry_point("review")
builder.add_edge("review", END)

checkpointer = MemorySaver()
app = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "session-001"}}
# Initial run halts at the interrupt node
app.invoke({"content": "Draft announcement text", "human_approved": False}, config)

# Workflow resumes on the same thread after human input is provided
resumed_result = app.invoke({"approved": True}, config)
print(resumed_result)
```

- review_node calls interrupt({...}). This stops the whole graph and hands the dictionary inside to the outside world, so a human can see it. The value that comes back from interrupt(...) is the human's answer.
- MemorySaver is required. Without a checkpointer there is nowhere to keep the paused state.
- The first invoke runs until the interrupt and stops there. The thread ID names that paused run.

Careful with the resume step. In the code above, the second call passes a plain dictionary. In current LangGraph, you resume a paused graph by passing a Command object with the human's answer, and that answer becomes the return value of interrupt(). The plain dictionary style is older and may not resume the pause. Use the version below and test it in your LangGraph version.

```py
from langgraph.types import Command, interrupt

# ... same state, review_node, builder and app as above ...

config = {"configurable": {"thread_id": "session-001"}}

# 1. first run: stops at the interrupt
app.invoke({"content": "Draft announcement text", "human_approved": False}, config)

# 2. the human decides, and we resume the SAME thread with their answer
resumed_result = app.invoke(Command(resume={"approved": True}), config)
print(resumed_result)
```

- Command(resume=...) is how the human's answer gets back into the paused node. The value inside is exactly what interrupt() returns.
- You must use the same thread_id. A different one is a different conversation with no pause to resume.
- When the graph resumes, the paused node starts over from its first line, and this time interrupt() returns the human's answer instead of pausing. So do not put anything with side effects (sending an email, writing to a database) before the interrupt() call in the same node, or it will happen twice.

## Quick facts

- HITL is essential where mistakes are not acceptable: healthcare, defense, financial compliance.
- Checkpointers keep the paused state, so the human review can take minutes or days. MemorySaver keeps it in the program's memory, so a paused review is lost if the program stops. Reviews that take days need a checkpointer that saves to disk or a database.
- A pre-publish gate usually offers three actions: approve, reject, or send back for regeneration.
- Human corrections collected at a labeling station make good training data for improving the model later.

## Common mistakes

| Mistake | Fix |
| --- | --- |
| Resuming with a different thread ID than the first run | Use the identical thread_id so the saved state can be found |
| Returning the whole state from the review node | Return only the keys that changed |
| An escalation check that only looks at risk | Check both high risk and low confidence |
| Trusting whatever the human types | Validate the reply against allowed values, such as approve, reject or revise |

## Recap

HITL adds a human checkpoint to an agent. A router decides which cases need a human, interrupt pauses the graph, the checkpointer and thread ID remember where it stopped, and the human's answer resumes it. Always use the same thread ID, and do not put side effects before the interrupt.
