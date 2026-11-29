from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Sprint 2 (LangGraph StateGraph): the global state, the 'order slip'
    shared by the Orchestrator, the Advisor and the Assessor.

    messages uses add_messages, so every node appends to the conversation
    (HumanMessage, AIMessage, ToolMessage) and nothing is overwritten."""

    # conversation
    messages: Annotated[list, add_messages]
    learner_id: str
    intent: str
    message_log: list

    # Advisor: agentic RAG
    quality: str
    search_query: str
    context: str
    sources: list
    search_attempts: int
    context_ok: bool

    # Advisor: placement and human approval
    recommendation: str
    target_employer: str
    needs_approval: bool

    # Assessor: grading and evaluator-optimizer loop
    task: str
    code: str
    run_output: str
    grade: dict
    judge_feedback: str
    judge_ok: bool
    iterations: int

    # the final text shown to the student
    final_answer: str


def last_user_text(state) -> str:
    """Return the text of the newest HumanMessage."""
    for message in reversed(state["messages"]):
        if message.type == "human":
            return message.content
    return ""


# ---------------------------------------------------------------
# Sprint 2, module 4.2: A2A-style messages between the agents
# ---------------------------------------------------------------
class A2AMessage(TypedDict):
    """A labeled envelope: who sent it, who gets it, the job, the kind, the text."""
    sender: str
    recipient: str
    task: str
    message_type: str
    content: str


def create_a2a_message(sender, recipient, task, msg_type, content):
    """Build one A2A message and print a short log line, so every hop can be traced."""
    print(f"[A2A] {sender} -> {recipient} | task: {task} | type: {msg_type}")
    return {
        "sender": sender,
        "recipient": recipient,
        "task": task,
        "message_type": msg_type,
        "content": content,
    }


def add_log(state, sender, recipient, task, msg_type, content):
    """Return the message log of this request with one new message added."""
    message = create_a2a_message(sender, recipient, task, msg_type, content)
    return state.get("message_log", []) + [message]