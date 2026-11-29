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

    # Advisor: agentic RAG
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