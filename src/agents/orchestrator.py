from typing import Literal

from pydantic import BaseModel, Field
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from src.agents.advisor_agent import (
    advisor_analyze, advisor_answer, advisor_clarify, advisor_placement, advisor_reflect, advisor_reformulate,
    advisor_retrieve, after_analyze, after_placement, after_reflect, human_approval,
    learner_agent, learner_finish, learner_tools, should_continue,
)
from src.agents.assessor_agent import (
    after_grade, after_judge, assessor_finalize, assessor_grade, assessor_judge,
)
from src.config import get_llm, log
from src.state import AgentState, create_a2a_message, last_user_text


# ---------------------------------------------------------------
# Sprint 2, requirement 5: the Orchestrator routes by intent
# ---------------------------------------------------------------
class RouteSchema(BaseModel):
    intent: Literal["curriculum", "learner_info", "placement", "grading"] = Field(
        description="the type of the student's request"
    )


def classify_intent(question, has_code):
    """The LLM picks one label. Pydantic makes sure it is one of the four."""
    classifier = get_llm().with_structured_output(RouteSchema)
    result = classifier.invoke(
        "Classify the student's message into exactly one intent.\n"
        "curriculum = a question about the course material or concepts.\n"
        "learner_info = a question about the student's own record "
        "(scores, modules, salary target, preferred employers, status).\n"
        "placement = asking which company to apply to or for a placement recommendation.\n"
        "grading = asking to grade or check submitted Python code.\n"
        f"The student attached code: {has_code}\n"
        f"Message: {question}"
    )
    return result.intent


def orchestrator_node(state):
    """Node: decide the intent and reset the per-request values.
    The conversation messages are kept by the checkpointer (one thread per student)."""
    question = last_user_text(state)
    intent = classify_intent(question, bool(state.get("code")))
    log("orchestrator", f"learner {state.get('learner_id', '?')} -> intent: {intent}")
    worker = "assessor" if intent == "grading" else "advisor"
    first_message = create_a2a_message("orchestrator", worker, intent, "routing_request", question)
    return {
        "intent": intent, "message_log": [first_message], "quality": "",
        "search_query": "", "context": "", "sources": [], "search_attempts": 0, "context_ok": False,
        "recommendation": "", "target_employer": "", "needs_approval": False,
        "run_output": "", "grade": {}, "judge_feedback": "", "judge_ok": False, "iterations": 0,
        "final_answer": "",
    }


def route_by_intent(state):
    """Conditional edge: send the request to the right worker."""
    return state["intent"]


def build_graph():
    """Sprint 2 (LangGraph orchestration): one StateGraph for the whole system.

    Orchestrator -> Advisor (curriculum RAG, learner info, placement + HITL)
                 -> Assessor (grade, judge, refine, finalize)
    MemorySaver keeps one conversation per thread id (the learner id)."""
    builder = StateGraph(AgentState)

    builder.add_node("orchestrator", orchestrator_node)

    builder.add_node("advisor_analyze", advisor_analyze)
    builder.add_node("advisor_clarify", advisor_clarify)
    builder.add_node("advisor_retrieve", advisor_retrieve)
    builder.add_node("advisor_reflect", advisor_reflect)
    builder.add_node("advisor_reformulate", advisor_reformulate)
    builder.add_node("advisor_answer", advisor_answer)
    builder.add_node("learner_agent", learner_agent)
    builder.add_node("learner_tools", learner_tools)
    builder.add_node("learner_finish", learner_finish)
    builder.add_node("advisor_placement", advisor_placement)
    builder.add_node("human_approval", human_approval)

    builder.add_node("assessor_grade", assessor_grade)
    builder.add_node("assessor_judge", assessor_judge)
    builder.add_node("assessor_finalize", assessor_finalize)

    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges(
        "orchestrator",
        route_by_intent,
        {
            "curriculum": "advisor_analyze",
            "learner_info": "learner_agent",
            "placement": "advisor_placement",
            "grading": "assessor_grade",
        },
    )

    # Advisor: analyze the question, then the agentic RAG loop
    builder.add_conditional_edges(
        "advisor_analyze", after_analyze,
        {"clarify": "advisor_clarify", "retrieve": "advisor_retrieve"},
    )
    builder.add_edge("advisor_clarify", END)
    builder.add_edge("advisor_retrieve", "advisor_reflect")
    builder.add_conditional_edges(
        "advisor_reflect", after_reflect,
        {"answer": "advisor_answer", "reformulate": "advisor_reformulate"},
    )
    builder.add_edge("advisor_reformulate", "advisor_retrieve")
    builder.add_edge("advisor_answer", END)

    # Advisor: learner info and placement with human approval
    builder.add_conditional_edges(
        "learner_agent", should_continue,
        {"tools": "learner_tools", "finish": "learner_finish"},
    )
    builder.add_edge("learner_tools", "learner_agent")
    builder.add_edge("learner_finish", END)
    builder.add_conditional_edges(
        "advisor_placement", after_placement,
        {"approval": "human_approval", "done": END},
    )
    builder.add_edge("human_approval", END)

    # Assessor: evaluator-optimizer loop
    builder.add_conditional_edges(
        "assessor_grade", after_grade,
        {"judge": "assessor_judge", "done": END},
    )
    builder.add_conditional_edges(
        "assessor_judge", after_judge,
        {"refine": "assessor_grade", "finalize": "assessor_finalize"},
    )
    builder.add_edge("assessor_finalize", END)

    return builder.compile(checkpointer=MemorySaver())