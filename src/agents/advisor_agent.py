import json
import re

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, SystemMessage
from langchain.agents import create_agent
from langgraph.graph import END
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from src.config import MAX_SEARCHES, TIER1_PARTNERS, get_llm, log
from src.state import add_log, last_user_text
from src.tools.db_queries import run_sql_query, sql_tool
from src.tools.rag_retriever import search_docs

load_dotenv()

SYSTEM_PROMPT = (
    "You are the Sprints career advisor. "
    "Use the LearnerDatabase tool to answer questions about learners. "
    "The table is learners. Columns: learner_id, name, bootcamp_track, "
    "completed_modules, python_assignment_score, target_salary_egp, "
    "preferred_employers, readiness_status. "
    "Only use facts that the tool returns. "
    "If the tool returns unable_to_verify, say you cannot verify it. "
    "Never invent learners, scores, salaries or employers."
)


# ---------------------------------------------------------------
# Sprint 1: the simple ReAct agent with the SQL tool
# ---------------------------------------------------------------
def build_sql_agent(learner_id=""):
    """Sprint 1 (ReAct agent): an agent that uses the SQL tool.
    Same loop as the course: Thought, Action, Observation, repeat."""
    prompt = SYSTEM_PROMPT
    if learner_id:
        prompt = prompt + f" The student asking is learner {learner_id}."
    return create_agent(get_llm(), [sql_tool], system_prompt=prompt)


def ask(agent, question):
    """Run the agent and print every step, like verbose=True in the course."""
    result = agent.invoke({"messages": [("user", question)]})
    for message in result["messages"]:
        message.pretty_print()
    return result["messages"][-1].content


# ---------------------------------------------------------------
# Sprint 2, requirement 7: Agentic RAG with self-reflection
# ---------------------------------------------------------------
class Reflection(BaseModel):
    sufficient: bool = Field(description="True if the context has enough to answer the question")
    reason: str = Field(description="one short sentence explaining the decision")


def check_context(question, context):
    """Self-reflection: ask the LLM if the retrieved text can answer the question."""
    judge = get_llm().with_structured_output(Reflection)
    result = judge.invoke(
        "You check search results.\n"
        f"Question: {question}\n"
        f"Retrieved text:\n{context}\n"
        "Does the retrieved text contain enough information to answer the question?"
    )
    return result.sufficient, result.reason


def rewrite_query(question, old_query, context):
    """Reformulate the search query so the next search finds better chunks."""
    reply = get_llm().invoke(
        "The search below did not find enough to answer the question.\n"
        f"Question: {question}\n"
        f"Old search query: {old_query}\n"
        "Write one better, short search query using different key words. "
        "Reply with the query only."
    )
    return reply.content.strip()


def write_answer(question, context):
    """Answer only from the retrieved curriculum text."""
    reply = get_llm().invoke(
        "You are a Sprints curriculum advisor. Answer the student's question "
        "using ONLY the curriculum text below. Keep it short and simple. "
        "If the text does not contain the answer, say you could not find it.\n"
        f"Curriculum text:\n{context}\n"
        f"Question: {question}"
    )
    return reply.content


def advisor_analyze(state):
    """Node (module 3.2): is the question clear enough? Fewer than 3 words = vague."""
    quality = "vague" if len(last_user_text(state).split()) < 3 else "good"
    log("advisor_analyze", f"question quality: {quality}")
    return {"quality": quality}


def after_analyze(state):
    """Conditional edge: vague questions go to clarify, good ones go to retrieve."""
    if state["quality"] == "vague":
        return "clarify"
    return "retrieve"


def advisor_clarify(state):
    """Node: ask the student for more detail instead of searching with a vague question."""
    text = ("Your question is a bit short. Please tell me more, for example "
            "which module or concept you mean.")
    log("advisor_clarify", "asked the student for more detail")
    return {
        "messages": [AIMessage(content=text)], "final_answer": text,
        "message_log": add_log(state, "advisor", "orchestrator", "clarify", "result", text),
    }


def advisor_retrieve(state):
    """Node: search ChromaDB for the closest chunks."""
    question = last_user_text(state)
    query = state.get("search_query") or question
    attempts = state.get("search_attempts", 0) + 1
    try:
        results, ms = search_docs(query)
    except Exception as e:
        log("advisor_retrieve", f"search failed: {e}")
        return {"context": "", "sources": [], "search_attempts": attempts}

    context = "\n\n".join(doc.page_content for doc in results)
    sources = sorted({doc.metadata["source"] for doc in results})
    log("advisor_retrieve", f"search {attempts} took {ms:.0f} ms | query: {query}")
    return {"context": context, "sources": sources, "search_attempts": attempts, "search_query": query}


def advisor_reflect(state):
    """Node: self-reflection. Is the context good enough?"""
    if not state["context"]:
        log("advisor_reflect", "no context found")
        return {"context_ok": False}
    ok, reason = check_context(last_user_text(state), state["context"])
    log("advisor_reflect", f"context sufficient = {ok} ({reason})")
    return {"context_ok": ok}


def after_reflect(state):
    """Conditional edge: answer, or reformulate and search again (max searches)."""
    if state["context_ok"] or state["search_attempts"] >= MAX_SEARCHES:
        return "answer"
    return "reformulate"


def advisor_reformulate(state):
    """Node: write a new search query."""
    new_query = rewrite_query(last_user_text(state), state["search_query"], state["context"])
    log("advisor_reformulate", f"new query: {new_query}")
    return {"search_query": new_query}


def advisor_answer(state):
    """Node: write the final curriculum answer, or say it could not be verified."""
    if not state["context_ok"]:
        text = ("Unable to verify: I could not find enough information about this "
                "in the curriculum notes, so I will not guess.")
    else:
        text = write_answer(last_user_text(state), state["context"])
        text = text + "\n\nSources: " + ", ".join(state["sources"])
    log("advisor_answer", "answer ready")
    return {
        "messages": [AIMessage(content=text)], "final_answer": text,
        "message_log": add_log(state, "advisor", "orchestrator", "curriculum_answer", "result", text),
    }


# ---------------------------------------------------------------
# Sprint 2, module 2.1: the agent-tool loop for learner questions
# agent node -> should_continue -> tools node -> back to the agent
# ---------------------------------------------------------------
learner_tools = ToolNode([sql_tool])


def learner_agent(state):
    """Node: the LLM (with the SQL tool bound) decides to answer or to ask for the tool."""
    prompt = SYSTEM_PROMPT
    if state.get("learner_id"):
        prompt = prompt + f" The student asking is learner {state['learner_id']}."
    try:
        llm_with_tools = get_llm().bind_tools([sql_tool])
        response = llm_with_tools.invoke([SystemMessage(content=prompt)] + state["messages"])
    except Exception as e:
        response = AIMessage(content=f"Unable to verify: {e}")
    return {"messages": [response]}


def should_continue(state):
    """Conditional edge: tool requested -> tools node, otherwise finish."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "finish"


def learner_finish(state):
    """Node: save the last AI message as the final answer."""
    log("learner_finish", "ReAct loop finished")
    text = state["messages"][-1].content
    return {
        "final_answer": text,
        "message_log": add_log(state, "advisor", "orchestrator", "learner_info", "result", text),
    }


# ---------------------------------------------------------------
# Sprint 2, requirement 9: placement recommendation + human approval
# ---------------------------------------------------------------
def get_learner_record(learner_id):
    """Read one learner from the database with the SQL tool (no guessing)."""
    if not re.fullmatch(r"SPR-\d+", learner_id or ""):
        return {"status": "unable_to_verify", "reason": "invalid learner id"}
    query = (
        "SELECT name, bootcamp_track, completed_modules, python_assignment_score, "
        "target_salary_egp, preferred_employers, readiness_status "
        f"FROM learners WHERE learner_id = '{learner_id}'"
    )
    result = json.loads(run_sql_query(query))
    if result["status"] != "ok":
        return result
    if len(result["rows"]) == 0:
        return {"status": "unable_to_verify", "reason": "learner not found"}
    return {"status": "ok", "record": result["rows"][0]}


def write_recommendation(record, employer):
    """The LLM writes the message, but only from the database facts."""
    facts = json.dumps(record)
    reply = get_llm().invoke(
        "Write a short placement recommendation for this learner. "
        "Use ONLY these database facts. Do not add any qualification, skill "
        "or detail that is not in the facts.\n"
        f"Facts: {facts}\n"
        f"Recommended employer: {employer}"
    )
    return reply.content


def advisor_placement(state):
    """Node: build a placement recommendation from the database record."""
    found = get_learner_record(state.get("learner_id", ""))
    if found["status"] != "ok":
        text = f"Unable to verify: {found['reason']}"
        return {
            "messages": [AIMessage(content=text)], "final_answer": text, "needs_approval": False,
            "message_log": add_log(state, "advisor", "orchestrator", "placement", "result", text),
        }

    record = found["record"]
    if record["readiness_status"] != "Ready for Placement":
        text = (f"{record['name']} is not ready for placement yet "
                f"(status: {record['readiness_status']}, completed modules: "
                f"{record['completed_modules']}).")
        log("advisor_placement", "learner not ready, no recommendation")
        return {
            "messages": [AIMessage(content=text)], "final_answer": text, "needs_approval": False,
            "message_log": add_log(state, "advisor", "orchestrator", "placement", "result", text),
        }

    employer = record["preferred_employers"].split(",")[0].strip()
    recommendation = write_recommendation(record, employer)
    needs_approval = employer in TIER1_PARTNERS
    log("advisor_placement", f"recommend {employer}, needs human approval = {needs_approval}")

    if needs_approval:
        return {
            "recommendation": recommendation, "target_employer": employer, "needs_approval": True,
            "message_log": add_log(state, "advisor", "human_reviewer", "approve_placement",
                                   "approval_request", recommendation),
        }
    return {
        "recommendation": recommendation, "target_employer": employer, "needs_approval": False,
        "messages": [AIMessage(content=recommendation)], "final_answer": recommendation,
        "message_log": add_log(state, "advisor", "orchestrator", "placement", "result", recommendation),
    }


def after_placement(state):
    """Conditional edge: tier-1 partner means a human must approve first."""
    if state["needs_approval"]:
        return "approval"
    return "done"


def human_approval(state):
    """Node: pause the graph and wait for a human (LangGraph interrupt)."""
    decision = interrupt({
        "learner_id": state.get("learner_id", ""),
        "employer": state["target_employer"],
        "recommendation": state["recommendation"],
        "question": "Approve this placement recommendation? (yes/no)",
    })
    approved = str(decision).strip().lower() in ["yes", "y", "approve", "approved", "true"]
    log("human_approval", f"human decision: {decision} -> approved = {approved}")
    if approved:
        text = state["recommendation"] + "\n\n(Approved by a human advisor.)"
    else:
        text = ("This placement recommendation was not approved by a human advisor, "
                "so it was not sent.")
    return {
        "messages": [AIMessage(content=text)], "final_answer": text,
        "message_log": add_log(state, "human_reviewer", "orchestrator", "approve_placement",
                               "approval_decision", f"{decision} -> approved = {approved}"),
    }