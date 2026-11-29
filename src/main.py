import os
import sys

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.agents.orchestrator import build_graph
from src.tools.db_queries import DB_PATH, create_db
from src.tools.rag_retriever import CHROMA_PATH, build_vector_db, warm_up


def start_up():
    """Prepare the SQLite database and ChromaDB if they do not exist, then warm up search."""
    if not os.path.exists(DB_PATH):
        create_db()
    if not os.path.exists(CHROMA_PATH):
        build_vector_db()
    cold_ms = warm_up()
    print(f"Warm-up search (cold start) took {cold_ms:.0f} ms")


def chat(app, learner_id, text, **extra):
    """Send one student message through the graph.
    If the graph pauses for human approval, ask the human and resume."""
    # one thread per student, and a step limit so an agent can never loop forever
    config = {"configurable": {"thread_id": learner_id}, "recursion_limit": 25}
    saved = app.get_state(config)
    count_before = len(saved.values["messages"]) if saved.values else 0

    print("\n" + "=" * 70)
    print(f"Student {learner_id}: {text}")
    print("=" * 70)

    result = app.invoke(
        {"messages": [HumanMessage(content=text)], "learner_id": learner_id, **extra},
        config=config,
    )

    while "__interrupt__" in result:
        info = result["__interrupt__"][0].value
        print("\n>>> PAUSED: human approval needed")
        print(f">>> Learner: {info['learner_id']} | Employer: {info['employer']}")
        print(f">>> Recommendation: {info['recommendation']}")
        decision = input(">>> Human advisor, approve? (yes/no): ").strip().lower()
        while decision not in ["yes", "no"]:
            decision = input(">>> Please type yes or no: ").strip().lower()
        result = app.invoke(Command(resume=decision), config=config)

    print("\n--- Messages in this run (HumanMessage, AIMessage, ToolMessage) ---")
    for message in result["messages"][count_before:]:
        message.pretty_print()
    print("\n--- A2A message log (who sent what to whom) ---")
    for m in result["message_log"]:
        print(f"{m['sender']} -> {m['recipient']} | {m['task']} | {m['message_type']} | {m['content'][:70]}")
    return result


def run_demo():
    """The three demo scenarios from the client's discovery call."""
    start_up()
    app = build_graph()

    # 1. a student asks a curriculum question (Agentic RAG)
    chat(app, "SPR-1013", "What is the difference between a router chain and a parallel chain?")

    input("\n[Demo] Press Enter for scenario 2 (code grading)...")

    # 2. a student submits code to be graded (REPL sandbox + evaluator-optimizer)
    chat(
        app, "SPR-1013", "Please grade my code",
        task="Write a function add(a, b) that returns the sum, then print add(2, 3).",
        code="def add(a, b):\n    return a - b\nprint(add(2, 3))",
    )

    input("\n[Demo] Press Enter for scenario 3 (human approval)...")

    # 3. placement for a learner whose top choice is Fawry (human approval)
    chat(app, "SPR-1001", "Which company should I apply to?")

    input("\n[Demo] Press Enter for scenario 4 (learner not ready)...")

    # 4. a learner who is not ready yet (no recommendation, no guessing)
    chat(app, "SPR-1007", "Which company should I apply to?")


def run_chat():
    """Type your own questions. Type 'quit' to stop."""
    start_up()
    app = build_graph()
    learner_id = input("Learner id (for example SPR-1001): ").strip()
    while True:
        text = input("\nYou: ").strip()
        if text.lower() == "quit":
            break
        chat(app, learner_id, text)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        run_chat()
    else:
        run_demo()