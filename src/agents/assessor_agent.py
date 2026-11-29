import json
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.output_parsers import OutputFixingParser

from src.config import MAX_ITERATIONS, get_llm, log
from src.state import add_log, last_user_text
from src.tools.code_repl import run_python_code

load_dotenv()


# ---------------------------------------------------------------
# Sprint 1: Pydantic grading format, prompt template, REPL tool
# ---------------------------------------------------------------
class GradeResult(BaseModel):
    """Sprint 1 (Pydantic parsers): the form the Assessor must fill in."""
    score: int = Field(ge=0, le=100, description="grade from 0 to 100")
    feedback_points: list[str] = Field(
        description="short points on what is good or what must be fixed"
    )
    pass_status: Literal["pass", "fail"] = Field(
        description="pass if the score is 60 or more, otherwise fail"
    )


def build_grading_chain():
    """Sprint 1 (prompt templates + output parsers): prompt -> llm -> safe parser."""
    llm = get_llm()
    base_parser = PydanticOutputParser(pydantic_object=GradeResult)
    safe_parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)

    prompt = PromptTemplate(
        template=(
            "You are a strict Python teacher. Grade the student's code.\n"
            "Task: {task}\n"
            "Student code:\n{code}\n"
            "Program output or error:\n{run_output}\n"
            "Feedback from the reviewer on your previous grade (none on the first try): "
            "{previous_feedback}\n"
            "{format_instructions}"
        ),
        input_variables=["task", "code", "run_output", "previous_feedback"],
        partial_variables={"format_instructions": base_parser.get_format_instructions()},
    )
    return prompt | llm | safe_parser


def make_run_output(run_result: dict) -> str:
    """Turn the REPL result into plain text for the grading prompt."""
    if run_result["status"] == "blocked":
        return "The code was blocked for safety: " + run_result["reason"]
    if run_result["status"] == "error":
        return "Printed: " + run_result["stdout"] + "\nError: " + run_result["stderr"]
    return "Printed: " + run_result["stdout"]


def grade_submission(task: str, code: str, previous_feedback: str = "none") -> dict:
    """Sprint 1 (REPL tool + Pydantic parser): run the student's code safely,
    then grade it. Returns 'unable_to_verify' if the tools fail."""
    run_result = json.loads(run_python_code(code))

    if run_result["status"] == "unable_to_verify":
        return {"status": "unable_to_verify", "reason": run_result["reason"]}

    run_output = make_run_output(run_result)
    try:
        chain = build_grading_chain()
        grade = chain.invoke({
            "task": task, "code": code,
            "run_output": run_output, "previous_feedback": previous_feedback,
        })
    except Exception as e:
        return {"status": "unable_to_verify", "reason": str(e)}

    return {"status": "ok", "grade": grade.model_dump(), "run_output": run_output}


# ---------------------------------------------------------------
# Sprint 2, requirement 8: Evaluator-Optimizer with an LLM as a Judge
# ---------------------------------------------------------------
RUBRIC = (
    "1. If the code crashed, was blocked, or printed a wrong result, the score must be below 60.\n"
    "2. If the code printed the correct result for the task, the score must be 60 or more.\n"
    "3. Every feedback point must refer to something in this code or its output.\n"
    "4. The feedback must not invent errors that are not in the code or the output."
)


class JudgeResult(BaseModel):
    explanation: str = Field(description="check each rule one by one, in one or two sentences")
    rule_broken: bool = Field(description="True only if at least one rule is clearly broken, otherwise False")
    fix: str = Field(description="what to change in the grade if a rule is broken, otherwise 'ok'")


def check_format(grade):
    """Simple check in plain Python (no LLM needed): does pass_status match the score?"""
    expected = "pass" if grade["score"] >= 60 else "fail"
    if grade["pass_status"] != expected:
        return False, f"pass_status must be '{expected}' for a score of {grade['score']}"
    return True, "ok"


def judge_grade(task, code, run_output, grade):
    """LLM as a Judge: check the grade against the rubric.
    The format check runs first in Python, and only a valid grade goes to the LLM judge."""
    format_ok, format_feedback = check_format(grade)
    if not format_ok:
        return False, format_feedback

    judge = get_llm().with_structured_output(JudgeResult)
    result = judge.invoke(
        "You are a judge. Check another teacher's grade against the rubric below.\n"
        "Check the grade rule by rule. A score that follows the rules is NOT a problem, "
        "so do not mark it as broken. Only say rule_broken is True if you can name a rule "
        "that the grade clearly breaks.\n"
        f"Rubric:\n{RUBRIC}\n\n"
        f"Task: {task}\n"
        f"Student code:\n{code}\n"
        f"Program output or error:\n{run_output}\n"
        f"The grade to check: {json.dumps(grade)}"
    )
    return (not result.rule_broken), result.fix


def assessor_grade(state):
    """Node (generator): run the code in the sandbox and grade it."""
    iterations = state.get("iterations", 0) + 1
    previous = state.get("judge_feedback") or "none"
    log("assessor_grade", f"grading, iteration {iterations}")

    outcome = grade_submission(state["task"], state["code"], previous)
    if outcome["status"] != "ok":
        text = f"Unable to verify: {outcome['reason']}"
        log("assessor_grade", text)
        return {"grade": {}, "iterations": iterations,
                "messages": [AIMessage(content=text)], "final_answer": text,
                "message_log": add_log(state, "assessor", "orchestrator", "grade_code", "result", text)}

    log("assessor_grade", f"score {outcome['grade']['score']}, {outcome['grade']['pass_status']}")
    return {"grade": outcome["grade"], "run_output": outcome["run_output"], "iterations": iterations}


def after_grade(state):
    """Conditional edge: no grade means a tool failed, so stop. Otherwise judge it."""
    if not state["grade"]:
        return "done"
    return "judge"


def assessor_judge(state):
    """Node (evaluator): the LLM as a Judge checks the grade."""
    try:
        approved, feedback = judge_grade(
            state["task"], state["code"], state["run_output"], state["grade"]
        )
    except Exception as e:
        log("assessor_judge", f"judge failed: {e}")
        return {"judge_ok": True, "judge_feedback": "judge unavailable"}
    log("assessor_judge", f"approved = {approved} | {feedback}")
    return {
        "judge_ok": approved, "judge_feedback": feedback,
        "message_log": add_log(state, "judge", "assessor", "review_grade", "feedback", feedback),
    }


def after_judge(state):
    """Conditional edge: stop when approved OR after the maximum iterations."""
    if state["judge_ok"] or state["iterations"] >= MAX_ITERATIONS:
        return "finalize"
    return "refine"


def assessor_finalize(state):
    """Node: write the final grading message for the student."""
    grade = state["grade"]
    lines = [f"Score: {grade['score']}/100 ({grade['pass_status']})"]
    for point in grade["feedback_points"]:
        lines.append("- " + point)
    if state["judge_ok"]:
        lines.append(f"(Checked by the judge after {state['iterations']} round(s).)")
    else:
        lines.append(f"(Stopped at the maximum of {MAX_ITERATIONS} rounds. "
                     f"Judge note: {state['judge_feedback']})")
    text = "\n".join(lines)
    log("assessor_finalize", f"done after {state['iterations']} iteration(s)")
    return {
        "messages": [AIMessage(content=text)], "final_answer": text,
        "message_log": add_log(state, "assessor", "orchestrator", "grade_code", "result", text),
    }