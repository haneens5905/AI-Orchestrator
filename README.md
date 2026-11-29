# Sprints Multi-Agent AI Career & Assessment Orchestrator

Graduation project for the **Sprints Advanced Agentic AI Program** (AI and Machine Learning Track, Advanced Level).

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white" alt="OpenAI" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/LangGraph-1C3C3C?style=flat-square&logo=langgraph&logoColor=white" alt="LangGraph" />
  <img src="https://img.shields.io/badge/ChromaDB-FF6446?style=flat-square" alt="ChromaDB" />
  <img src="https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white" alt="Pydantic" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
</p>

## Table of contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [How it works](#how-it-works)
4. [Key features](#key-features)
5. [Tech stack](#tech-stack)
6. [Project structure](#project-structure)
7. [Getting started](#getting-started)
8. [Demo scenarios](#demo-scenarios)
9. [Results](#results)
10. [Safety and anti-hallucination design](#safety-and-anti-hallucination-design)
11. [Limitations and assumptions](#limitations-and-assumptions)
12. [Future work](#future-work)
13. [Documentation](#documentation)
14. [Author](#author)

## Overview

Sprints supports thousands of learners with a small student-success team. Three jobs take most of that team's time: answering repeated curriculum questions, grading Python assignments by hand, and matching graduates to hiring partners. The client's main concern is hallucination in career matching, because an invented qualification or a wrong profile sent to an employer destroys trust.

This project is a stateful multi-agent system built as **one LangGraph StateGraph**. An Orchestrator classifies every student message and routes it to a worker agent:

- The **Advisor agent** answers curriculum questions, learner questions and placement requests.
- The **Assessor agent** runs student code in a sandbox and grades it.

Every answer comes from a verified source: the curriculum in ChromaDB, the learner database in SQLite, or the output of the code sandbox. When the system cannot verify something, it says so instead of guessing.

## Architecture

![System architecture](docs/architecture.png)

The Orchestrator is the first node of the graph. It classifies the request with a structured LLM output (a Pydantic model with a `Literal` intent), so a free-text answer can never choose the route. A conditional edge then sends the state to the right worker.

| Component | Role | File |
|---|---|---|
| Orchestrator | Classifies intent, routes, starts the A2A message log | `src/agents/orchestrator.py` |
| Advisor: curriculum | Analyze the question, retrieve, reflect, reformulate, answer with sources | `src/agents/advisor_agent.py` |
| Advisor: learner_info | ReAct-style agent and tool loop with a read-only SQL tool | `src/agents/advisor_agent.py` |
| Advisor: placement | Builds a recommendation from database facts, pauses for human approval at tier-1 partners | `src/agents/advisor_agent.py` |
| Assessor | Runs code in the sandbox, grades it, a judge checks the grade, loops with a hard stop | `src/agents/assessor_agent.py` |
| Tools | SQL (read-only), Python REPL sandbox, ChromaDB retriever | `src/tools/` |
| Shared state | One typed dictionary used by every node, plus the A2A message type | `src/state.py` |

## How it works

| Student request | Intent | What happens |
|---|---|---|
| "What is the difference between a router chain and a parallel chain?" | `curriculum` | Agentic RAG: search ChromaDB, reflect on the result, rewrite the query if it is weak, at most 3 searches, answer with sources |
| "Which company should I apply to?" | `placement` | Facts are read from SQLite, the LLM only words them, a tier-1 partner pauses the graph for human approval |
| "What is my status?" | `learner_info` | The agent calls a read-only SQL tool in a loop until it has the facts |
| "Please grade my code" (with task and code) | `grading` | Sandbox run, grade, rubric check by a judge, refine, at most 3 rounds |

### Agentic RAG (curriculum)

1. **analyze**: a question with fewer than 3 words is vague, so the system asks for more detail.
2. **retrieve**: top 3 chunks from ChromaDB.
3. **reflect**: an LLM with structured output says whether the text can answer the question.
4. **reformulate**: if not, the query is rewritten and the search runs again.
5. **stop rule**: after 3 searches without enough evidence the answer is a structured "Unable to verify".

### Evaluator-optimizer loop (grading)

1. The code runs in the sandbox and the output is captured.
2. A grading chain returns a Pydantic result (score, pass status, feedback), wrapped in an `OutputFixingParser`.
3. A plain Python check makes sure the pass status matches the score.
4. A judge LLM checks the grade against a 4-rule rubric. If a rule is broken, its feedback goes back to the grader.
5. The loop stops when the grade is approved or after 3 rounds.

### Human-in-the-loop (placement)

For a tier-1 partner the placement node does not finish. The next node calls LangGraph's `interrupt` with the learner, the employer and the draft recommendation. The program asks the human advisor for yes or no and resumes the same thread with `Command(resume=...)`. Only "yes" releases the message.

### Memory and agent communication

- **Memory**: `MemorySaver` checkpointer, one thread per learner (`thread_id = learner_id`), so students never see each other's history and a paused approval survives until it is answered.
- **A2A-style messages**: every hop writes a message (sender, recipient, task, message type, content) into the state and prints it, so each run ends with a readable log of who asked whom for what.

## Key features

- One LangGraph StateGraph with typed state, conditional routing and a checkpointer.
- Orchestrator-worker pattern with structured routing.
- Agentic RAG with self-reflection, query rewriting and a 3-search cap.
- Evaluator-optimizer grading loop with a 3-round cap.
- Human approval step for tier-1 partner placements.
- Tools defined with `@tool`, Pydantic input schemas and detailed docstrings.
- Layered Python sandbox for student code.
- Structured "Unable to verify" fallback instead of guessing.
- Per-learner session memory and a step limit (`recursion_limit = 25`) so no agent can loop forever.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| Agent framework | LangChain, LangGraph |
| LLM and embeddings | OpenAI `gpt-4o-mini` (temperature 0), `text-embedding-3-small` |
| Vector store | ChromaDB (persisted in `chroma_db/`) |
| Database | SQLite, loaded from `data/sprints_learner_db.csv` with pandas |
| Validation | Pydantic |
| Chunking | `RecursiveCharacterTextSplitter` with the tiktoken encoder (`cl100k_base`), 500 tokens, 50 overlap |
| Notebook | Jupyter |

## Project structure

```
AI-Orchestrator/
├── src/
│   ├── config.py               # model names, limits, tier-1 list, LLM helper
│   ├── state.py                # shared typed state and A2A message helpers
│   ├── main.py                 # demo scenarios and chat mode
│   ├── agents/
│   │   ├── orchestrator.py     # intent routing and the full graph
│   │   ├── advisor_agent.py    # curriculum RAG, learner info, placement
│   │   └── assessor_agent.py   # grading and the evaluator-optimizer loop
│   └── tools/
│       ├── db_queries.py       # read-only SQL tool
│       ├── code_repl.py        # sandboxed Python REPL tool
│       └── rag_retriever.py    # ChromaDB build, search and warm-up
├── data/
│   ├── sprints_learner_db.csv  # learner data (25 rows)
│   └── curriculum_docs/        # 14 Markdown course notes (spr1_*, spr2_*)
├── notebooks/
│   └── evaluator_optimizer_loop.ipynb
├── docs/
│   ├── technical_report.pdf
│   ├── final_presentation.pdf
│   └── architecture.png
├── outputs/
│   └── demo_run.txt            # saved output of the four demo scenarios
├── .gitignore                  # keeps .env, venv/, chroma_db/ and notebook checkpoints out of Git
├── requirements.txt
└── README.md
```

The SQLite database (`data/sprints_learner_db.db`) and the ChromaDB index (`chroma_db/`) are created automatically on the first run, so they do not need to be committed. The `.env` file with the API key is not part of the repository.

## Getting started

### Requirements

- Python 3.10 or newer
- An OpenAI API key

### Installation

```bash
# 1. clone the repository and move into it
git clone https://github.com/haneens5905/AI-Orchestrator.git
cd AI-Orchestrator

# 2. create and activate a virtual environment (Windows)
py -m venv venv
venv\Scripts\activate

# 3. install the requirements
pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv venv` and `source venv/bin/activate`.

### Configuration

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your key here
```

The key is read with `python-dotenv`. Never commit the `.env` file.

### Run

```bash
py -m src.main          # runs the four demo scenarios
py -m src.main chat     # ask your own questions
```

On the first run the SQLite database and the ChromaDB index (68 chunks) are built from `data/`, then a warm-up search runs so that later searches are fast.

### Notebook

Open `notebooks/evaluator_optimizer_loop.ipynb`, select the `venv` kernel and run all cells. It grades correct code, buggy code and an infinite loop, and prints the messages and the A2A log for each run.

## Demo scenarios

`py -m src.main` runs these four scenarios, taken from the client's discovery call:

| # | Scenario | Learner | What to expect |
|---|---|---|---|
| 1 | Curriculum question about router chains and parallel chains | SPR-1013 | One search, the reflection says the context is sufficient, the answer cites the source file |
| 2 | Grade a buggy `add(a, b)` that subtracts | SPR-1013 | The sandbox prints `-1`, the grade is low with the correct reason, the judge reviews it, the loop ends within 3 rounds |
| 3 | Placement for a learner whose top choice is Fawry | SPR-1001 | The graph pauses and asks the human advisor to approve. After "yes", the message is released |
| 4 | Placement for a learner who is not ready | SPR-1007 | No recommendation, and the reply says the learner is not ready yet |

## Results

| Measurement | Result |
|---|---|
| Curriculum search after warm-up | 264 ms and 262 ms in the final runs, always under the 1000 ms requirement |
| Warm-up search at start-up (cold) | Varies between runs and sometimes exceeds 1000 ms. It happens at start-up, not during a student request |
| Indexed chunks | 68 chunks from 14 files |
| Grading loop | Stops at approval or after 3 rounds |
| Human approval | The Fawry placement paused and resumed correctly |
| Offline path tests (fake LLM) | All pass: 3 failed searches, a judge that always rejects, an infinite loop, a human rejection, a bad learner id, memory isolation between students |

The numbers come from a handful of demo runs on the development laptop. They are not a large evaluation set.

## Safety and anti-hallucination design

| Risk | Control |
|---|---|
| Invented learner data | The database is the only source. The SQL tool only allows `SELECT` and returns structured errors |
| Invented qualifications in a recommendation | Facts come from SQL, the LLM only words them. A learner who is not "Ready for Placement" gets no recommendation |
| SQL injection through the learner id | The id must match the pattern `SPR-<digits>` before it is used |
| Student code breaking out of the sandbox | Blocked words, restricted builtins, a separate `python -I` subprocess and a 5 second timeout |
| A tool crashes | Every tool returns `unable_to_verify` and the graph answers with a clear message |
| Risky decisions | Human approval before a tier-1 placement is released |
| An LLM or judge loop that never ends | Hard caps: 3 searches, 3 grading rounds, step limit of 25 |

## Limitations and assumptions

- **Small data.** `sprints_learner_db.csv` has 25 learners, not the 500 mentioned in the kickoff deck.
- **Missing starter material.** The starter repository named in the kickoff deck and any curriculum documents were not provided. The structure follows the required layout, and the author's own Sprints course notes serve as the curriculum documents, so the Advisor can only answer about those notes.
- **Tier-1 partner list.** Only Fawry is treated as tier-1. This is an assumption kept in one constant (`TIER1_PARTNERS` in `src/config.py`).
- **Memory is not durable.** `MemorySaver` loses everything when the program stops, including a paused approval.
- **Sandbox.** The layered sandbox is reasonable for a demo but is not a substitute for container isolation. Blocked-word matching can also reject harmless code that contains such a word.
- **LLM judge.** It occasionally flags a grade and writes "ok" as the fix, which costs one extra round. The 3-round cap contains this.
- **Evidence.** Results come from demo runs and offline path tests. Answer accuracy was not measured on a large set.
- **Not built.** A real MCP tool server, the full A2A standard (the messages are the simplified five-field version taught in the course), MMR retrieval, and window or summary memory.

## Future work

- Replace `MemorySaver` with a database-backed checkpointer so conversations and paused approvals survive restarts.
- Move code execution into a container and add a larger set of sandbox tests.
- Add an evaluation set (questions with known answers, graded submissions with known scores) to measure accuracy and judge agreement.
- Add Langfuse tracing for cost and latency, and MMR or metadata filters for retrieval.
- Connect the real learner database and curriculum, and let Sprints define the tier-1 partner list.
- Add window or summary memory for long conversations.

## Documentation

- [Technical report](docs/technical_report.pdf): architecture, memory strategy, RAG configuration, results and limitations
- [Final presentation](docs/final_presentation.pdf)
- [Evaluator-optimizer notebook](notebooks/evaluator_optimizer_loop.ipynb)

## Author

**Haneen Soliman**
Sprints Advanced Agentic AI Program, graduation project
