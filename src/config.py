from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

MODEL_NAME = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

MAX_SEARCHES = 3          # agentic RAG: max search attempts
MAX_ITERATIONS = 3        # judge loop: max grading rounds
TIER1_PARTNERS = ["Fawry"]  # these need human approval


def get_llm():
    return ChatOpenAI(model=MODEL_NAME, temperature=0)


def log(node, message):
    print(f"[{node}] {message}")