# Sprint 2, Module 3, Part 2: RAG Applications With LangGraph

RAG (Retrieval-Augmented Generation) means: before the LLM answers, look up relevant text from your own documents and give it to the LLM. In LangGraph, each stage (check the question, retrieve, check the results, answer) is a node, so you can add decisions and loops. Agentic RAG adds a loop where the system checks whether the retrieved text is good enough and, if not, rewrites the question and searches again.

## Why it matters

An LLM does not know your private documents and may make up an answer. RAG gives it the real text to answer from. A plain RAG pipeline is a straight line and fails quietly when retrieval is poor. Building RAG as a graph lets you handle vague questions, check the retrieved text, and retry.

## Key terms

- RecursiveCharacterTextSplitter: cuts a document into chunks, trying the biggest natural break first (blank line), then line break, then space, then letters, so sentences stay together.
- Chunk overlap: a few characters shared between neighboring chunks, so a sentence cut at the boundary still appears whole in one of them.
- Embedding: a list of numbers that represents the meaning of a text. Similar texts get similar numbers.
- Cosine similarity: a score for how close two embeddings are in direction.
- MMR (Maximal Marginal Relevance): a retrieval method that picks results that are relevant to the question but different from each other, so you do not get five near-copies.
- Conditional edge: a fork that sends the graph to different nodes depending on the state.
- Agentic RAG: RAG where the system judges its own retrieval and retries with a better question.

## The six steps

1. Ingest and chunk: load documents and split them into overlapping chunks, with metadata tags.
2. Embed and store: turn chunks into vectors and save them in a vector database such as Chroma.
3. Check the query: a node decides if the question is clear enough. Vague questions go to a clarification node.
4. Retrieve: search the vector store for the top-k most similar chunks, optionally with MMR or metadata filters.
5. Reflect and reformulate: judge whether the retrieved text can answer the question. If not, rewrite the question and search again, within an iteration limit.
6. Generate: put the verified text and the question into a prompt and let the LLM write a grounded answer.

## The agentic RAG state machine

```mermaid
flowchart TD
    S([START]) --> Q[analyze query]
    Q --> D{Clear or vague?}
    D -->|Vague| C[clarify: ask the user for detail]
    C --> E1([END])
    D -->|Clear| R[retrieve top-k chunks]
    R --> F{Reflection: is the context enough?}
    F -->|No, and tries left| Z[reformulate the query]
    Z --> R
    F -->|Yes, or max tries reached| G[generate a grounded answer]
    G --> E2([END])
```

The demo code below builds only the top half: analyze, clarify, retrieve and generate. The reflection loop (the check, the reformulate node and the arrow back to retrieve) is in the diagram but not in the demo code. It needs three things: a node that asks an LLM to judge whether the retrieved text can answer the question (with a structured yes or no), a node that rewrites the question, and an iteration counter that forces the loop to stop, like the guard in the evaluator-optimizer loop.

## Demo 1: chunking with metadata

```py
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import datetime

raw_text = "LangGraph is a library for building stateful, multi-actor applications with LLMs.\n\nIt extends LangChain with cyclic computational graphs."
doc = Document(page_content=raw_text, metadata={"source": "langgraph_guide.txt"})

splitter = RecursiveCharacterTextSplitter(
    chunk_size=80,
    chunk_overlap=20,
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_documents([doc])
for idx, chunk in enumerate(chunks):
    chunk.metadata.update({
        "chunk_id": idx,
        "length": len(chunk.page_content),
        "timestamp": datetime.datetime.utcnow().isoformat()
    })
    print(f"Chunk {idx}: {chunk.page_content} | Metadata: {chunk.metadata}")
```

- A Document is the text plus its metadata (here the source file name).
- chunk_size=80 and chunk_overlap=20: chunks of up to 80 characters, with up to 20 characters shared between neighbors. 20 out of 80 is 25 percent, a bit above the usual 10 to 20 percent guideline, which is fine for a tiny demo.
- separators is the order of preferred cut points: first at blank lines, then line breaks, then spaces, and only as a last resort in the middle of a word.
- split_documents keeps each chunk's metadata from the original document, so every chunk still knows its source. The loop adds chunk_id, length and a timestamp. Tags like these let you filter retrieval and trace an answer back to the exact chunk.
- chunk_size here counts characters, not tokens. To count tokens instead, use RecursiveCharacterTextSplitter.from_tiktoken_encoder(...).
- datetime.datetime.utcnow() is deprecated in newer Python versions. datetime.datetime.now(datetime.timezone.utc) is the replacement.

## Demo 2: a RAG graph that routes vague questions

```py
from typing import TypedDict, List
from langgraph.graph import StateGraph, END

class RAGState(TypedDict):
    query: str
    quality: str
    documents: List[str]
    response: str

def analyze_query(state: RAGState) -> dict:
    # Route determination heuristic or LLM check
    quality = "vague" if len(state["query"].split()) < 3 else "good"
    return {"quality": quality}

def clarify(state: RAGState) -> dict:
    return {"response": "Please provide more context regarding your technical question."}

def retrieve(state: RAGState) -> dict:
    return {"documents": ["Doc chunk matching query: " + state["query"]]}

def generate(state: RAGState) -> dict:
    context = " ".join(state["documents"])
    return {"response": f"Synthesized response based on: {context}"}

def route_decision(state: RAGState) -> str:
    return "clarify" if state["quality"] == "vague" else "retrieve"

workflow = StateGraph(RAGState)
workflow.add_node("analyze", analyze_query)
workflow.add_node("clarify", clarify)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

workflow.set_entry_point("analyze")
workflow.add_conditional_edges("analyze", route_decision, {"clarify": "clarify", "retrieve": "retrieve"})
workflow.add_edge("clarify", END)
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)
app = workflow.compile()
```

- The state has four blanks: the query, its quality ("vague" or "good"), the retrieved documents and the final response.
- analyze_query decides if the question is vague. Here it is a simple rule: fewer than 3 words means vague. In a real app an LLM would judge this.
- clarify answers with a request for more detail and the run ends. retrieve and generate are stubs. In the real version, retrieve queries Chroma and generate calls the LLM with the retrieved text.
- route_decision sends vague questions to clarify and good ones to retrieve.

Tracing: "Deploy failed" (2 words) is vague, so the path is analyze, clarify, END. "How do I deploy" (4 words) is good, so the path is analyze, retrieve, generate, END. To run it, pass all four keys: app.invoke({"query": "Deploy failed", "quality": "", "documents": [], "response": ""}).

## Cosine similarity, simply

cos(theta) = (A . B) / (|A| |B|)

It measures how much two embeddings point in the same direction. 1 means the same direction (very similar meaning), 0 means unrelated, and -1 means opposite. Size does not matter, only direction. Tiny example: A = (1, 0) and B = (1, 1). The top part is 1 times 1 plus 0 times 1, which is 1. The lengths are 1 and about 1.41. So the score is 1 divided by 1.41, about 0.71.

## MMR in one paragraph

Plain similarity search returns the top-k closest chunks, and they are often near-duplicates of each other. MMR picks chunks that are relevant to the question but also different from the ones already picked. It has a trade-off number: 1 means pure similarity, 0 means maximum diversity. In LangChain you switch it on in the retriever settings.

## Quick facts

- text-embedding-3-small produces 1,536 numbers per text, and text-embedding-3-large produces 3,072.
- Nodes return only the keys they change, and LangGraph updates just those keys in the state.
- A Langfuse callback handler lets you trace each step: tool calls, delay and cost.

## Common mistakes

| Mistake | Fix |
| --- | --- |
| Zero chunk overlap | Use a positive overlap, about 10 to 20 percent of the chunk size, so phrases are not cut in half |
| Only plain similarity search when documents have near-duplicate sections | Use MMR or metadata filters to get varied chunks |
| A reflection loop with no stopping rule | Keep an iteration counter in the state and stop at a maximum |
| Throwing away file names and tags after ingestion | Keep metadata (path, timestamp, chunk ID) for filtering and for tracing answers |

## Recap

RAG gives the LLM real text to answer from. Built as a graph, it can ask for clarification, retrieve with MMR or filters, check its own retrieval, rewrite the question and retry, with a hard limit on retries. Good chunking (overlap and metadata) makes everything after it work better.
