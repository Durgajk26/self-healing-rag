"""
nodes.py — Every node in the LangGraph graph (Ollama version).
"""

import os
import json
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from .state import RAGState
from .retriever import retrieve_chunks


def get_llm(temperature: float = 0.0) -> ChatOllama:
    """
    Shared LLM client running locally via Ollama.
    Temperature 0 for deterministic critic, 0.3 for fluent generation.
    """
    return ChatOllama(
        model="llama3",
        temperature=temperature,
    )


# ─────────────────────────────────────────
# NODE 1: Retrieve
# ─────────────────────────────────────────
def retrieve_node(state: RAGState) -> dict:
    active_query = state.get("reformulated_query") or state["query"]
    chunks, sources = retrieve_chunks(active_query)
    print(f"[retrieve] Query: '{active_query}' → {len(chunks)} chunks retrieved")
    return {
        "chunks": chunks,
        "sources": sources,
    }


# ─────────────────────────────────────────
# NODE 2: Generate
# ─────────────────────────────────────────
GENERATE_SYSTEM_PROMPT = """You are a precise question-answering assistant.
Answer the user's question using ONLY the provided context chunks.
If the context does not contain enough information, say: "I cannot answer this from the provided context."
Be concise and factual. Do not add information beyond what the context contains."""

def generate_node(state: RAGState) -> dict:
    llm = get_llm(temperature=0.3)
    context = "\n\n---\n\n".join(state["chunks"])
    query = state.get("reformulated_query") or state["query"]

    messages = [
        SystemMessage(content=GENERATE_SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
    ]
    response = llm.invoke(messages)
    answer = response.content
    print(f"[generate] Answer: {answer[:100]}...")
    return {"answer": answer}


# ─────────────────────────────────────────
# NODE 3: Critic
# ─────────────────────────────────────────
CRITIC_SYSTEM_PROMPT = """You are a strict factual grounding evaluator.

Your job: determine if the ANSWER is fully supported by the CONTEXT CHUNKS.

Rules:
- "grounded" = every claim in the answer is explicitly present in the context
- "hallucinated" = the answer contains ANY claim not found in the context

Respond with valid JSON only. No markdown, no code fences. Just the JSON object:
{
  "verdict": "grounded" or "hallucinated",
  "reason": "brief explanation",
  "unsupported_claims": []
}"""

def critic_node(state: RAGState) -> dict:
    llm = get_llm(temperature=0.0)
    context = "\n\n---\n\n".join(state["chunks"])

    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=f"Context chunks:\n{context}\n\nAnswer to evaluate:\n{state['answer']}"),
    ]
    response = llm.invoke(messages)

    try:
        raw = response.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        verdict_data = json.loads(raw)
        verdict = verdict_data.get("verdict", "hallucinated")
        reason = verdict_data.get("reason", "")
    except (json.JSONDecodeError, KeyError):
        verdict = "hallucinated"
        reason = "Critic response could not be parsed — defaulting to retry"

    print(f"[critic] Verdict: {verdict} — {reason}")
    return {"verdict": verdict}


# ─────────────────────────────────────────
# NODE 4: Reformulate
# ─────────────────────────────────────────
REFORMULATE_SYSTEM_PROMPT = """You are a search query expert.
The user asked a question and the retrieved documents didn't contain a grounded answer.
Rewrite the query to be more specific, use different terminology, or decompose it into a clearer question.
Return ONLY the rewritten query string — no explanation, no quotes, no punctuation at the end."""

def reformulate_node(state: RAGState) -> dict:
    llm = get_llm(temperature=0.3)
    original_query = state["query"]
    previous_answer = state.get("answer", "")
    retry_count = state.get("retry_count", 0)

    messages = [
        SystemMessage(content=REFORMULATE_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Original question: {original_query}\n"
                    f"Failed answer attempt: {previous_answer}\n"
                    f"Attempt number: {retry_count + 1}\n"
                    f"Rewrite the question:"
        ),
    ]
    response = llm.invoke(messages)
    new_query = response.content.strip()
    print(f"[reformulate] '{original_query}' → '{new_query}' (retry {retry_count + 1})")
    return {
        "reformulated_query": new_query,
        "retry_count": retry_count + 1,
    }


# ─────────────────────────────────────────
# NODE 5: Fallback
# ─────────────────────────────────────────
def fallback_node(state: RAGState) -> dict:
    print(f"[fallback] Max retries ({state['max_retries']}) exceeded for: '{state['query']}'")
    return {
        "answer": (
            f"I was unable to find a reliable answer to your question after "
            f"{state['max_retries']} attempts. "
            f"The available documents may not contain sufficient information on this topic. "
            f"Please try rephrasing your question or consult additional sources."
        ),
        "verdict": "fallback",
    }