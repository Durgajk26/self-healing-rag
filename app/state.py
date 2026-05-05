"""
state.py — The shared memory of the entire LangGraph pipeline.

WHY THIS MATTERS:
In LangGraph, every node reads from and writes to this State object.
Think of it as a baton passed between runners in a relay race —
each node picks it up, updates what it needs, and hands it off.

Using TypedDict (not a class) means LangGraph can merge partial
updates from nodes efficiently — a node only needs to return the
keys it changed, not the entire state.
"""

from typing import TypedDict, Optional


class RAGState(TypedDict):
    """
    The full state object that flows through the graph.

    Fields:
        query               — The original user question (never mutated)
        reformulated_query  — The critic-improved query used on retries
        chunks              — Retrieved document chunks (list of strings)
        answer              — The LLM-generated answer
        verdict             — Critic's decision: "grounded" | "hallucinated"
        retry_count         — How many times we've retried so far
        max_retries         — Hard cap on retries (default 3)
        sources             — Source metadata for transparency
    """
    query: str
    reformulated_query: Optional[str]
    chunks: list[str]
    answer: Optional[str]
    verdict: Optional[str]           # "grounded" | "hallucinated"
    retry_count: int
    max_retries: int
    sources: list[dict]              # [{"source": "doc.pdf", "page": 1}, ...]