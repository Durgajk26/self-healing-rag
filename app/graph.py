"""
graph.py — The LangGraph graph definition. This is the most important file.

THIS IS WHAT MAKES IT "SELF-HEALING":
A standard RAG is: retrieve → generate → done (linear, no feedback)
This pipeline is: retrieve → generate → critic → [retry loop] → done (cyclic)

LangGraph models this as a directed graph with CONDITIONAL EDGES —
the routing logic lives here, separate from the node logic.

KEY CONCEPTS:
  StateGraph   — A graph whose nodes share a typed state object
  add_node     — Registers a function as a named node
  add_edge     — Unconditional: always go from A to B
  add_conditional_edges — Routes to different nodes based on a condition function
  compile()    — Validates the graph and returns a runnable
"""

from langgraph.graph import StateGraph, END

from .state import RAGState
from .nodes import (
    retrieve_node,
    generate_node,
    critic_node,
    reformulate_node,
    fallback_node,
)


# ─────────────────────────────────────────
# ROUTING FUNCTION
# ─────────────────────────────────────────
def route_after_critic(state: RAGState) -> str:
    """
    This function is the brain of the conditional edge after the critic.

    It returns a string that LangGraph uses to pick the next node.
    Three possible routes:
      1. "final_answer" — critic approved, we're done
      2. "reformulate"  — critic rejected, but we have retries left
      3. "fallback"     — critic rejected and we've hit max retries
    """
    verdict = state.get("verdict")
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)

    if verdict == "grounded":
        return "final_answer"
    elif retry_count >= max_retries:
        return "fallback"
    else:
        return "reformulate"


# ─────────────────────────────────────────
# GRAPH ASSEMBLY
# ─────────────────────────────────────────
def build_graph() -> StateGraph:
    """
    Assembles and compiles the full self-healing RAG graph.

    Graph structure:
        START → retrieve → generate → critic ──┐
                  ↑                            │ grounded → END (final_answer)
                  │                            │ hallucinated → reformulate → retrieve
                  └──────── reformulate ───────┘ max retries → fallback → END
    """
    graph = StateGraph(RAGState)

    # ── Register all nodes ──────────────────────────────────────────
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("critic", critic_node)
    graph.add_node("reformulate", reformulate_node)
    graph.add_node("fallback", fallback_node)

    # ── Unconditional edges (always go this way) ─────────────────────
    graph.set_entry_point("retrieve")        # Graph always starts at retrieve
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "critic")
    graph.add_edge("reformulate", "retrieve")  # THE RETRY LOOP — back to start
    graph.add_edge("fallback", END)

    # ── Conditional edge after critic ───────────────────────────────
    # route_after_critic returns a string, which maps to a destination node
    graph.add_conditional_edges(
        source="critic",
        path=route_after_critic,
        path_map={
            "final_answer": END,        # Grounded → stop here
            "reformulate": "reformulate",  # Hallucinated → try again
            "fallback": "fallback",     # Too many retries → give up gracefully
        },
    )

    return graph.compile()


# ─────────────────────────────────────────
# MAIN ENTRYPOINT
# ─────────────────────────────────────────
def run_pipeline(query: str, max_retries: int = 3) -> dict:
    """
    Public interface for the pipeline. Takes a query, returns a result dict.

    Args:
        query       — The user's question
        max_retries — How many times to retry before falling back (default 3)

    Returns:
        {
            "answer":      str,   # Final answer (or fallback message)
            "verdict":     str,   # "grounded" | "fallback"
            "retry_count": int,   # How many retries were needed
            "sources":     list,  # Source metadata for citations
            "query":       str,   # Original query
        }
    """
    graph = build_graph()

    # Initial state — all optional fields start as None/defaults
    initial_state: RAGState = {
        "query": query,
        "reformulated_query": None,
        "chunks": [],
        "answer": None,
        "verdict": None,
        "retry_count": 0,
        "max_retries": max_retries,
        "sources": [],
    }

    # invoke() runs the graph to completion and returns the final state
    final_state = graph.invoke(initial_state)

    return {
        "answer": final_state["answer"],
        "verdict": final_state["verdict"],
        "retry_count": final_state["retry_count"],
        "sources": final_state["sources"],
        "query": final_state["query"],
    }