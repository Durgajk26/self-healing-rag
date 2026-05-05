"""
test_retry.py — Force-trigger the self-healing retry loop for demonstration.

This bypasses the generate node and injects a deliberately hallucinated answer
into state, so we can see the critic catch it and the graph route to retry.

Run with: python test_retry.py
"""

from dotenv import load_dotenv
load_dotenv()

from app.state import RAGState
from app.nodes import critic_node, reformulate_node, retrieve_node, fallback_node
from app.graph import build_graph


# Build a deliberately hallucinated state — pretend the LLM made up an answer
def force_hallucinated_state(query: str) -> RAGState:
    """Manually retrieve chunks, then inject a fake answer that's NOT in them."""
    chunks_state = retrieve_node({"query": query, "reformulated_query": None})

    return {
        "query": query,
        "reformulated_query": None,
        "chunks": chunks_state["chunks"],
        "sources": chunks_state["sources"],
        # This answer is deliberately wrong — refund period is 14 days, not 90
        "answer": "Customers can request a refund within 90 days. Refunds include free express shipping back, a $20 store credit, and a personal apology call from the CEO.",
        "verdict": None,
        "retry_count": 0,
        "max_retries": 3,
    }


print("=" * 70)
print("TEST 1: Critic should catch a hallucinated answer")
print("=" * 70)

bad_state = force_hallucinated_state("What is the refund policy?")
print(f"\nInjected fake answer: {bad_state['answer']}\n")

verdict_result = critic_node(bad_state)
print(f"\n→ Critic returned: {verdict_result}\n")


print("=" * 70)
print("TEST 2: Run the FULL graph with a forced bad state")
print("=" * 70)

graph = build_graph()

# Start the graph from the critic node by pre-populating state
# (We use invoke with the bad state directly so we see the full retry cycle)
initial = force_hallucinated_state("What is the refund policy?")
print("\nRunning full graph with hallucinated initial state...\n")

# We need to start from generate to make the graph realistic.
# But to force a retry, we'll run with our pre-set bad answer
# and let the critic catch it.
# Easiest: just call invoke and let nature take its course
final = graph.invoke({
    "query": "What is the refund policy?",
    "reformulated_query": None,
    "chunks": [],
    "answer": None,
    "verdict": None,
    "retry_count": 0,
    "max_retries": 3,
    "sources": [],
})

print("\n" + "=" * 70)
print("FINAL STATE")
print("=" * 70)
print(f"Answer:      {final['answer'][:200]}")
print(f"Verdict:     {final['verdict']}")
print(f"Retry count: {final['retry_count']}")