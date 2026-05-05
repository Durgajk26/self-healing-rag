# Self-Healing RAG Pipeline

A Retrieval-Augmented Generation system with a critic agent that detects hallucinations and automatically retries with reformulated queries. Built using LangGraph for stateful, cyclic workflow management. Runs fully locally on Ollama — no API keys, no rate limits.

## What Makes This Different from Standard RAG

| Standard RAG | Self-Healing RAG |
|---|---|
| `retrieve → generate → done` | `retrieve → generate → critic → retry loop` |
| No hallucination detection | Critic agent verifies answer grounding |
| Linear chain | Stateful cyclic graph (LangGraph) |
| Fails silently | Graceful fallback with transparency |

## Architecture

```
User query
    │
    ▼
[Retrieve]  ◄─────────────────────────────────────┐
    │                                              │ (reformulated query)
    ▼                                              │
[Generate]                                    [Reformulate]
    │                                              │
    ▼                                              │
 [Critic] ──── hallucinated + retries left ────────┘
    │
    ├── grounded ──────────────────────► Final Answer
    │
    └── hallucinated + max retries ───► Graceful Fallback
```

## Tech Stack

- **LLM:** Llama 3 (via Ollama, runs locally)
- **Embeddings:** nomic-embed-text (via Ollama)
- **Vector store:** FAISS (with disk persistence)
- **Workflow engine:** LangGraph (stateful graphs with conditional edges)
- API: FastAPI with Pydantic validation

## Project Structure

```
self-healing-rag/
├── app/
│   ├── __init__.py
│   ├── state.py       # TypedDict shared across all nodes
│   ├── retriever.py   # FAISS setup and vector search
│   ├── nodes.py       # All 5 node functions
│   └── graph.py       # LangGraph assembly + conditional routing
├── ingest.py          # Document ingestion script
├── api.py             # FastAPI REST API
├── test_retry.py      # Demonstrates the retry loop
├── requirements.txt
└── .env.example
```

## Quickstart

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/download) installed and running

### Setup

```bash
# 1. Clone and install
git clone https://github.com/Durgajk26/self-healing-rag.git
cd self-healing-rag
python -m venv venv
.\venv\Scripts\activate     # Windows
# source venv/bin/activate  # macOS/Linux
pip install -r requirements.txt

# 2. Pull the Ollama models
ollama pull llama3
ollama pull nomic-embed-text

# 3. Add your documents
mkdir docs
# Drop .pdf, .txt, or .md files into docs/

# 4. Ingest documents into vector store
python ingest.py --path ./docs

# 5. Start the API
python api.py
# API at http://localhost:8000
# Swagger UI at http://localhost:8000/docs
```

## Example

**Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the refund policy?", "max_retries": 3}'
```

**Response:**
```json
{
  "answer": "Customers may request a refund within 14 days of purchase...",
  "verdict": "grounded",
  "retry_count": 0,
  "sources": [{"source": "docs/policy.txt"}],
  "query": "What is the refund policy?"
}
```

## Demonstrating the Critic

Run `python test_retry.py` to see the critic catch a hallucinated answer in isolation:

```
[critic] Verdict: hallucinated — The answer contains claims not found in the context:
free express shipping back, a $20 store credit, and a personal apology call from the CEO.
```

The critic doesn't just flag hallucinations — it identifies the specific fabricated claims.

## Key Design Decisions

**Why LangGraph instead of a LangChain chain?**
Standard chains are linear. LangGraph models the workflow as a directed graph with conditional edges, enabling the retry cycle without hacks.

**Why a separate critic LLM call?**
The generator optimises for fluency; a separate critic call with a strict grounding prompt gets a fresh perspective without commitment bias. Different system prompts, temperature 0 for the critic, JSON-only output for parseability.

**Why reformulate instead of just re-retrieving?**
Re-running the same query returns the same chunks. Reformulation changes the embedding vector, which finds different parts of the vector space — giving the pipeline a real chance at finding the answer on the next attempt.

**Why bias toward false positives in the critic?**
If the critic's JSON output fails to parse, we default to `"hallucinated"`. A false positive costs an unnecessary retry; a false negative leaks a hallucinated answer to the user. Latency is recoverable, trust is not.

## Skills Demonstrated

- LangGraph stateful graph with conditional edges and retry cycles
- LLM-as-judge pattern for hallucination detection
- FAISS vector store with persistent storage
- Modular node architecture (each node independently testable)
- FastAPI with Pydantic validation and OpenAPI docs
- Production patterns: graceful fallback, source transparency, retry limits
- Local-first design: zero API costs, full offline capability

## License

MIT