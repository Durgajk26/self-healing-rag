"""
api.py — FastAPI app that exposes the self-healing RAG pipeline as a REST API.

ENDPOINTS:
  POST /ask       — Main endpoint: takes a query, returns answer + metadata
  GET  /health    — Health check (useful for Docker/k8s)
  GET  /docs      — FastAPI auto-generates Swagger UI here

WHY FASTAPI:
- Auto-generates OpenAPI docs (great for your portfolio demo)
- Async support means the API stays responsive during long LLM calls
- Pydantic models for request/response validation
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from app.graph import run_pipeline


app = FastAPI(
    title="Self-Healing RAG Pipeline",
    description="A RAG system with a critic agent that detects and retries on hallucinations.",
    version="1.0.0",
)

# Allow requests from any origin (for demo/frontend use)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# Pydantic models
# ─────────────────────────────────────────
class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, example="What is the refund policy?")
    max_retries: int = Field(default=3, ge=0, le=5)


class AskResponse(BaseModel):
    answer: str
    verdict: str          # "grounded" | "fallback"
    retry_count: int      # 0 means it passed on first try
    sources: list[dict]
    query: str


# ─────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────
@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """
    Run the self-healing RAG pipeline on a query.

    The response includes:
    - answer: The final answer (grounded or fallback message)
    - verdict: Whether the answer passed the critic check
    - retry_count: How many retries were needed (0 = first try success)
    - sources: Document metadata for citation transparency
    """
    if not os.getenv("GOOGLE_API_KEY"):
        raise HTTPException(status_code=500, detail="GOOGLE_API_KEY not set")

    try:
        result = run_pipeline(
            query=request.query,
            max_retries=request.max_retries,
        )
        return AskResponse(**result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


# ─────────────────────────────────────────
# Run locally
# ─────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)