"""
retriever.py — Vector store setup and retrieval logic (Ollama version).
"""

import os
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


FAISS_PATH = "./faiss_index"
TOP_K = 5


def get_embeddings() -> OllamaEmbeddings:
    """
    Returns Ollama's embedding model. Must match the model used at ingestion.
    nomic-embed-text is small, fast, and produces 768-dim vectors.
    """
    return OllamaEmbeddings(model="nomic-embed-text")


def get_vectorstore() -> FAISS:
    """Loads the persistent FAISS index from disk."""
    if not os.path.exists(FAISS_PATH):
        raise FileNotFoundError(
            f"FAISS index not found at {FAISS_PATH}. "
            f"Run `python ingest.py --path ./docs` first."
        )

    return FAISS.load_local(
        folder_path=FAISS_PATH,
        embeddings=get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def retrieve_chunks(query: str, k: int = TOP_K) -> tuple[list[str], list[dict]]:
    """Embeds the query and retrieves the top-k most relevant chunks."""
    vectorstore = get_vectorstore()
    results: list[Document] = vectorstore.similarity_search(query, k=k)

    chunks = [doc.page_content for doc in results]
    sources = [doc.metadata for doc in results]

    return chunks, sources