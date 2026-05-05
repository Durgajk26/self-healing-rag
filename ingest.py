"""
ingest.py — Load documents into the FAISS vector store (Ollama version).
"""

import os
import argparse
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

FAISS_PATH = "./faiss_index"


def load_documents(docs_path: str) -> list:
    """Load all supported files from a directory."""
    documents = []
    path = Path(docs_path)

    if not path.exists():
        print(f"Folder not found: {docs_path}")
        return []

    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": lambda p: TextLoader(p, encoding="utf-8"),
        ".md": UnstructuredMarkdownLoader,
    }

    for file_path in path.rglob("*"):
        suffix = file_path.suffix.lower()
        if suffix in loaders:
            print(f"Loading: {file_path}")
            try:
                loader = loaders[suffix](str(file_path))
                documents.extend(loader.load())
            except Exception as e:
                print(f"  Skipped ({e})")

    print(f"\nLoaded {len(documents)} document(s)")
    return documents


def split_documents(documents: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def ingest(docs_path: str):
    """Full ingestion pipeline."""
    documents = load_documents(docs_path)
    if not documents:
        print("No documents found. Add .pdf, .txt, or .md files to the docs/ folder.")
        return

    chunks = split_documents(documents)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print("\nEmbedding and storing in FAISS...")
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    vectorstore.save_local(FAISS_PATH)

    print(f"Done! {len(chunks)} chunks stored in {FAISS_PATH}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into FAISS")
    parser.add_argument("--path", default="./docs", help="Path to documents folder")
    args = parser.parse_args()

    ingest(args.path)