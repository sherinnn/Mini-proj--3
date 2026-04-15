from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma


# ============================================================
# CONFIG
# ============================================================


DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "local_rag_demo"

LLM_MODEL = "qwen2.5:7b"
EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 3
RELEVANCE_THRESHOLD = 0.45

# Note:
# similarity_search_with_relevance_scores may require tuning depending
# on your data and setup. Start here, then adjust after testing.

# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class RetrievalResult:
    docs: list[Document]
    scored_docs: list[tuple[Document, float]]
    best_score: float | None
    passed_threshold: bool

# ============================================================
# 1) DOCUMENT INGESTION
# ============================================================

def load_text_documents(folder: Path) -> list[Document]:
    """
    Load all .txt files from the data folder into Langchain document objects
    """

    if not folder.exists():
        raise FileNotFoundError(f"Data folder not found: {folder.resolve()}")
    
    docs: list[Document] = []

    for file_path in sorted(folder.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()

        if not text:
            continue

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path)
                }
            )
        )
    
    if not docs:
        raise ValueError("No .txt documents found in the data folder")
    return docs


# ============================================================
# 2) TEXT SPLITTING / CHUNKING
# ============================================================

def split_documents(
    documents: list[Document],
    chunk_size = CHUNK_SIZE,
    chunk_overlap = CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split documents into overlapping chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        add_start_index = True,
    )

    chunks = splitter.split_documents(documents)

    # add chunk ids for cleaner citations
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    return chunks


# ============================================================
# 3) EMBEDDINGS
# ============================================================


