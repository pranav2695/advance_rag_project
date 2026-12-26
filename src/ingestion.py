from pathlib import Path 
from typing import List
import hashlib
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(file_path: str) -> List[Document]:
    """Load a plain text file and return a list of Langchain document objects."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"document not found at:{path}")
    loader = TextLoader(str(path), encoding="utf-8")
    docs = loader.load()
    return docs


def split_documents(
    docs: List[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Document]:
    """Split documents into overlapping chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        raw_id = f"{source}::{idx}::{chunk.page_content}"
        chunk.metadata["chunk_id"] = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
    return chunks


if __name__ == "__main__":
    # Quick standalone test for Day 1
    file_path = "data/raw/ml_rag_engineering_handbook.txt"

    raw_docs = load_documents(file_path)
    chunks = split_documents(raw_docs, chunk_size=512, chunk_overlap=64)

    print(f"Loaded {len(raw_docs)} document(s)")
    print(f"Created {len(chunks)} chunks")
    print("\n--- Sample Chunk 0 Metadata ---")
    print(chunks[0].metadata)
    print("\n--- Sample Chunk 0 Content ---")
    print(chunks[0].page_content)
