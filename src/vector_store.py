from pathlib import Path 
from typing import List 

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


def get_embeddings(model_name: str = "nomic-embed-text") -> OllamaEmbeddings:
    """Initialize the local embedding model"""
    return OllamaEmbeddings(model=model_name)


def build_and_save_faiss(
        chunks:List[Document],
        persist_dir:str  = "data/processed/faiss_v1",
        model_name: str = "nomic-embed-text",
) -> FAISS:
    embeddings = get_embeddings(model_name)
    vector_store = FAISS.from_documents(chunks, embeddings)
    save_path = Path(persist_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(save_path))
    print(f"saved FAISS index with {len(chunks)} chunks to {save_path}")
    return vector_store


def load_faiss(
        persist_dir: str = "data/processed/faiss_v1",
        model_name: str = "nomic-embed-text",
) -> FAISS:
    embeddings = get_embeddings(model_name)
    return FAISS.load_local(
        persist_dir,
        embeddings,
        allow_dangerous_deserialization=True,
    )


if __name__ == "__main__":
    from ingestion import load_documents, split_documents
    raw_docs = load_documents("data/raw/ml_rag_engineering_handbook.txt")
    chunks = split_documents(raw_docs, chunk_size=200, chunk_overlap=40)
    build_and_save_faiss(chunks)
    db = load_faiss()
    results = db.similarity_search("what should happen on ERR-VEC-503?", k=3)
    print('\n ---- Top retrieved chunk -----')
    print(results[0].page_content + results[1].page_content)