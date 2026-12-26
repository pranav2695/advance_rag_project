import yaml
from pathlib import Path

from generator import generate_answer
from ingestion import load_documents, split_documents
from retriever import build_bm25_retriever, hybrid_search
from vector_store import load_faiss
from pathlib import Path
from vector_store import build_and_save_faiss, load_faiss
from typing import List
from langchain_core.documents import Document


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load experiment settings from YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)



def get_or_build_faiss(chunks, persist_dir: str):
    """Load an existing FAISS index, or build and save it if missing."""
    index_path = Path(persist_dir)

    if index_path.exists():
        print(f"[INFO] Loading existing FAISS index from: {persist_dir}")
        return load_faiss(persist_dir)

    print(f"[INFO] No index found at {persist_dir}. Building V2 embeddings now...")
    return build_and_save_faiss(chunks, persist_dir=persist_dir)


def retrieve_docs(query: str, chunks: List[Document], config: dict):
    """Switch cleanly between V1 (dense) and V2 (hybrid) retrieval."""
    retrieval_cfg = config["retrieval"]
    strategy = retrieval_cfg.get("strategy", "dense")
    top_k = retrieval_cfg.get("top_k", 3)

    # 1. Load FAISS index specified by the active experiment
    persist_dir = config["vector_store"]["persist_dir"]

    faiss_store = get_or_build_faiss(chunks, persist_dir)

    if strategy == "dense":
        print(f"[INFO] Running V1 Dense Search (top_k={top_k})...")
        return faiss_store.similarity_search(query, k=top_k)

    if strategy == "hybrid":
        print(f"[INFO] Running V2 Hybrid Search: BM25 + Dense + RRF (top_k={top_k})...")
        ingestion_cfg = config["ingestion"]
        raw_docs = load_documents(ingestion_cfg["data_path"])
        chunks = split_documents(
            raw_docs,
            chunk_size=ingestion_cfg["chunk_size"],
            chunk_overlap=ingestion_cfg["chunk_overlap"],
        )
        bm25 = build_bm25_retriever(chunks, k=retrieval_cfg.get("candidate_k", 10))
        return hybrid_search(
            query=query,
            faiss_store=faiss_store,
            bm25_retriever=bm25,
            candidate_k=retrieval_cfg.get("candidate_k", 10),
            rrf_k=retrieval_cfg.get("rrf_k", 60),
            top_k=top_k,
        )

    raise ValueError(f"Unknown retrieval strategy: {strategy!r}. Use 'dense' or 'hybrid'.")


def ask(question: str, config_path: str = "configs/config.yaml") -> None:
    config = load_config(config_path)
    # Load and chunk once using config.yaml
    ingestion_cfg = config["ingestion"]
    raw_docs = load_documents(ingestion_cfg["data_path"])
    chunks = split_documents(
        raw_docs,
        chunk_size=ingestion_cfg["chunk_size"],
        chunk_overlap=ingestion_cfg["chunk_overlap"],
    )

    # Pass chunks into retrieve_docs()
    docs = retrieve_docs(question, chunks, config)
    answer = generate_answer(question, docs)

    print(f"\n=== EXPERIMENT: {config.get('experiment_name', 'unnamed')} ===")
    print(f"Q: {question}\n")
    print("=== ANSWER ===")
    print(answer)
    print("\n=== SOURCES ===")
    for i, doc in enumerate(docs, start=1):
        chunk_id = doc.metadata.get("chunk_id", "no-id")
        source = doc.metadata.get("source", "unknown")
        print(f"  [{i}] {source} (id={chunk_id})")


if __name__ == "__main__":
    ask("What should the gateway do on ERR-VEC-503?")