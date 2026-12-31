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
from reranker import load_reranker, rerank_documents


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
    """Switch cleanly between V1 (dense), V2 (hybrid), and V3 (hybrid_rerank)."""
    retrieval_cfg = config["retrieval"]
    strategy = retrieval_cfg.get("strategy", "dense")
    top_k = retrieval_cfg.get("top_k", 3)

    # 1. Load FAISS index specified by the active experiment
    persist_dir = config["vector_store"]["persist_dir"]
    faiss_store = get_or_build_faiss(chunks, persist_dir)

    if strategy == "dense":
        print(f"[INFO] Running V1 Dense Search (top_k={top_k})...")
        return faiss_store.similarity_search(query, k=top_k)

    if strategy in ("hybrid", "hybrid_rerank"):
        candidate_k = retrieval_cfg.get("candidate_k", 15)
        rrf_k = retrieval_cfg.get("rrf_k", 60)
        bm25 = build_bm25_retriever(chunks, k=candidate_k)

        if strategy == "hybrid":
            print(f"[INFO] Running V2 Hybrid Search: BM25 + Dense + RRF (top_k={top_k})...")
            return hybrid_search(
                query=query,
                faiss_store=faiss_store,
                bm25_retriever=bm25,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
                top_k=top_k,
            )

        # V3: Stage 1 (Hybrid RRF -> candidate_k) -> Stage 2 (Cross-Encoder -> top_k)
        print(f"[INFO] Running V3 Hybrid + Rerank ({candidate_k} -> {top_k})...")
        candidates = hybrid_search(
            query=query,
            faiss_store=faiss_store,
            bm25_retriever=bm25,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            top_k=candidate_k,
        )
        model_name = retrieval_cfg.get(
            "reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        reranker = load_reranker(model_name)
        return rerank_documents(query, candidates, reranker, top_k=top_k)

    raise ValueError(
        f"Unknown retrieval strategy: {strategy!r}. Use 'dense', 'hybrid', or 'hybrid_rerank'."
    )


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