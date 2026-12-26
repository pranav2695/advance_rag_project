from typing import List

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def build_bm25_retriever(chunks: List[Document], k: int = 10) -> BM25Retriever:
    """Create a keyword-based BM25 retriever from document chunks."""
    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = k
    return retriever
    


def reciprocal_rank_fusion(
    ranked_lists: List[List[Document]],
    rrf_k: int = 60,
    top_k: int = 3,
) -> List[Document]:
    """Merge multiple ranked Document lists using RRF: sum(1 / (rrf_k + rank))."""
    scores = {}
    doc_map = {}

    # TODO 1: Loop through each doc_list in ranked_lists
    for doc_list in ranked_lists:
        for rank, doc in enumerate(doc_list, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1/(rrf_k + rank)
    scores = (sorted(scores.items(),
                         key=lambda item: item[1],
                         reverse=True)[:top_k])
    return [doc_map[key] for key, _ in scores]

def hybrid_search(
    query: str,
    faiss_store: FAISS,
    bm25_retriever: BM25Retriever,
    candidate_k: int = 10,
    rrf_k: int = 60,
    top_k: int = 3,
) -> List[Document]:
    """Run Dense + BM25 in parallel and fuse them with RRF."""
    dense_docs = faiss_store.similarity_search(query, k=candidate_k)
    bm25_docs = bm25_retriever.invoke(query)
    return reciprocal_rank_fusion(
        [dense_docs, bm25_docs],
        rrf_k=rrf_k,
        top_k=top_k,
    )