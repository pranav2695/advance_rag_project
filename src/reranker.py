from typing import List

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


def load_reranker(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> CrossEncoder:
    """Load a Cross-Encoder model for second-stage reranking."""
    # TODO 1: Instantiate and return CrossEncoder(model_name)
    model = CrossEncoder(model_name)
    return model


def rerank_documents(
    query: str,
    docs: List[Document],
    reranker: CrossEncoder,
    top_k: int = 3,
) -> List[Document]:
    """Score (query, doc) pairs with the Cross-Encoder and return top_k Documents."""
    if not docs:
        return []

    # TODO 1: Build a list of [query, doc.page_content] pairs for every doc in docs
    pairs = []
    for doc in docs:
        pairs.append([query, doc.page_content])
    scores = reranker.predict(pairs)
    zipped = zip(docs, scores)
    final = sorted(zipped, key=lambda item: item[1], reverse=True)[:top_k]
    return [doc for doc, _ in final]
    # TODO 2: Call scores = reranker.predict(pairs)
    # TODO 3: Pair each doc with its score (hint: zip(docs, scores))
    # TODO 4: Sort descending by score, slice [:top_k], and return just the Document objects
    