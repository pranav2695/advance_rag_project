from generator import generate_answer
from vector_store import load_faiss


def ask(question: str, k: int = 3) -> None:
    # 1. Load your saved FAISS index from disk
    vector_store = load_faiss("data/processed/faiss_v1")

    # 2. Retrieve top k relevant chunks
    docs = vector_store.similarity_search(question, k=k)

    # 3. Generate grounded answer with Groq
    answer = generate_answer(question, docs)

    print("\n=== QUESTION ===")
    print(question)
    print("\n=== ANSWER ===")
    print(answer)
    print("\n=== SOURCES ===")
    for i, doc in enumerate(docs, start=1):
        print(f"  [{i}] {doc.metadata.get('source', 'unknown')}")


if __name__ == "__main__":
    ask("What should the gateway do on ERR-VEC-503?")