import copy
import json
from typing import Dict, List

from ingestion import load_documents, split_documents
from pipeline import load_config, retrieve_docs


def find_match_rank(docs, expected_substring: str) -> int:
    """Return the 1-based rank of the first doc containing expected_substring, or 0 if missing."""
    # TODO 1: Loop over docs with enumerate(docs, start=1)
    # TODO 2: If expected_substring.lower() is in doc.page_content.lower(), return rank
    # TODO 3: If no doc matches, return 0
    pass


def evaluate_strategy(strategy: str, eval_data: List[dict], chunks, base_config: dict) -> Dict[str, float]:
    """Run all eval questions for one strategy and return Recall@K and MRR."""
    cfg = copy.deepcopy(base_config)
    cfg["retrieval"]["strategy"] = strategy
    k = cfg["retrieval"].get("top_k", 3)

    hits = 0
    reciprocal_ranks = []

    for item in eval_data:
        docs = retrieve_docs(item["question"], chunks, cfg)
        rank = find_match_rank(docs, item["expected_substring"])

        # TODO 1: If rank > 0, increment hits and append (1.0 / rank) to reciprocal_ranks
        # TODO 2: Else append 0.0 to reciprocal_ranks
        pass

    n = len(eval_data)
    return {
        f"Recall@{k}": hits / n if n else 0.0,
        "MRR": sum(reciprocal_ranks) / n if n else 0.0,
    }


def main():
    config = load_config("configs/config.yaml")
    with open("data/eval/golden_eval.json", "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    raw_docs = load_documents(config["ingestion"]["data_path"])
    chunks = split_documents(
        raw_docs,
        chunk_size=config["ingestion"]["chunk_size"],
        chunk_overlap=config["ingestion"]["chunk_overlap"],
    )

    print("\n=== RAG EVALUATION: V1 vs. V2 vs. V3 ===")
    for strategy in ("dense", "hybrid", "hybrid_rerank"):
        scores = evaluate_strategy(strategy, eval_data, chunks, config)
        print(f"  {strategy:14s} -> {scores}")


if __name__ == "__main__":
    main()