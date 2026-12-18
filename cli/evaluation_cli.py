import argparse
import json

from lib.hybrid_search import HybridSearch
from lib.search_utils import GOLDEN_DATASET_PATH, load_movies

RRF_K = 60


def precision(retrieved: list[str], relevant: list[str]) -> float:
    """Return the share of retrieved titles that are relevant."""
    if not retrieved:
        return 0.0
    return sum(title in relevant for title in retrieved) / len(retrieved)


def recall(retrieved: list[str], relevant: list[str]) -> float:
    """Return the share of relevant titles that were retrieved."""
    if not relevant:
        return 0.0
    return sum(title in retrieved for title in relevant) / len(relevant)


def f1_score(precision_score: float, recall_score: float) -> float:
    """Return the harmonic mean of precision and recall."""
    if precision_score + recall_score == 0:
        return 0.0
    return 2 * (precision_score * recall_score) / (precision_score + recall_score)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        test_cases = json.load(f)["test_cases"]

    # Built once, so that the model and embeddings load only once
    hybrid_search = HybridSearch(load_movies())

    print(f"k={limit}\n")
    for test_case in test_cases:
        query = test_case["query"]
        relevant = test_case["relevant_docs"]
        results = hybrid_search.rrf_search(query, RRF_K, limit)
        retrieved = [result["document"]["title"] for result in results]

        precision_score = precision(retrieved, relevant)
        recall_score = recall(retrieved, relevant)

        print(f"- Query: {query}")
        print(f"  - Precision@{limit}: {precision_score:.4f}")
        print(f"  - Recall@{limit}: {recall_score:.4f}")
        print(f"  - F1 Score: {f1_score(precision_score, recall_score):.4f}")
        print(f"  - Retrieved: {', '.join(retrieved)}")
        print(f"  - Relevant: {', '.join(relevant)}")
        print()


if __name__ == "__main__":
    main()
