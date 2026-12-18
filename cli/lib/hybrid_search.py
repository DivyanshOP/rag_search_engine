from lib.keyword_search import InvertedIndex
from lib.search_utils import load_movies, normalize_scores
from lib.semantic_search import ChunkedSemanticSearch

# Fetch far more results than requested, so that the two result lists overlap
SEARCH_LIMIT_MULTIPLIER = 500


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    """Blend two normalized scores. alpha=1 is pure BM25, alpha=0 is pure semantic."""
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int = 60) -> float:
    """Reciprocal rank fusion score. A higher k narrows the gap between top and lower ranks."""
    return 1 / (k + rank)


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not self.idx.index_path.exists():
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        search_limit = limit * SEARCH_LIMIT_MULTIPLIER
        bm25_results = self._bm25_search(query, search_limit)
        semantic_results = self.semantic_search.search_chunks(query, search_limit)

        bm25_scores = normalize_scores([result["score"] for result in bm25_results])
        semantic_scores = normalize_scores([result["score"] for result in semantic_results])

        # A document found by only one of the searches keeps 0.0 for the other
        combined = {}
        for result, score in zip(bm25_results, bm25_scores):
            combined[result["doc_id"]] = {"bm25_score": score, "semantic_score": 0.0}
        for result, score in zip(semantic_results, semantic_scores):
            entry = combined.setdefault(result["id"], {"bm25_score": 0.0, "semantic_score": 0.0})
            entry["semantic_score"] = score

        results = []
        for doc_id, scores in combined.items():
            results.append({
                "id": doc_id,
                "document": self.semantic_search.document_map[doc_id],
                **scores,
                "hybrid_score": hybrid_score(scores["bm25_score"], scores["semantic_score"], alpha),
            })
        results.sort(key=lambda result: result["hybrid_score"], reverse=True)
        return results[:limit]

    def rrf_search(self, query: str, k: int = 60, limit: int = 5) -> list[dict]:
        search_limit = limit * SEARCH_LIMIT_MULTIPLIER
        bm25_results = self._bm25_search(query, search_limit)
        semantic_results = self.semantic_search.search_chunks(query, search_limit)

        # A document found by only one of the searches has no rank for the other
        combined = {}
        for rank, result in enumerate(bm25_results, 1):
            combined[result["doc_id"]] = {"bm25_rank": rank, "semantic_rank": None}
        for rank, result in enumerate(semantic_results, 1):
            entry = combined.setdefault(result["id"], {"bm25_rank": None, "semantic_rank": None})
            entry["semantic_rank"] = rank

        results = []
        for doc_id, ranks in combined.items():
            results.append({
                "id": doc_id,
                "document": self.semantic_search.document_map[doc_id],
                **ranks,
                "rrf_score": sum(rrf_score(rank, k) for rank in ranks.values() if rank is not None),
            })
        results.sort(key=lambda result: result["rrf_score"], reverse=True)
        return results[:limit]


def weighted_search_command(query: str, alpha: float = 0.5, limit: int = 5) -> list[dict]:
    return HybridSearch(load_movies()).weighted_search(query, alpha, limit)


def rrf_search_command(query: str, k: int = 60, limit: int = 5) -> list[dict]:
    return HybridSearch(load_movies()).rrf_search(query, k, limit)
