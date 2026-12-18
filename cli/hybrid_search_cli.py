import argparse
import sys

from lib.search_utils import normalize_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Min-max normalize a list of scores")
    normalize_parser.add_argument("scores", type=float, nargs="*", help="Scores to normalize")

    weighted_parser = subparsers.add_parser("weighted-search", help="Search movies by a weighted mix of BM25 and semantic scores")
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument("--alpha", type=float, default=0.5, help="BM25 weight from 0 (all semantic) to 1 (all BM25)")
    weighted_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results")

    rrf_parser = subparsers.add_parser("rrf-search", help="Search movies using Reciprocal Rank Fusion")
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument("-k", type=int, default=60, help="RRF constant; lower values favor top-ranked results more")
    rrf_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results")
    rrf_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Re-ranking method")
    rrf_parser.add_argument("--evaluate", action="store_true", help="Rate the results from 0 to 3 with an LLM")

    args = parser.parse_args()

    match args.command:
        case "normalize":
            for score in normalize_scores(args.scores):
                print(f"* {score:.4f}")
        case "weighted-search":
            # Imported here so that the other commands don't wait for the model libraries
            from lib.hybrid_search import weighted_search_command

            results = weighted_search_command(args.query, args.alpha, args.limit)
            for i, result in enumerate(results, 1):
                document = result["document"]
                print(f"{i}. {document['title']}")
                print(f"  Hybrid Score: {result['hybrid_score']:.3f}")
                print(f"  BM25: {result['bm25_score']:.3f}, Semantic: {result['semantic_score']:.3f}")
                print(f"  {document['description'][:100]}...")
        case "rrf-search":
            from lib.hybrid_search import rrf_search_command

            query = args.query
            if args.enhance:
                from lib.query_enhancement import enhance_query

                query = enhance_query(args.query, args.enhance)
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")

            if args.rerank_method:
                from lib.reranking import RERANK_LIMIT_MULTIPLIER, RERANKERS

                candidates = rrf_search_command(query, args.k, args.limit * RERANK_LIMIT_MULTIPLIER)
                print(f"Re-ranking top {args.limit} results using {args.rerank_method} method...", flush=True)
                results = RERANKERS[args.rerank_method](query, candidates, args.limit)
                print(f"Reciprocal Rank Fusion Results for '{query}' (k={args.k}):\n")
            else:
                results = rrf_search_command(query, args.k, args.limit)

            for i, result in enumerate(results, 1):
                document = result["document"]
                print(f"{i}. {document['title']}")
                if "rerank_score" in result:
                    print(f"   Re-rank Score: {result['rerank_score']:.3f}/10")
                if "rerank_rank" in result:
                    print(f"   Re-rank Rank: {result['rerank_rank']}")
                if "cross_encoder_score" in result:
                    print(f"   Cross Encoder Score: {result['cross_encoder_score']:.3f}")
                print(f"   RRF Score: {result['rrf_score']:.3f}")
                print(f"   BM25 Rank: {result['bm25_rank'] or '-'}, Semantic Rank: {result['semantic_rank'] or '-'}")
                print(f"   {document['description'][:100]}...")
                print()

            if args.evaluate:
                from lib.evaluation import evaluate_results

                # Judged against what the user typed, not the enhanced query
                scores = evaluate_results(args.query, results)
                if scores is None:
                    print("Error: no valid scores from the LLM", file=sys.stderr)
                    sys.exit(1)
                for i, (result, score) in enumerate(zip(results, scores), 1):
                    print(f"{i}. {result['document']['title']}: {score}/3")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
