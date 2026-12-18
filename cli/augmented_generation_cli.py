import argparse
import sys

RAG_RESULT_LIMIT = 5


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")

    citations_parser = subparsers.add_parser(
        "citations", help="Answer a query with citations to the search results"
    )
    citations_parser.add_argument("query", type=str, help="Search query")
    citations_parser.add_argument("--limit", type=int, default=5, help="Number of results to answer from")

    question_parser = subparsers.add_parser(
        "question", help="Answer a question conversationally from the search results"
    )
    question_parser.add_argument("question", type=str, help="Question to answer")
    question_parser.add_argument("--limit", type=int, default=5, help="Number of results to answer from")

    args = parser.parse_args()

    match args.command:
        case "rag":
            # Imported here so that --help doesn't wait for the model libraries
            from lib.augmented_generation import generate_answer
            from lib.hybrid_search import rrf_search_command

            query = args.query
            results = rrf_search_command(query, limit=RAG_RESULT_LIMIT)

            print("Search Results:")
            for result in results:
                print(f"- {result['document']['title']}")
            print(flush=True)

            answer = generate_answer(query, results)
            if answer is None:
                print("Error: the LLM returned no answer", file=sys.stderr)
                sys.exit(1)
            print("RAG Response:")
            print(answer)
        case "citations":
            from lib.augmented_generation import generate_cited_answer
            from lib.hybrid_search import HybridSearch
            from lib.search_utils import load_movies

            hybrid_search = HybridSearch(load_movies())
            results = hybrid_search.rrf_search(args.query, limit=args.limit)

            print("Search Results:")
            for result in results:
                print(f"  - {result['document']['title']}")
            print(flush=True)

            answer = generate_cited_answer(args.query, results)
            if answer is None:
                print("Error: the LLM returned no answer", file=sys.stderr)
                sys.exit(1)
            print("LLM Answer:")
            print(answer)
        case "question":
            from lib.augmented_generation import answer_question
            from lib.hybrid_search import HybridSearch
            from lib.search_utils import load_movies

            hybrid_search = HybridSearch(load_movies())
            results = hybrid_search.rrf_search(args.question, limit=args.limit)

            print("Search Results:")
            for result in results:
                print(f"  - {result['document']['title']}")
            print(flush=True)

            answer = answer_question(args.question, results)
            if answer is None:
                print("Error: the LLM returned no answer", file=sys.stderr)
                sys.exit(1)
            print("Answer:")
            print(answer)
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
