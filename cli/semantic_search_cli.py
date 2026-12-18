import argparse

from lib.semantic_search import (
    search_chunked,
    embed_chunks,
    embed_query_text,
    embed_text,
    semantic_search,
    verify_embeddings,
    verify_model,
    chunk_text,
    semantic_chunk_text,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    verify_parser = subparsers.add_parser(name="verify", help="Verify the text embeddings model")
    embed_text_parser = subparsers.add_parser(name="embed-text", help="Create a vector embedding for a text")
    embed_text_parser.add_argument("text", type=str, help="Text to embed")
    subparsers.add_parser(name="verify-embeddings", help="Build or load the movie embeddings and check them")
    embed_query_parser = subparsers.add_parser(name="embed-query", help="Create a vector embedding for a search query")
    embed_query_parser.add_argument("query", type=str, help="Query to embed")
    search_parser = subparsers.add_parser(name="search", help="Search movies by meaning")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results")
    chunk_parser = subparsers.add_parser(name="chunk", help="Chunk text by size")
    chunk_parser.add_argument("query", type=str, help="chunk query")
    chunk_parser.add_argument("--limit", type=int, help="Maximum number of words in a chunk", default = 200)
    chunk_parser.add_argument("--overlap", type=int, help="Overlapping words", default = 0)
    semantic_chunk_parser = subparsers.add_parser(name="semantic-chunk", help="Chunk text on sentence boundaries")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, default=4, help="Maximum number of sentences in a chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, default=0, help="Number of overlapping sentences")
    subparsers.add_parser(name="embed-chunks", help="Build or load the movie chunk embeddings")
    search_chunked_parser = subparsers.add_parser(name="search-chunked", help="Search movies by their best matching chunk")
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "verify-embeddings":
            verify_embeddings()
        case "embed-query":
            embed_query_text(args.query)
        case "search":
            res = semantic_search(args.query, args.limit)
            for i, r in enumerate(res, 1):
                print(f"{i}. {r['title']} ({r['score']:.4f})\n   {r['description']}")
        case "chunk":
            res = chunk_text(args.query,args.limit,args.overlap)
            i = 1
            print(f"Chunking {res['char_count']} characters")
            for c in res['chunks']:
                print(f"{i}. {c}")
                i+=1
        case "semantic-chunk":
            chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for i, chunk in enumerate(chunks, 1):
                print(f"{i}. {chunk}")
        case "embed-chunks":
            embed_chunks()
        case "search-chunked":
            results = search_chunked(args.query, args.limit)
            for i, result in enumerate(results, 1):
                print(f"\n{i}. {result['title']} (score: {result['score']:.4f})")
                print(f"   {result['document']}...")
        case _:

            parser.print_help()


if __name__ == "__main__":
    main()
