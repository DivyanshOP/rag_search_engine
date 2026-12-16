import argparse

from lib.semantic_search import (
    embed_query_text,
    embed_text,
    semantic_search,
    verify_embeddings,
    verify_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    verify_parser = subparsers.add_parser(name="verify", help="Verify the text embeddings model")
    embed_parser = subparsers.add_parser(name= "embed-query", help="Create vector embeddings")
    embed_parser.add_argument("text", type= str ,help="Text for vector embeddings")
    embed_documents_parser = subparsers.add_parser(name= "embed", help="Create vector embeddings from the documents")
    doc_parser = subparsers.add_parser(name= "doc-query", help="Create vector embeddings")
    doc_parser.add_argument(
        "query", type=str, help="Query for documents"
    )
    doc_parser.add_argument(
        "limit", type=int, nargs="?", default=5, help="Limit of the documents"
    )
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-query":
            embed_text(args.text)
        case "embed":
            embed_query_text(args.query)
            # verify_embeddings()
        case "doc-query":
            res =semantic_search(args.query,args.limit)
            i = 1
            for r in res:
                print(f"{i}. {r['title']} ({r['score']}:.4f) \n {r['description']}")
                i +=1
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
