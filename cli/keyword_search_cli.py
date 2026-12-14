import argparse
from lib.keyword_search import (
    movies_search,
    build_command,
    tf_command,
    idf_command,
    tfidf_command,
    bm25_idf_command,
    bm25_tf_command,
    bm25_command
)
from constants import BM25_K1,BM25_B
def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    
    search_parser = subparsers.add_parser("build", help="Build the doc/index files")

    search_parser = subparsers.add_parser("tf", help="Find the frequency of a token in a document")
    search_parser.add_argument("doc_id", type=int, help="Docuent ID")
    search_parser.add_argument("term", type=str, help="Token")
    search_parser = subparsers.add_parser("idf", help="Find the Inverse Document Frequency")
    search_parser.add_argument("term_for_idf", type=str, help="term")
    search_parser = subparsers.add_parser("tfidf", help="Find the Inverse Document Frequency")
    search_parser.add_argument("doc_id_for_tfidf", type=int, help="doc_id")
    search_parser.add_argument("term_for_tfidf", type=str, help="term")
    bm25_idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")
    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term" 
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter"
    )
    bm25_tf_parser.add_argument(
        "b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter"
    )
    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("limit", type=int, help="How many results",default=5,nargs="?")

    args = parser.parse_args()

    match args.command:
        case "search":
            # print the search query here
            print(f"Searching for: {args.query}")
            Results = movies_search(args.query)
            for i,movies in enumerate(Results):
                print(f"{i+1}. {movies}")
                
            # pass
        case "build":
            build_command()
        case "tf":
            print(tf_command(args.doc_id,args.term))
        case 'idf':
            idf = idf_command(args.term_for_idf)
            print(f"Inverse document frequency of '{args.term_for_idf}': {idf:.2f}")
        case 'tfidf':
            tf_idf = tfidf_command(args.doc_id_for_tfidf,args.term_for_tfidf)
            print(f"TF-IDF score of '{args.term_for_tfidf}' in document '{args.doc_id_for_tfidf}': {tf_idf:.2f}")
        case 'bm25idf':
            idf = bm25_idf_command(args.term)

            print(f"BM25 IDF score of '{args.term}': {idf:.2f}")
        case 'bm25tf':
            tf = bm25_tf_command(args.doc_id, args.term,args.k1,args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {tf:.2f}")
        case "bm25search":
            results = bm25_command(args.query, args.limit)
            i = 1
            for res in results:
                print(f"{i}. ({res['doc_id']}) {res['title']} - Score: {res['score']:.2f}")
                i +=1
            

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()