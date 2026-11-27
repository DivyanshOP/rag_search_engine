import argparse
from lib.keyword_search import movies_search

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            # print the search query here
            print(f"Searching for: {args.query}")
            Results = movies_search(args.query,5)
            for i,movies in enumerate(Results):
                print(f"{i+1}. {movies}")
                
            # pass
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()