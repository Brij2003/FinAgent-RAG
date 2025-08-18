import os
import json
import argparse
import logging
from typing import Any, Dict

from dotenv import load_dotenv

from src.utils.paths import ensure_directories
from src.index.vector_index import build_index
from src.agents.agent_system import run_agent_query


def run_query(query: str, top_k: int = 10) -> Dict[str, Any]:
    return run_agent_query(query, top_k=top_k)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Interactive CLI for RAG Financial Q&A")
    parser.add_argument("--build", action="store_true", help="Build/refresh the vector index from filings")
    parser.add_argument("--top_k", type=int, default=10, help="Top-k results to retrieve per subquery")
    parser.add_argument("--save", type=str, default="", help="Optional: path to save JSON result (e.g., data/last_query.json)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose or os.environ.get("RAG_DEBUG") else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ensure_directories()

    if args.build:
        logging.info("Building/refreshing vector index...")
        build_index()

    def execute_and_print(user_query: str) -> None:
        logging.info("Running query through agent system...")
        result = run_query(user_query, top_k=args.top_k)
        print(json.dumps(result, indent=2))
        if args.save:
            os.makedirs(os.path.dirname(args.save), exist_ok=True)
            with open(args.save, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            print(f"Saved result to {args.save}")

    # Interactive mode
    print("RAG Financial Q&A (Interactive)")
    print("Enter your question (or press Enter to exit):")
    while True:
        try:
            user_query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_query:
            break
        execute_and_print(user_query)


if __name__ == "__main__":
    main()


