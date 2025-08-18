import os
import json
import argparse
import logging
from typing import Any, Dict

from src.utils.paths import ensure_directories
from src.index.vector_index import build_index
from src.agents.agent_system import run_agent_query


def run_query(query: str, top_k: int = 6) -> Dict[str, Any]:
    # Use new agent system by default
    return run_agent_query(query, top_k=top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Financial Q&A over 10-K filings (Gemini-powered synthesis)")
    parser.add_argument("--build", action="store_true", help="Build/refresh the vector index from filings")
    parser.add_argument("--query", type=str, default="", help="Run a query against the index")
    parser.add_argument("--top_k", type=int, default=6, help="Top-k results to retrieve per subquery")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose or os.environ.get("RAG_DEBUG") else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ensure_directories()

    if args.build:
        logging.info("Building/refreshing vector index...")
        build_index()

    if args.query:
        logging.info("Running query through agent system...")
        result = run_query(args.query, top_k=args.top_k)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
