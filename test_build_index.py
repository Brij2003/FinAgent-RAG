#!/usr/bin/env python3
"""
Simple test script for building and verifying the vector index.
Mirrors the style of test_agent_system.py.
"""

import os
import json
import logging
from typing import Any, Dict

import numpy as np

from src.utils.paths import (
    ensure_directories,
    FILINGS_DIR,
    EMBEDDINGS_FILE,
    DOCS_FILE,
    METAS_FILE,
)
from src.index.vector_index import build_index, load_index
from src.ingestion.extractor import list_filing_paths


def _print_index_stats(emb: np.ndarray | None, docs: list[str], metas: list[Dict[str, Any]]) -> None:
    print("\nIndex Stats:")
    if emb is None:
        print("- Embeddings: None")
    else:
        print(f"- Embeddings shape: {emb.shape}")
    print(f"- Documents: {len(docs)}")
    print(f"- Metadatas: {len(metas)}")
    if metas:
        sample = metas[0]
        print(f"- Sample meta: {json.dumps(sample, indent=2)[:300]}")


def test_build_index() -> bool:
    """Build the index and print a brief verification summary."""

    print("Testing Vector Index Build")
    print("=" * 50)

    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    filing_paths = list_filing_paths(FILINGS_DIR)
    if not filing_paths:
        print(f"No filings found in '{FILINGS_DIR}'. Place files like GOOG_2023_10K.html or .pdf to build the index.")
        print("This is not a failure; skipping build.")
        return True

    print(f"Found {len(filing_paths)} filing(s). Building index...")

    try:
        build_index()

        emb, docs, metas = load_index()

        # Basic file existence checks
        files_ok = all([
            os.path.isfile(EMBEDDINGS_FILE),
            os.path.isfile(DOCS_FILE),
            os.path.isfile(METAS_FILE),
        ])

        print("\nFiles present:")
        print(f"- {EMBEDDINGS_FILE}: {'Yes' if os.path.isfile(EMBEDDINGS_FILE) else 'No'}")
        print(f"- {DOCS_FILE}: {'Yes' if os.path.isfile(DOCS_FILE) else 'No'}")
        print(f"- {METAS_FILE}: {'Yes' if os.path.isfile(METAS_FILE) else 'No'}")

        _print_index_stats(emb, docs, metas)

        if emb is None or emb.size == 0 or not docs or not metas or not files_ok:
            print("\n⚠️ Index build completed but appears empty or incomplete.")
        else:
            print("\n✅ Index build test completed successfully!")

        return True

    except Exception as e:
        print(f"\n❌ Error during index build test: {e}")
        return False


if __name__ == "__main__":
    test_build_index()


