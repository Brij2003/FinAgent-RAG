#!/usr/bin/env python3
"""Build the vector index and exit with an error if nothing was indexed."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.index.vector_index import build_index, load_index  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_index()
    emb, _, metas = load_index()
    if emb is None:
        sys.exit("No index was built. Check that filings/ has files.")
    print(f"Indexed {len(metas)} chunks")
