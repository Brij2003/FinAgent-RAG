import os
import json
import logging
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
from tqdm import tqdm

from src.utils.paths import (
    ensure_directories,
    FILINGS_DIR,
    INDEX_DIR,
    EMBEDDINGS_FILE,
    DOCS_FILE,
    METAS_FILE,
    SOURCES_FILE,
)
from src.ingestion.extractor import (
    list_filing_paths,
    parse_company_year_from_filename,
    extract_text_auto,
    save_text_for_filing,
    chunk_filing,
)


from src.index.embedder import encode_texts


_cache: Dict[str, Any] = {"emb": None, "docs": None, "metas": None}
logger = logging.getLogger(__name__)


def build_index() -> None:
    ensure_directories()

    filing_paths = list_filing_paths(FILINGS_DIR)
    if not filing_paths:
        logger.warning("No filings found in '%s'. Place files like GOOG_2023_10K.pdf there.", FILINGS_DIR)
        return

    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    source_urls: Dict[str, str] = {}
    if os.path.exists(SOURCES_FILE):
        with open(SOURCES_FILE, "r", encoding="utf-8") as f:
            source_urls = json.load(f)

    logger.info("Starting extraction and chunking for %s filing(s)", len(filing_paths))
    for fpath in tqdm(filing_paths, desc="Extracting and chunking"):
        ticker, year = parse_company_year_from_filename(fpath)
        try:
            text = extract_text_auto(fpath)
        except Exception as e:
            logger.error("Failed to extract %s: %s", fpath, e)
            continue
        _ = save_text_for_filing(fpath, text)

        source_url = source_urls.get(os.path.basename(fpath), "")
        for idx, (chunk, item) in enumerate(chunk_filing(text)):
            documents.append(chunk)
            metadatas.append({
                "ticker": ticker,
                "year": year,
                "chunk_index": idx,
                "source_path": fpath,
                "source_url": source_url,
                "section_item": item,
            })

    if not documents:
        logger.error("No chunks to index.")
        return

    logger.info("Embedding %s chunks...", len(documents))
    # Company, year and section are embedded with the text so that a query such as
    # "NVDA revenue 2024" can tell near-identical passages of different years apart.
    embeddings = encode_texts([
        f"{m['ticker']} 10-K {m['year']} Item {m['section_item'] or '-'}\n{d}"
        for d, m in zip(documents, metadatas)
    ])

    np.save(EMBEDDINGS_FILE, embeddings)
    with open(DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(documents, f)
    with open(METAS_FILE, "w", encoding="utf-8") as f:
        json.dump(metadatas, f)

    _cache["emb"] = None
    _cache["docs"] = None
    _cache["metas"] = None

    logger.info("Index build complete.")


def load_index() -> Tuple[Optional[np.ndarray], List[str], List[Dict[str, Any]]]:
    if _cache["emb"] is None:
        try:
            emb = np.load(EMBEDDINGS_FILE)
            with open(DOCS_FILE, "r", encoding="utf-8") as f:
                docs = json.load(f)
            with open(METAS_FILE, "r", encoding="utf-8") as f:
                metas = json.load(f)
        except Exception:
            return None, [], []
        _cache["emb"] = emb
        _cache["docs"] = docs
        _cache["metas"] = metas
    return _cache["emb"], _cache["docs"], _cache["metas"]


def query_index(query_text: str, top_k: int = 6, ticker: Optional[str] = None) -> Dict[str, Any]:
    emb, docs, metas = load_index()
    if emb is None or emb.size == 0:
        return {"documents": [], "metadatas": [], "distances": []}

    q_emb = encode_texts([query_text])[0]
    sims = emb @ q_emb
    if ticker:
        # Filter before ranking, so a ticker search always gets its full top_k
        keep = np.array([m.get("ticker") == ticker for m in metas])
        if not keep.any():
            return {"documents": [], "metadatas": [], "distances": []}
        sims = np.where(keep, sims, -np.inf)
        top_k = min(top_k, int(keep.sum()))
    if top_k >= len(sims):
        top_idx = np.argsort(-sims)
    else:
        part = np.argpartition(-sims, top_k)[:top_k]
        top_idx = part[np.argsort(-sims[part])]

    documents = [docs[i] for i in top_idx]
    metadatas = [metas[i] for i in top_idx]
    distances = [float(1.0 - sims[i]) for i in top_idx]
    return {"documents": documents, "metadatas": metadatas, "distances": distances}


def load_global_context() -> Dict[str, Any]:
    """Return empty context since global summaries are disabled."""
    return {"companies": {}}


def list_known_tickers() -> List[str]:
    _, _, metas = load_index()
    tickers = sorted({m.get("ticker") for m in metas if m and m.get("ticker")}) if metas else []
    return tickers if tickers else ["GOOG", "MSFT", "NVDA"]
