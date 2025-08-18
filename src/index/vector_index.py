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
)
from src.ingestion.extractor import (
    list_filing_paths,
    parse_company_year_from_filename,
    extract_text_auto,
    save_text_for_filing,
    chunk_text,
    chunk_file_with_langchain,
    extract_item_sections_from_text,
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

    logger.info("Starting extraction and chunking for %s filing(s)", len(filing_paths))
    for fpath in tqdm(filing_paths, desc="Extracting and chunking"):
        ticker, year = parse_company_year_from_filename(fpath)
        try:
            text = extract_text_auto(fpath)
        except Exception as e:
            logger.error("Failed to extract %s: %s", fpath, e)
            continue
        _ = save_text_for_filing(fpath, text)

        # 1) Priority: explicitly capture key sections (Item 1A, 7, 8)
        key_sections = extract_item_sections_from_text(text, ["1A", "7", "8"])
        for sec in key_sections:
            sec_chunks = chunk_text(sec["text"], chunk_chars=12000, overlap=1000)
            for idx, chunk in enumerate(sec_chunks):
                documents.append(chunk)
                metadatas.append({
                    "ticker": ticker,
                    "year": year,
                    "chunk_index": idx,
                    "source_path": fpath,
                    "section_item": sec.get("item"),
                    "section_title": sec.get("title"),
                    "section_start": sec.get("start"),
                    "section_end": sec.get("end"),
                    "is_priority_section": True,
                })

        # 2) General coverage for the whole file (HTML/PDF-aware chunking)
        chunks = chunk_file_with_langchain(fpath)
        base_offset = 0
        if metadatas:
            # Maintain increasing chunk_index values per file scope
            last_for_file = [m for m in metadatas if m.get("source_path") == fpath]
            base_offset = max([m.get("chunk_index", -1) for m in last_for_file] or [-1]) + 1

        for i, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({
                "ticker": ticker,
                "year": year,
                "chunk_index": base_offset + i,
                "source_path": fpath,
                "is_priority_section": False,
            })

    if not documents:
        logger.error("No chunks to index.")
        return

    logger.info("Embedding %s chunks...", len(documents))
    embeddings = encode_texts(documents)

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


def query_index(query_text: str, top_k: int = 6) -> Dict[str, Any]:
    emb, docs, metas = load_index()
    if emb is None or emb.size == 0:
        return {"documents": [], "metadatas": [], "distances": []}

    # Use standard encoder for retrieval
    from src.index.embedder import encode_texts
    q_emb = encode_texts([query_text])[0]
    sims = emb @ q_emb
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
