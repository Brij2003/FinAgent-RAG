import os

DATA_DIR = os.path.join("data")
TEXT_DIR = os.path.join(DATA_DIR, "text")
INDEX_DIR = os.path.join(DATA_DIR, "index")
FILINGS_DIR = os.path.join("filings")

EMBEDDINGS_FILE = os.path.join(INDEX_DIR, "embeddings.npy")
DOCS_FILE = os.path.join(INDEX_DIR, "docs.json")
METAS_FILE = os.path.join(INDEX_DIR, "metas.json")
# Filing file name -> SEC URL, written by scrape_filings.py
SOURCES_FILE = os.path.join(FILINGS_DIR, "sources.json")


def ensure_directories() -> None:
    os.makedirs(FILINGS_DIR, exist_ok=True)
    os.makedirs(TEXT_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)
