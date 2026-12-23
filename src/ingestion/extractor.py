import os
import re
import logging
from typing import List, Tuple, Dict, Any, Iterator

import pdfplumber
from bs4 import BeautifulSoup

from src.utils.paths import TEXT_DIR

logger = logging.getLogger(__name__)


FILENAME_RE = re.compile(r"([A-Za-z]{2,6})_(\d{4})_10K\.(pdf|PDF|html|HTML|htm|HTM)$")


def parse_company_year_from_filename(path: str) -> Tuple[str, str]:
    name = os.path.basename(path)
    m = FILENAME_RE.match(name)
    if not m:
        return ("", "")
    return (m.group(1).upper(), m.group(2))


def list_filing_paths(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    files: List[str] = []
    for fname in os.listdir(directory):
        if re.search(r"_10K\.(pdf|PDF|html|HTML|htm|HTM)$", fname):
            files.append(os.path.join(directory, fname))
    return sorted(files)


def extract_text_from_pdf(path: str) -> str:
    texts: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            texts.append(t)
    return "\n".join(texts)


def extract_text_from_html(path: str) -> str:
    with open(path, "rb") as f:
        content = f.read()

    # Parse HTML
    soup = BeautifulSoup(content, "lxml")

    # Remove non-content tags early
    # (ix:header holds hidden inline-XBRL data, not text of the filing)
    for tag in soup(["script", "style", "noscript", "ix:header"]):
        tag.extract()

    # Convert <br> tags to newlines to preserve line breaks
    for br in soup.find_all("br"):
        br.replace_with("\n")

    # Convert <hr> tags into clear separators
    for hr in soup.find_all("hr"):
        hr.replace_with("\n\n---\n\n")

    # Promote SEC section markers (e.g., PART I/II, Item 1/1A/2, etc.) to headers
    # This greatly improves structural splitting downstream without changing content
    SECTION_RE = re.compile(r"^\s*(PART\s+[IVX]+|Item\s+\d+[A-B]?)\b.*", re.IGNORECASE)
    for candidate in soup.find_all(["p", "div", "span", "a", "b", "strong", "font"]):
        text = candidate.get_text(strip=True)
        if text and len(text) < 200 and SECTION_RE.match(text):
            # Replace tag name with h2 while preserving inner text
            candidate.name = "h2"

    # Helper: convert a table to a simple Markdown representation
    def _table_to_markdown(table_tag: Any) -> str:
        # Optional caption
        caption_text = ""
        caption = table_tag.find("caption")
        if caption:
            caption_text = caption.get_text(strip=True)

        # Build rows
        rows: List[List[str]] = []
        header_row: List[str] = []
        # Prefer explicit thead headers if present
        thead = table_tag.find("thead")
        if thead:
            ths = [th.get_text(strip=True) for th in thead.find_all("th")]
            if ths:
                header_row = ths
        # Iterate body rows
        for tr in table_tag.find_all("tr"):
            # Skip header rows already captured from thead
            if thead and thead in tr.parents:
                continue
            # Row header cells (th scope=row) should be part of the data row
            row_header = [th.get_text(strip=True) for th in tr.find_all("th", recursive=False)]
            tds = [td.get_text(strip=True) for td in tr.find_all("td", recursive=False)]
            # If we didn't capture header_row yet and there are th cells but no td, treat as header
            if not header_row and row_header and not tds:
                header_row = row_header
                continue
            if row_header or tds:
                rows.append(row_header + tds)

        # SEC tables use many empty spacer cells; dropping them keeps rows short
        rows = [[c for c in r if c] for r in rows]
        rows = [r for r in rows if r]

        # Determine column count
        col_count = 0
        if header_row:
            col_count = max(col_count, len(header_row))
        for r in rows:
            col_count = max(col_count, len(r))
        if col_count == 0:
            return caption_text or ""

        # Pad cells to equal length
        def _pad(row: List[str]) -> List[str]:
            return row + [""] * (col_count - len(row))

        md_lines: List[str] = []
        if caption_text:
            md_lines.append(caption_text)

        if header_row:
            h = _pad(header_row)
            md_lines.append("| " + " | ".join(h) + " |")
            md_lines.append("| " + " | ".join(["---"] * col_count) + " |")
        else:
            # Synthesize a blank header to satisfy Markdown table format
            md_lines.append("| " + " | ".join([""] * col_count) + " |")
            md_lines.append("| " + " | ".join(["---"] * col_count) + " |")

        for r in rows:
            md_lines.append("| " + " | ".join(_pad(r)) + " |")

        return "\n".join(md_lines)

    # Prefix bullets for list items so they aren't flattened
    for li in soup.find_all("li"):
        # Avoid double-prefixing if already transformed
        text = li.get_text(strip=True)
        if not text.startswith("- "):
            li.insert(0, soup.new_string("- "))

    # Add numeric prefixes for ordered lists for better fidelity
    for ol in soup.find_all("ol"):
        for idx, li in enumerate(ol.find_all("li", recursive=False), start=1):
            txt = li.get_text(strip=True)
            if not txt.startswith(f"{idx}. "):
                li.insert(0, soup.new_string(f"{idx}. "))

    # Replace tables with their Markdown text equivalent
    for table in soup.find_all("table"):
        md = _table_to_markdown(table)
        replacement = soup.new_string("\n" + md + "\n") if md else soup.new_string("")
        table.replace_with(replacement)

    # Extract visible text with newlines between blocks
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    result = "\n".join(lines)
    logger.debug("HTML extraction produced %s characters from %s", len(result), os.path.basename(path))
    return result


def extract_text_auto(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    if ext in (".html", ".htm"):
        return extract_text_from_html(path)
    raise ValueError(f"Unsupported file type: {ext}")


def save_text_for_filing(src_path: str, text: str) -> str:
    ticker, year = parse_company_year_from_filename(src_path)
    base = f"{ticker}_{year}.txt" if ticker and year else os.path.basename(src_path) + ".txt"
    out_path = os.path.join(TEXT_DIR, base)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    return out_path


def chunk_text(text: str, chunk_chars: int = 12000, overlap: int = 1000) -> List[str]:
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(end - overlap, 0)
    logger.debug("chunk_text: produced %s chunks (size=%s, overlap=%s)", len(chunks), chunk_chars, overlap)
    return chunks


def chunk_filing(text: str, chunk_chars: int = 900, overlap_lines: int = 2) -> Iterator[Tuple[str, str]]:
    """Yield (chunk, SEC item) pairs small enough for the embedding model to read in full.

    MiniLM ignores everything after 256 tokens, so long chunks would leave most of a
    filing unsearchable. Chunks break at line ends and never cross an Item heading.
    """
    heading = re.compile(r"^\s*Item\s+(\d+[A-C]?)\b", re.IGNORECASE)
    item = ""
    buf: List[str] = []

    for line in text.splitlines():
        m = heading.match(line)
        if m and len(line) < 200:
            if buf:
                yield "\n".join(buf), item
            buf, item = [], m.group(1).upper()
        for part in _split_long_line(line, chunk_chars):
            if buf and sum(len(x) + 1 for x in buf) + len(part) > chunk_chars:
                yield "\n".join(buf), item
                tail = buf[-overlap_lines:]
                buf = tail if sum(len(x) + 1 for x in tail) + len(part) <= chunk_chars else []
            buf.append(part)
    if buf:
        yield "\n".join(buf), item


def _split_long_line(line: str, limit: int) -> List[str]:
    """Split a paragraph into pieces of at most `limit` characters, at sentence ends if possible."""
    parts: List[str] = []
    while len(line) > limit:
        cut = line.rfind(". ", limit // 2, limit)
        cut = cut + 1 if cut != -1 else (line.rfind(" ", 1, limit) if " " in line[1:limit] else limit)
        parts.append(line[:cut].strip())
        line = line[cut:].strip()
    return parts + [line] if line else parts


def chunk_text_langchain(text: str, chunk_tokens: int = 3000, overlap_tokens: int = 300) -> List[str]:
    """Chunk plain text using LangChain's token-based splitter for precise 3k token chunks.

    Falls back to character-based chunking if LangChain/tiktoken is not available.
    """
    try:
        from langchain_text_splitters import TokenTextSplitter
        
        # Use tiktoken for precise token counting (GPT-style tokenization)
        splitter = TokenTextSplitter(
            chunk_size=chunk_tokens,
            chunk_overlap=overlap_tokens,
            encoding_name="cl100k_base",  # GPT-4 tokenizer
            model_name="gpt-4"
        )
        docs = splitter.create_documents([text])
        return [d.page_content for d in docs]
    except Exception as e:
        # Fallback to character-based (rough estimate: 1 token ≈ 4 chars)
        logger.debug("TokenTextSplitter unavailable or failed (%s); falling back to char-based", e)
        chunk_chars = chunk_tokens * 4
        overlap_chars = overlap_tokens * 4
        return chunk_text(text, chunk_chars, overlap_chars)


def _read_html_raw(path: str) -> str:
    with open(path, "rb") as f:
        return f.read().decode("utf-8", errors="ignore")


def chunk_file_with_langchain(path: str, chunk_tokens: int = 3000, overlap_tokens: int = 300) -> List[str]:
    """Chunk a file (HTML/PDF) using LangChain-aware strategies.

    - HTML: split by header structure, then recursively by characters
    - PDF: load pages, then recursively by characters
    Falls back to text extraction + simple splitter if dependencies are missing.
    """
    ext = os.path.splitext(path)[1].lower()

    # Try HTML structural splitting with token-based chunking
    if ext in (".html", ".htm"):
        try:
            from langchain_text_splitters import HTMLHeaderTextSplitter, TokenTextSplitter
            html = _read_html_raw(path)
            # Normalize HTML by promoting SEC section markers to headers for better splitting
            try:
                soup = BeautifulSoup(html, "lxml")
                # Remove scripts/styles to avoid noisy headers
                for tag in soup(["script", "style", "noscript"]):
                    tag.extract()
                SECTION_RE = re.compile(r"^\s*(PART\s+[IVX]+|Item\s+\d+[A-B]?)\b.*", re.IGNORECASE)
                for candidate in soup.find_all(["p", "div", "span", "a", "b", "strong", "font"]):
                    text = candidate.get_text(strip=True)
                    if text and len(text) < 200 and SECTION_RE.match(text):
                        candidate.name = "h2"
                html = str(soup)
            except Exception as e:
                # If normalization fails, proceed with raw HTML
                logger.debug("HTML normalization skipped due to error: %s", e)
            header_splitter = HTMLHeaderTextSplitter(headers_to_split_on=[
                ("h1", "section"),
                ("h2", "subsection"),
                ("h3", "topic"),
                ("h4", "subtopic"),
                ("h5", "detail"),
                ("h6", "subdetail"),
            ])
            header_docs = header_splitter.split_text(html)
            
            # Use token-based splitter for precise 3k token chunks
            token_splitter = TokenTextSplitter(
                chunk_size=chunk_tokens,
                chunk_overlap=overlap_tokens,
                encoding_name="cl100k_base",
                model_name="gpt-4"
            )
            docs: List[str] = []
            for d in header_docs:
                sub_docs = token_splitter.split_text(d.page_content)
                docs.extend(sub_docs)
            if docs:
                return docs
        except Exception as e:
            logger.debug("HTML header/token-based splitting failed: %s", e)
            text = extract_text_from_html(path)
            return chunk_text_langchain(text, chunk_tokens, overlap_tokens)

    # Try PDF page-wise splitting with token-based chunking
    if ext == ".pdf":
        try:
            from langchain_community.document_loaders import PyPDFLoader
            from langchain_text_splitters import TokenTextSplitter
            loader = PyPDFLoader(path)
            pages = loader.load()
            
            # Use token-based splitter for precise 3k token chunks
            token_splitter = TokenTextSplitter(
                chunk_size=chunk_tokens,
                chunk_overlap=overlap_tokens,
                encoding_name="cl100k_base",
                model_name="gpt-4"
            )
            split_docs = token_splitter.split_documents(pages)
            return [d.page_content for d in split_docs]
        except Exception as e:
            logger.debug("PDF loader/token-based splitting failed: %s", e)
        # Fallback to our pdfplumber text + splitter
        text = extract_text_from_pdf(path)
        return chunk_text_langchain(text, chunk_tokens, overlap_tokens)

    # Unknown type => use generic
    text = extract_text_auto(path)
    return chunk_text_langchain(text, chunk_tokens, overlap_tokens)


# Summary generation functions removed - using simple chunking without summaries


def extract_item_sections_from_text(text: str, items_to_capture: List[str] | None = None) -> List[Dict[str, Any]]:
    """Extract specific SEC Item sections from plain text and return their spans and text.

    This scans for headings like:
    - "Item 1A. Risk Factors"
    - "Item 7. Management's Discussion and Analysis ..."
    - "Item 8. Financial Statements and Supplementary Data"

    It is robust to case and optional trailing periods. Section end is determined by the start
    of the next "Item X" heading or end of document.

    Args:
        text: Full extracted text of a filing.
        items_to_capture: List of item identifiers to capture, e.g., ["1A", "7", "8"].
            If None, defaults to ["1A", "7", "8"].

    Returns:
        A list of dicts with keys: "item", "title", "start", "end", "text".
    """
    if items_to_capture is None:
        items_to_capture = ["1A", "7", "8"]

    # Match lines that look like Item headings.
    # Capture the item identifier (e.g., 1A, 7, 8, 7A) and the remainder of the title.
    heading_re = re.compile(r"(?im)^\s*Item\s+(?P<id>\d+[A-Z]?)\.?\s*(?P<title>.*)$")

    matches = list(heading_re.finditer(text))
    if not matches:
        return []

    # Build spans for all item headings to compute boundaries
    spans: List[Dict[str, Any]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        item_id = m.group("id").upper().strip()
        title = (m.group("title") or "").strip()
        spans.append({
            "item": item_id,
            "title": title,
            "start": start,
            "end": end,
        })

    # Filter to requested items (exact match so 7 != 7A)
    wanted_set = {s.upper() for s in items_to_capture}
    results: List[Dict[str, Any]] = []
    for sp in spans:
        if sp["item"] in wanted_set:
            seg_text = text[sp["start"]:sp["end"]]
            results.append({
                "item": sp["item"],
                "title": sp["title"],
                "start": sp["start"],
                "end": sp["end"],
                "text": seg_text,
            })

    return results