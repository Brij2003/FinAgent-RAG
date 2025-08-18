# Design (1 page)

## Chunking Strategy
- Priority capture of SEC Items 1A (Risk Factors), 7 (MD&A), 8 (Financials) using regex over extracted text, then large character chunks: 12k chars with 1k overlap to preserve continuity for numerics and cross-sentential references.
- General coverage with LangChain-aware splitting:
  - HTML: promote Item/Part markers to headers, split by HTML headers, then token-based 3k token chunks (+300 overlap), fallback to char-based.
  - PDF: page-wise loading via PyPDF with token-based splitting, fallback to pdfplumber + token/char splitter.
- Rationale: Hybrid structure-aware + token-aware ensures section fidelity for financial tables and narrative analysis while keeping retrieval recall high.

## Embedding Model Choice
- Model: `sentence-transformers/all-MiniLM-L6-v2` with normalized, float32 embeddings.
- Why: Balanced speed/quality for 12k+ chunks, widely used baseline, small memory footprint; normalization makes cosine similarity a dot-product for efficient NumPy search.
- Tradeoffs: Larger models (mpnet, e5-large) can yield better semantic alignment but are heavier; for local/offline and fast iteration this choice is pragmatic.

## Retrieval & Indexing
- Storage: NumPy arrays persisted under `data/index/` (`embeddings.npy`, `docs.json`, `metas.json`).
- Search: Cosine similarity via matrix–vector multiply and top-k selection with `argpartition` then full sort.
- Metadata: ticker, year, chunk_index, source_path; flags for priority sections enable mixing targeted and general chunks.

## Agent/Query Decomposition
- Orchestrator: classifies intent (compare/reason) and drives loop.
- Retriever: LLM-assisted sub-query generation (3–8), ticker scoping when relevant; sequential retrieval per sub-query; global re-rank by distance; heuristic fallbacks when LLM unavailable.
- Verifier: Judges sufficiency of contexts; proposes improved sub-queries; up to 3 verification loops with deduped reformulations.
- Compare Agent: Groups contexts by ticker/year and prompts LLM for structured comparison (fallback template when offline).
- Reasoner Agent: Summarizes top contexts and prompts LLM for insights/implications (fallback template when offline).
- Final Synthesis: Gemini-based `generate_answer` with strict guardrails; robust JSON parsing and safe fallbacks when API key is absent.

## Guardrails & Scope
- Refuse out-of-scope or insufficient-context queries; cite only from provided excerpts.
- Always return structured JSON with sources and sub-queries; normalize NBSP/hex escapes; strip trailing commas.

## Notable Challenges/Decisions
- Table fidelity in HTML: convert tables to minimal Markdown text to preserve headers and numeric alignment for retrieval.
- Balancing chunk size vs. recall: larger 12k character chunks favored to capture financial statements without fragmentation; mitigated with token-based sub-splitting where possible.
- Robust JSON from LLMs: implemented multi-step sanitization to withstand fenced code, hex escapes, and trailing commas.
- Offline resiliency: all agents have deterministic fallbacks so demos run even without `GOOGLE_API_KEY`.

## How to Reproduce
1. Build index: `python rag_fin_qa.py --build`
2. Quick demo: `python scripts/quick_demo.py`
3. Samples (5 types): `python scripts/generate_sample_outputs.py` (or reuse `data/test_queries_results.json`)


