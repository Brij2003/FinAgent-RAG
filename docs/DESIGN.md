# Design (1 page)

## Chunking Strategy
- Chunks of about 900 characters, broken at line ends and never across an SEC Item heading, with two lines of overlap.
- Why so small: MiniLM reads only the first 256 tokens of a text. The earlier 12k-character and 3k-token chunks left most of each filing unsearchable.
- Company, year and Item are embedded with each chunk, because filings repeat near-identical passages every year.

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
- Robust JSON from LLMs: implemented multi-step sanitization to withstand fenced code, hex escapes, and trailing commas.
- Offline resiliency: all agents have deterministic fallbacks so demos run even without `GOOGLE_API_KEY`.

## How to Reproduce
1. Build index: `python rag_fin_qa.py --build`
2. Quick demo: `python scripts/quick_demo.py`
3. Samples (5 types): `python scripts/generate_sample_outputs.py` (or reuse `data/test_queries_results.json`)


