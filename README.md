# Multi-Agent RAG Financial Q&A System

An advanced multi-agent Retrieval-Augmented Generation (RAG) system for intelligent financial analysis over 10-K filings from Google (GOOG), Microsoft (MSFT), and NVIDIA (NVDA) spanning 2022-2024. The system employs sophisticated agent orchestration, LLM-powered query decomposition, and parallel retrieval for comprehensive financial insights.

## 🏗️ Architecture Overview

This system implements a **multi-agent architecture** with specialized agents:

- **🎯 Orchestrator Agent**: Master coordinator that analyzes query intent and determines which specialized agents to deploy
- **🔍 Retriever Agent**: Uses LLM-powered subquery generation and parallel vector retrieval for comprehensive context gathering
- **⚖️ Compare Agent**: Specialized in handling comparison queries between companies, time periods, and financial metrics
- **🧠 Reasoner Agent**: Provides deep analysis, pattern recognition, and strategic insights beyond surface-level information

## ✨ Key Features

- **🤖 Intelligent Agent Orchestration**: Automatic query intent analysis and multi-agent coordination
- **🔄 LLM-Powered Subquery Generation**: Dynamic query decomposition for comprehensive information retrieval
- **⚡ Parallel Processing**: Concurrent retrieval across multiple subqueries for enhanced performance
- **📊 Advanced Financial Analysis**: Specialized comparison and reasoning capabilities for complex financial queries
- **🛡️ Robust Guardrails**: Multi-layer prompt engineering with scope restrictions and injection protection
- **🔗 Automated SEC Data Pipeline**: Built-in scraper for 10-K filings with proper SEC compliance
- **🎯 Vector-Based Retrieval**: Sentence-transformers embeddings with NumPy-based similarity search
- **📋 Structured JSON Output**: Consistent, machine-readable responses with comprehensive source attribution

## 🌐 Web App

A chat page that shows each agent's step live, then an answer whose citations open the exact 10-K excerpt.

```bash
pip install -r requirements-web.txt     # light runtime, no PyTorch
cp env.example .env                     # set GOOGLE_API_KEY and SEC_USER_AGENT
python scrape_filings.py                # download the nine 10-Ks from SEC EDGAR
python scripts/build_index.py
uvicorn web.app:app --reload            # http://127.0.0.1:8000
```

**Deploy to Render:** New > Blueprint, pick this repository and branch. `render.yaml` sets everything up and asks for
`GOOGLE_API_KEY` and `SEC_USER_AGENT`. The free plan sleeps when idle, so the first visit can be slow.

**Limits:** 10 questions an hour per visitor and 100 a day in total (`PER_IP_HOURLY`, `DAILY_LIMIT`), kept in memory.

**Tests:** `pip install -r requirements-dev.txt && python -m pytest tests` (offline apart from the model download, fake Gemini).

The web app, tests and retrieval fixes were built with AI assistance (Claude).

## 🚀 Quick Start

### 1. Environment Setup

Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configuration

Copy the example env file and edit with your values:
```bash
cp env.example .env
# On Windows PowerShell:
Copy-Item env.example .env
```

Then open `.env` and set at least `GOOGLE_API_KEY`.

### 3. Data Acquisition

**Option A - Automated Scraping (Recommended):**
```bash
python scrape_filings.py --tickers GOOG MSFT NVDA --years 2022 2023 2024
```

**Option B - Manual Download:**
Place 10-K filings in `filings/` directory with naming pattern: `<TICKER>_<YEAR>_10K.(pdf|html)`

### 4. Build Vector Index

```bash
python rag_fin_qa.py --build
```

### 5. Query the System

You can now use the new interactive CLI via `main.py` or the existing script.

```bash
# Interactive CLI (recommended)
python main.py --build  # first time to build the index
python main.py          # interactive prompt; type your question when prompted

# Existing script remains available
python rag_fin_qa.py --query "Compare the revenue growth strategies of Google and Microsoft" --verbose

# Enable debug logs via env var
export RAG_DEBUG=1  # Windows PowerShell: $env:RAG_DEBUG=1
python main.py
```

## 🔧 Advanced Usage

### Custom Query Parameters

```bash
# Retrieve more context per subquery
python rag_fin_qa.py --query "Your question here" --top_k 10

# Build index only
python rag_fin_qa.py --build

# Query with different retrieval depth
python rag_fin_qa.py --query "Complex analysis question" --top_k 15
```

### Programmatic Usage

```python
from src.agents.agent_system import run_agent_query

# Run a query through the agent system
result = run_agent_query("Which company has the strongest competitive moat?", top_k=8)
print(json.dumps(result, indent=2))
```

## 🏛️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Orchestrator Agent                          │
│  (Query Intent Analysis & Agent Coordination)                  │
└─────────────────────┬───────────────────────────────────────────┘
                      │
          ┌───────────┼───────────┐
          │           │           │
    ┌─────▼─────┐ ┌───▼────┐ ┌────▼─────┐
    │ Retriever │ │Compare │ │ Reasoner │
    │   Agent   │ │ Agent  │ │  Agent   │
    └───────────┘ └────────┘ └──────────┘
          │
    ┌─────▼─────┐
    │  Vector   │
    │   Index   │
    │(Embeddings│
    │ + Chunks) │
    └───────────┘
```

## 📁 Project Structure

```
project-18-08/
├── rag_fin_qa.py                 # Main CLI entrypoint
├── scrape_filings.py            # SEC EDGAR scraper
├── requirements.txt             # Python dependencies
├── test_agent_system.py         # Agent system tests
├── src/
│   ├── agents/
│   │   └── agent_system.py      # Multi-agent orchestration system
│   ├── llm/
│   │   ├── gemini_client.py     # Gemini API client with guardrails
│   │   └── agent_runtime.py     # LLM runtime for agents
│   ├── index/
│   │   ├── embedder.py          # Sentence-transformers wrapper
│   │   └── vector_index.py      # Vector similarity search
│   ├── ingestion/
│   │   └── extractor.py         # Text extraction and chunking
│   ├── query/
│   │   └── (removed)            # Legacy query module removed
│   └── utils/
│       └── paths.py             # Path management utilities
├── data/                        # Generated indices and cached data
│   ├── index/                   # Vector embeddings and metadata
│   └── text/                    # Extracted text files
└── filings/                     # 10-K filing documents
```

## 🛡️ Security & Guardrails

### Multi-Layer Protection

1. **Prompt-Level Guardrails**: Explicit scope restrictions and injection prevention
2. **Content Filtering**: Automatic refusal of out-of-scope queries
3. **Source Attribution**: All responses include verifiable source citations
4. **Context Validation**: Ensures answers derive only from provided financial documents

### Compliance Features

- SEC-compliant user agent strings for web scraping
- Proper rate limiting for SEC API requests
- Comprehensive audit trail with source tracking
- Structured JSON output for regulatory documentation

## 🎯 Query Types & Capabilities

### Supported Query Categories

1. **📊 Financial Metrics**: Revenue, margins, growth rates, profitability analysis
2. **⚖️ Company Comparisons**: Side-by-side analysis across companies and time periods
3. **📈 Trend Analysis**: Year-over-year changes and multi-period insights
4. **🎯 Strategic Analysis**: Business strategy, competitive positioning, risk assessment
5. **🔍 Specific Information**: Targeted data extraction from specific filings

### Example Queries

```bash
# Financial Performance
"What was NVIDIA's revenue growth rate from 2022 to 2024?"

# Comparative Analysis  
"Compare the R&D spending as percentage of revenue across all three companies"

# Strategic Insights
"What are the key artificial intelligence initiatives mentioned by each company?"

# Risk Assessment
"What are the primary cybersecurity risks identified by Microsoft in their latest filing?"

# Trend Analysis
"How has Google's cloud revenue evolved over the past three years?"
```

## 🔬 Technical Details

### Vector Retrieval System
- **Embeddings**: all-MiniLM-L6-v2 through FastEmbed (ONNX), or sentence-transformers
- **Storage**: NumPy-based similarity search with metadata indexing  
- **Chunking**: about 900 characters, broken at line ends and SEC Item headings
- **Retrieval**: Cosine similarity with configurable top-k results

### LLM Integration
- **Primary Model**: Google Gemini, set with `GEMINI_MODEL` (default `gemini-3.8-flash`)
- **Fallback Handling**: Graceful degradation when API unavailable
- **JSON Parsing**: Robust extraction with multiple parsing strategies
- **Context Management**: Intelligent context window optimization

### Agent Communication
- **Parallel Execution**: ThreadPoolExecutor for concurrent operations
- **Intent Analysis**: LLM-powered query classification and routing
- **Result Synthesis**: Multi-agent output aggregation and ranking

## 🧪 Testing

Run the test suite to verify system functionality:

```bash
python test_agent_system.py
```

The test suite covers:
- Agent orchestration workflows
- Query decomposition accuracy  
- Retrieval system performance
- JSON output validation
- Error handling and edge cases

## 🤝 Contributing

This system is designed for extensibility. Key extension points:

- **Custom Agents**: Add specialized agents in `src/agents/`
- **New Data Sources**: Extend ingestion pipeline in `src/ingestion/`
- **Alternative LLMs**: Implement new clients in `src/llm/`
- **Enhanced Retrieval**: Modify vector search in `src/index/`

## 📄 License & Compliance

This project includes SEC data scraping capabilities. When using the scraper:
- Comply with SEC's fair access guidelines
- Include proper contact information in user agent strings
- Respect rate limits and server resources
- Use scraped data in accordance with SEC terms of service

## 🆘 Troubleshooting

### Common Issues

**"No API key found"**: Ensure `GOOGLE_API_KEY` is set in your `.env` file

**"No filings found"**: Run the scraper or manually place filings in the `filings/` directory

**"Index not found"**: Run `python rag_fin_qa.py --build` to create the vector index

**"Empty results"**: Check that your query is within scope (GOOG/MSFT/NVDA, 2022-2024)

### Debug Mode

Enable verbose logging by setting environment variable:
```bash
export RAG_DEBUG=1
python rag_fin_qa.py --query "Your question"
```

## 📦 Deliverables (Assignment Checklist)

- Source code with `requirements.txt` (see repository root)
- Sample outputs for five query types: generated under `data/samples/` using:
  ```bash
  python scripts/generate_sample_outputs.py           # uses cache if available
  # or
  python scripts/generate_sample_outputs.py --run     # run fresh queries
  ```
- Quick demo (simple, comparative, and agent decomposition):
  ```bash
  python scripts/quick_demo.py
  ```
- Brief design doc: `docs/DESIGN.md`

Tip: You can also precompute a cache of results via the included batch runner:
```bash
python test_agent_system.py  # writes data/test_queries_results.json
```