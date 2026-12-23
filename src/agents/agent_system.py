"""
Agent-based system for RAG financial Q&A with specialized agents.

Architecture:
- Orchestrator: Master LLM that determines which agents to call
- Retriever: Uses LLM + global context to generate subqueries and retrieve relevant contexts
- Compare: Handles comparison queries between companies/years
- Reasoner: Provides reasoning and analysis on collected data
"""

import json
import os
import re
import logging
from typing import Any, Callable, Dict, List, Optional

from src.llm.agent_runtime import llm_json_call
from src.index.vector_index import query_index, load_global_context, list_known_tickers
from src.llm.gemini_client import generate_answer


logger = logging.getLogger(__name__)

MAX_CONTEXTS = 16  # excerpts passed to the answer step
MAX_VERIFY_ROUNDS = int(os.environ.get("MAX_VERIFY_ROUNDS", "3"))

ProgressFn = Callable[[str, str], None]


def select_contexts(items: List[Dict[str, Any]], limit: int = MAX_CONTEXTS) -> List[Dict[str, Any]]:
    """Drop repeated chunks, then take the best chunk of each sub-query in turn.

    Ranking by distance alone can fill the list with one company and starve the others.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in sorted(items, key=lambda x: x.get("distance", 1.0)):
        groups.setdefault(f"{item.get('sub_query')}|{item.get('target_ticker')}", []).append(item)

    picked: List[Dict[str, Any]] = []
    seen = set()
    while len(picked) < limit and any(groups.values()):
        for group in groups.values():
            while group:
                item = group.pop(0)
                meta = item.get("metadata", {})
                key = (meta.get("source_path"), meta.get("chunk_index"))
                if key not in seen:
                    seen.add(key)
                    picked.append(item)
                    break
            if len(picked) >= limit:
                break
    return picked


class RetrieverAgent:
    """Agent responsible for retrieving relevant contexts using LLM-powered subquery generation."""
    
    def __init__(self):
        pass  # No global context needed
    
    def retrieve(self, query: str, top_k: int = 10, sub_queries_override: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Generate subqueries using LLM and retrieve relevant contexts.
        
        Args:
            query: The user query
            top_k: Number of top results to return
            sub_queries_override: If provided, skip LLM proposal and use these sub-queries directly
        """
        
        logger.info("Retriever: starting retrieval | top_k=%s", top_k)
        # Generate subqueries using LLM unless override provided
        if sub_queries_override is not None and isinstance(sub_queries_override, list) and len(sub_queries_override) > 0:
            sub_queries = []
            for item in sub_queries_override[:8]:
                if isinstance(item, dict) and "query" in item:
                    sub_queries.append({
                        "query": str(item["query"]),
                        "ticker": item.get("ticker") if item.get("ticker") else None
                    })
                elif isinstance(item, str):
                    sub_queries.append({"query": str(item), "ticker": None})
        else:
            system = (
                "You are a Retriever Agent for financial 10-K documents. Given a user query, "
                "generate 3-8 specific search queries to retrieve relevant information from "
                "financial documents. For each sub-query, determine if it should target a specific "
                "company (GOOG, MSFT, NVDA) or search across all companies. "
                "Return JSON: {sub_queries: [{query: string, ticker: string|null}], reasoning: string}. "
                "Use ticker=null for general queries that should search all companies."
            )
            
            user = f"""
Query: {query}

Generate targeted search queries to answer this question.
"""

            try:
                result = llm_json_call(system, user)
                if isinstance(result, dict) and isinstance(result.get("sub_queries"), list):
                    sub_queries = []
                    for item in result["sub_queries"][:8]:  # Limit to 8 sub-queries
                        if isinstance(item, dict) and "query" in item:
                            sub_queries.append({
                                "query": str(item["query"]),
                                "ticker": item.get("ticker") if item.get("ticker") else None
                            })
                        elif isinstance(item, str):
                            # Fallback for old format - treat as general query
                            sub_queries.append({"query": str(item), "ticker": None})
                else:
                    sub_queries = []
            except Exception as e:
                logger.warning("Retriever: LLM subquery generation failed: %s", e)
                sub_queries = []

        # Heuristic augmentation/fallback for targeted retrieval
        if len(sub_queries) < 2:
            heuristic = self._heuristic_subqueries(query)
            merged = []
            seen = set()
            
            # Add existing sub_queries
            for sq in sub_queries:
                query_text = sq["query"] if isinstance(sq, dict) else str(sq)
                if query_text not in seen:
                    merged.append(sq if isinstance(sq, dict) else {"query": query_text, "ticker": None})
                    seen.add(query_text)
            
            # Add heuristic queries
            for hq in heuristic:
                query_text = hq["query"] if isinstance(hq, dict) else str(hq)
                if query_text not in seen:
                    merged.append(hq if isinstance(hq, dict) else {"query": query_text, "ticker": None})
                    seen.add(query_text)
            
            sub_queries = merged[:8] if merged else [{"query": query, "ticker": None}]
        
        logger.debug("Retriever: sub_queries=%s", sub_queries)
        # Sequential retrieval across sub-queries
        retrieved_items = self._retrieve_sequential(sub_queries, per_query_k=max(top_k, 5))
        
        # Assign stable IDs and take top_k
        flat_items = select_contexts(retrieved_items.get("items", []))
        for idx, item in enumerate(flat_items):
            item["id"] = f"ctx_{idx}"
        
        result = {
            "sub_queries": sub_queries,
            "items": flat_items,
            "total_retrieved": len(flat_items)
        }
        logger.info("Retriever: retrieved %s contexts", len(flat_items))
        return result

    def _heuristic_subqueries(self, query: str) -> List[Dict[str, Any]]:
        """Generate targeted sub-queries from known tickers/years and common phrasing."""
        q_lower = query.lower()
        name_to_ticker = {
            "google": "GOOG",
            "alphabet": "GOOG",
            "microsoft": "MSFT",
            "msft": "MSFT",
            "nvidia": "NVDA",
            "nvda": "NVDA",
        }
        mentioned: List[str] = []
        for name, ticker in name_to_ticker.items():
            if name in q_lower:
                mentioned.append(ticker)
        if not mentioned:
            try:
                mentioned = list_known_tickers()
            except Exception:
                mentioned = ["GOOG", "MSFT", "NVDA"]

        years = re.findall(r"(20\d{2})", query)
        years = list(dict.fromkeys(years)) if years else ["2024", "2023", "2022"]

        intents = [
            "revenue growth",
            "year-over-year revenue",
            "YoY revenue",
            "revenue increased",
            "results of operations revenue",
        ]

        subs: List[Dict[str, Any]] = []
        for t in mentioned:
            for y in years[:2]:
                for intent in intents:
                    subs.append({
                        "query": f"{t} {intent} {y}",
                        "ticker": t
                    })
        subs.append({"query": query.strip(), "ticker": None})
        return subs
    
    def _retrieve_sequential(self, sub_queries: List[Dict[str, Any]], per_query_k: int) -> Dict[str, Any]:
        """Run vector retrieval sequentially across sub-queries.
        
        Args:
            sub_queries: List of sub-query dictionaries with 'query' and 'ticker' fields
            per_query_k: Number of results per sub-query
        """
        results: List[Dict[str, Any]] = []

        # Process each sub-query sequentially
        for sq_dict in sub_queries:
            try:
                query_text = sq_dict["query"]
                target_ticker = sq_dict.get("ticker")
                
                res = query_index(query_text, top_k=per_query_k, ticker=target_ticker)
                bundled: List[Dict[str, Any]] = []
                for doc, meta, dist in zip(res.get("documents", []), res.get("metadatas", []), res.get("distances", [])):
                    bundled.append({
                        "document": doc,
                        "metadata": meta,
                        "distance": float(dist),
                        "sub_query": query_text,
                        "target_ticker": target_ticker
                    })
                results.append({"items": bundled})
            except Exception as e:
                # Skip failed queries and continue with next one
                logger.warning("Retriever: retrieval failed for sub_query='%s': %s", sq_dict, e)
                continue

        # Flatten and sort globally by distance
        flat: List[Dict[str, Any]] = []
        for r in results:
            flat.extend(r.get("items", []))
        flat.sort(key=lambda x: x.get("distance", 1.0))
        
        return {"items": flat}


class CompareAgent:
    """Agent specialized in handling comparison queries between companies or time periods."""
    
    def compare(self, query: str, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Perform comparison analysis on the provided contexts."""
        
        system = (
            "You are a Compare Agent for financial analysis. Given contexts from multiple "
            "companies or time periods, provide a structured comparison analysis. "
            "Focus on key metrics, trends, and differences. "
            "Return JSON: {comparison: string, key_differences: string[], metrics_compared: string[]}."
        )
        
        # Organize contexts by company and year for comparison
        context_summary = self._organize_contexts_for_comparison(contexts)
        
        user = f"""
Query: {query}

Contexts organized for comparison:
{json.dumps(context_summary, indent=2)}

Provide a detailed comparison analysis.
"""
        
        try:
            result = llm_json_call(system, user)
            if isinstance(result, dict):
                return result
        except Exception as e:
            logger.warning("Compare: LLM compare failed: %s", e)
        
        # Fallback comparison
        companies = set()
        years = set()
        for ctx in contexts:
            meta = ctx.get("metadata", {})
            if meta.get("ticker"):
                companies.add(meta["ticker"])
            if meta.get("year"):
                years.add(str(meta["year"]))
        
        return {
            "comparison": f"Comparison analysis across {len(companies)} companies and {len(years)} years based on provided contexts.",
            "key_differences": ["Financial performance varies across periods", "Different strategic focuses identified"],
            "metrics_compared": ["Revenue", "Profitability", "Growth metrics"]
        }
    
    def _organize_contexts_for_comparison(self, contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Organize contexts by company and year for easier comparison."""
        organized = {}
        
        for ctx in contexts:
            meta = ctx.get("metadata", {})
            ticker = meta.get("ticker", "Unknown")
            year = str(meta.get("year", "Unknown"))
            
            if ticker not in organized:
                organized[ticker] = {}
            if year not in organized[ticker]:
                organized[ticker][year] = []
            
            organized[ticker][year].append({
                "excerpt": ctx.get("document", ""),
                "chunk_index": meta.get("chunk_index")
            })
        
        return organized


class ReasonerAgent:
    """Agent specialized in providing reasoning and analysis on collected data."""
    
    def reason(self, query: str, contexts: List[Dict[str, Any]], analysis_type: str = "general") -> Dict[str, Any]:
        """Provide reasoning and analysis on the collected data."""
        
        system = (
            "You are a Reasoner Agent for financial analysis. Given contexts and a query, "
            "provide deep reasoning and analysis. Identify patterns, trends, implications, "
            "and insights that go beyond surface-level information. "
            "Return JSON: {reasoning: string, key_insights: string[], implications: string[], confidence_level: string}."
        )
        
        # Prepare context summary for reasoning
        context_info = []
        for i, ctx in enumerate(contexts):
            meta = ctx.get("metadata", {})
            context_info.append({
                "index": i + 1,
                "company": meta.get("ticker"),
                "year": meta.get("year"),
                "excerpt": ctx.get("document", "")
            })
        
        user = f"""
Query: {query}
Analysis Type: {analysis_type}

Contexts for reasoning:
{json.dumps(context_info, indent=2)}

Provide deep reasoning and analysis with insights and implications.
"""
        
        try:
            result = llm_json_call(system, user)
            if isinstance(result, dict):
                return result
        except Exception as e:
            logger.warning("Reasoner: LLM reasoning failed: %s", e)
        
        # Fallback reasoning
        companies = set()
        years = set()
        for ctx in contexts:
            meta = ctx.get("metadata", {})
            if meta.get("ticker"):
                companies.add(meta["ticker"])
            if meta.get("year"):
                years.add(str(meta["year"]))
        
        return {
            "reasoning": f"Analysis based on {len(contexts)} contexts spanning {len(companies)} companies over {len(years)} years.",
            "key_insights": [
                "Financial data shows varying performance across companies",
                "Temporal trends indicate market dynamics",
                "Strategic differences emerge from document analysis"
            ],
            "implications": [
                "Investment decisions should consider company-specific factors",
                "Market conditions affect all companies but with different impacts"
            ],
            "confidence_level": "moderate"
        }


class VerifierAgent:
    """Agent that verifies sufficiency of contexts and proposes improved sub-queries if needed."""
    
    def verify(self, query: str, contexts: List[Dict[str, Any]], max_contexts: int = MAX_CONTEXTS) -> Dict[str, Any]:
        """Return {sufficient: bool, reason: str, improved_sub_queries: [{query, ticker|null}]}"""
        # Prepare compact summary of current contexts
        compact = []
        for ctx in contexts[:max_contexts]:
            meta = ctx.get("metadata", {})
            compact.append({
                "company": meta.get("ticker"),
                "year": meta.get("year"),
                "excerpt": ctx.get("document") or ""
            })
        
        system = (
            "You are a Retrieval Verifier Agent for 10-K based Q&A. Given a user question and the current "
            "retrieved excerpts, determine if there is enough explicit evidence to answer precisely. "
            "If insufficient, propose 3-8 improved and highly targeted search queries that the retriever "
            "should run next. Each query may optionally specify a ticker (GOOG, MSFT, NVDA) and/or year. "
            "Favor concrete financial terms, synonyms, and section names (e.g., 'Results of Operations', "
            "'Operating margin', 'operating income as a percentage of revenue'). Return strict JSON: "
            "{sufficient: boolean, reason: string, improved_sub_queries: [{query: string, ticker: string|null}]}."
        )
        user = (
            f"Question: {query}\n\n"
            f"Current contexts (company, year, excerpt):\n{json.dumps(compact, ensure_ascii=False)}\n\n"
            "Decide sufficiency and optionally propose improved sub-queries. Return only JSON."
        )
        try:
            out = llm_json_call(system, user)
            if isinstance(out, dict):
                # Normalize schema
                sqs = out.get("improved_sub_queries", []) or []
                normalized: List[Dict[str, Any]] = []
                for item in sqs[:8]:
                    if isinstance(item, dict) and "query" in item:
                        normalized.append({
                            "query": str(item["query"]),
                            "ticker": item.get("ticker") if item.get("ticker") else None
                        })
                    elif isinstance(item, str):
                        normalized.append({"query": str(item), "ticker": None})
                return {
                    "sufficient": bool(out.get("sufficient", False)),
                    "reason": str(out.get("reason", "")),
                    "improved_sub_queries": normalized
                }
        except Exception as e:
            logger.warning("Verifier: LLM verification failed: %s", e)
        
        # Fallback heuristic sufficiency: require presence of numeric indicators tied to the concept
        text_blob = "\n".join([(c.get("document") or "") for c in contexts[:max_contexts]]).lower()
        has_numbers = any(ch.isdigit() for ch in text_blob)
        keywords = ["operating margin", "operating income", "percentage of revenue", "%" ]
        has_keywords = any(k in text_blob for k in keywords)
        sufficient = has_numbers and has_keywords
        improved: List[Dict[str, Any]] = []
        if not sufficient:
            # Propose generic improved queries focusing on explicit metrics
            improved = [
                {"query": f"GOOG operating margin 2022", "ticker": "GOOG"},
                {"query": f"GOOG operating margin 2024", "ticker": "GOOG"},
                {"query": f"MSFT operating margin 2022", "ticker": "MSFT"},
                {"query": f"MSFT operating margin 2024", "ticker": "MSFT"},
                {"query": f"NVDA operating margin 2022", "ticker": "NVDA"},
                {"query": f"NVDA operating margin 2024", "ticker": "NVDA"},
            ]
        return {"sufficient": sufficient, "reason": "heuristic", "improved_sub_queries": improved}


class OrchestratorAgent:
    """Master orchestrator that determines which agents to call based on the query."""
    
    def __init__(self, on_progress: Optional[ProgressFn] = None):
        self.progress: ProgressFn = on_progress or (lambda agent, message: None)
        self.retriever = RetrieverAgent()
        self.comparer = CompareAgent()
        self.reasoner = ReasonerAgent()
    
    def orchestrate(self, query: str, top_k: int = 10) -> Dict[str, Any]:
        """Main orchestration method that determines the workflow based on query.
        
        Args:
            query: The user query
            top_k: Number of top results to return
        """
        
        logger.info("Orchestrator: received query | top_k=%s", top_k)
        # Determine query intent and required agents
        self.progress("Orchestrator", "Working out what the question needs")
        intent = self._analyze_query_intent(query)
        logger.debug("Orchestrator: intent=%s", intent)
        
        # Always start with retrieval
        retrieval_result = self.retriever.retrieve(query, top_k)
        contexts = retrieval_result["items"]
        sub_queries = retrieval_result["sub_queries"]
        self.progress("Retriever", f"Ran {len(sub_queries)} searches, kept {len(contexts)} excerpts")

        # Verification & reformulation loop (up to MAX_VERIFY_ROUNDS attempts)
        verifier = VerifierAgent()
        verification_history: List[Dict[str, Any]] = []
        attempts = 0
        seen_queries = set([f"{sq.get('query')}|{sq.get('ticker')}" for sq in sub_queries])
        while attempts < MAX_VERIFY_ROUNDS:
            attempts += 1
            verdict = verifier.verify(query, contexts)
            verification_history.append({
                "attempt": attempts,
                "sufficient": verdict.get("sufficient", False),
                "reason": verdict.get("reason", ""),
                "proposed": verdict.get("improved_sub_queries", [])
            })
            self.progress("Verifier", "Evidence is enough" if verdict.get("sufficient") else "Evidence is thin, looking for more")
            if verdict.get("sufficient", False):
                logger.info("Orchestrator: contexts sufficient after attempt %s", attempts)
                break
            improved: List[Dict[str, Any]] = [
                sq for sq in verdict.get("improved_sub_queries", []) if isinstance(sq, dict) and "query" in sq
            ]
            # Deduplicate against seen queries
            deduped: List[Dict[str, Any]] = []
            for sq in improved:
                key = f"{sq.get('query')}|{sq.get('ticker')}"
                if key not in seen_queries:
                    deduped.append(sq)
                    seen_queries.add(key)
            if not deduped:
                logger.debug("Orchestrator: no new improved sub-queries; stopping verification loop")
                break
            # Re-run retrieval with improved sub-queries
            logger.info("Orchestrator: re-running retrieval with %s improved sub-queries", len(deduped))
            retrieval_result = self.retriever.retrieve(query, top_k, sub_queries_override=deduped)
            # Keep the best of both rounds instead of discarding the first one
            contexts = select_contexts(contexts + retrieval_result["items"])
            self.progress("Retriever", f"Ran {len(deduped)} more searches, kept {len(contexts)} excerpts")
            # Merge sub-queries to keep full trace (original + improved)
            sub_queries = sub_queries + deduped
        
        # Initialize result structure
        result = {
            "query": query,
            "sub_queries": sub_queries,
            "intent": intent,
            "contexts_retrieved": len(contexts),
            "verification": {
                "attempts": attempts,
                "history": verification_history,
            },
        }
        
        # Apply additional agents based on intent
        if intent.get("requires_comparison", False):
            logger.info("Orchestrator: running CompareAgent")
            self.progress("Comparer", "Comparing companies and years")
            comparison_result = self.comparer.compare(query, contexts)
            result["comparison_analysis"] = comparison_result
        
        if intent.get("requires_reasoning", False):
            logger.info("Orchestrator: running ReasonerAgent")
            self.progress("Reasoner", "Looking for trends and causes")
            reasoning_result = self.reasoner.reason(query, contexts, intent.get("reasoning_type", "general"))
            result["reasoning_analysis"] = reasoning_result
        
        # Generate final answer using the existing generate_answer function
        retrieval_items = []
        for ctx in contexts:
            meta = ctx.get("metadata", {})
            retrieval_items.append({
                "company": meta.get("ticker"),
                "year": meta.get("year"),
                "excerpt": ctx.get("document", ""),
                "source": meta.get("source_path"),
                "source_url": meta.get("source_url"),
                "section": meta.get("section_item"),
                "chunk_index": meta.get("chunk_index"),
            })
        
        plan_payload = {"type": "multi", "sub_queries": sub_queries}
        # Earlier builds computed these analyses but never passed them to the answer step
        notes = {k: result[k] for k in ("comparison_analysis", "reasoning_analysis") if result.get(k)}
        if notes:
            plan_payload["unverified_agent_notes"] = notes
        logger.info("Orchestrator: generating final answer")
        self.progress("Writer", "Writing the answer from the excerpts")
        final_answer = generate_answer(query, retrieval_items, plan_payload)
        
        # Merge results
        final_answer.update({
            "orchestration_info": result,
            "sub_queries": sub_queries  # Ensure sub_queries are in the final result
        })
        
        logger.info("Orchestrator: done")
        return final_answer
    
    def _analyze_query_intent(self, query: str) -> Dict[str, Any]:
        """Analyze query to determine which agents are needed."""
        
        system = (
            "You are a Query Intent Analyzer. Analyze the user query and determine what type of "
            "analysis is needed. Consider if the query requires comparison between companies/periods, "
            "deep reasoning/analysis, or just information retrieval. "
            "Return JSON: {requires_comparison: boolean, requires_reasoning: boolean, reasoning_type: string, complexity: string}."
        )
        
        user = f"Query: {query}\n\nAnalyze the intent and requirements."
        
        try:
            result = llm_json_call(system, user)
            if isinstance(result, dict) and result:
                return result
        except Exception as e:
            logger.warning("Orchestrator: intent analysis LLM failed: %s", e)
        
        # Fallback intent analysis based on keywords
        query_lower = query.lower()
        
        requires_comparison = any(word in query_lower for word in [
            "compare", "vs", "versus", "difference", "between", "higher", "lower", 
            "better", "worse", "more", "less", "which company"
        ])
        
        requires_reasoning = any(word in query_lower for word in [
            "why", "how", "explain", "analyze", "reason", "because", "impact", 
            "implication", "trend", "pattern", "insight"
        ])
        
        complexity = "high" if (requires_comparison and requires_reasoning) else "medium" if (requires_comparison or requires_reasoning) else "low"
        
        return {
            "requires_comparison": requires_comparison,
            "requires_reasoning": requires_reasoning,
            "reasoning_type": "financial" if any(word in query_lower for word in ["revenue", "profit", "growth", "financial"]) else "general",
            "complexity": complexity
        }


# Main entry point for the agent system
def run_agent_query(query: str, top_k: int = 10, on_progress: Optional[ProgressFn] = None) -> Dict[str, Any]:
    """Main entry point for running queries through the agent system.
    
    Args:
        query: The user query
        top_k: Number of top results to return
        on_progress: Called with (agent, message) as each step starts or finishes
    """
    orchestrator = OrchestratorAgent(on_progress)
    return orchestrator.orchestrate(query, top_k)
