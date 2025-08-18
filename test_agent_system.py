#!/usr/bin/env python3
"""
Test script for the new agent-based RAG system.
"""

import json
import logging
from src.agents.agent_system import run_agent_query

test_queries = [
    # Simple queries
    "What was NVIDIA's total revenue in fiscal year 2024?",
    "What percentage of Google's 2023 revenue came from advertising?",

    # Comparative queries (require agent decomposition)
    "How much did Microsoft's cloud revenue grow from 2022 to 2023?",
    "Which of the three companies had the highest gross margin in 2023?",

    # Complex multi-step queries
    "Compare the R&D spending as a percentage of revenue across all three companies in 2023",
    "How did each company's operating margin change from 2022 to 2024?",
    "What are the main AI risks mentioned by each company and how do they differ?",
]

def test_agent_system():
    """Test the agent system with a sample query."""
    
    print("Testing Agent-Based RAG System")
    print("=" * 50)
    
    # Test query
    query = "Compare the R&D spending as a percentage of revenue across all three companies in 2023"
    
    print(f"Query: {query}")
    print("\nRunning through agent system...")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    
    try:
        result = run_agent_query(query, top_k=10)
        
        print("\nResult:")
        print(json.dumps(result, indent=2))
        
        # Verify key components
        print("\nSystem Analysis:")
        print(f"- Query processed: {result.get('query', 'N/A')}")
        print(f"- Sub-queries generated: {len(result.get('sub_queries', []))}")
        print(f"- Answer provided: {'Yes' if result.get('answer') else 'No'}")
        print(f"- Sources included: {len(result.get('sources', []))}")
        
        if 'orchestration_info' in result:
            orchestration = result['orchestration_info']
            print(f"- Intent detected: {orchestration.get('intent', {}).get('complexity', 'N/A')}")
            print(f"- Contexts retrieved: {orchestration.get('contexts_retrieved', 0)}")
            print(f"- Comparison analysis: {'Yes' if 'comparison_analysis' in orchestration else 'No'}")
            print(f"- Reasoning analysis: {'Yes' if 'reasoning_analysis' in orchestration else 'No'}")
        
        print("\n✅ Agent system test completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error testing agent system: {e}")
        return False

if __name__ == "__main__":
    # ran = test_agent_system()
    
    # Run a batch of predefined queries and save results for future reference
    print("\nRunning batch queries and saving results...")
    results = []
    for q in test_queries:
        if not isinstance(q, str) or not q.strip():
            continue
        try:
            logging.info("Running batch query: %s", q)
            res = run_agent_query(q, top_k=10)
            results.append({"query": q, "result": res})
        except Exception as e:
            results.append({"query": q, "error": str(e)})

    # Persist to a single JSON file under data/
    import os
    output_path = os.path.join("data", "test_queries_results.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, indent=2)
    print(f"Saved batch query results to {output_path}")
