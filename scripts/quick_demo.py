#!/usr/bin/env python3
"""
Quick demo script showcasing:
- Simple query
- Comparative query
- Agent decomposition trace for a complex query

Outputs a concise, readable transcript to stdout (< 3 minutes runtime depending on index size).
"""

import os
import json
import logging
from typing import Any, Dict

from dotenv import load_dotenv

from src.utils.paths import ensure_directories
from src.agents.agent_system import run_agent_query


def pretty(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def main() -> None:
    load_dotenv()
    ensure_directories()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    # 1) Simple query
    simple_q = "What was NVIDIA's total revenue in fiscal year 2024?"
    print("\n=== Simple Query ===")
    print(f"Q: {simple_q}")
    simple_res = run_agent_query(simple_q, top_k=8)
    print("Answer:")
    print(simple_res.get("answer", "(no answer)"))
    print("Sources:")
    print(len(simple_res.get("sources", [])))

    # 2) Comparative query
    comp_q = "Which of the three companies had the highest gross margin in 2023?"
    print("\n=== Comparative Query ===")
    print(f"Q: {comp_q}")
    comp_res = run_agent_query(comp_q, top_k=10)
    print("Answer:")
    print(comp_res.get("answer", "(no answer)"))
    orchestration = comp_res.get("orchestration_info", {})
    print("Comparison analysis present:", "comparison_analysis" in orchestration)

    # 3) Complex query with agent decomposition
    complex_q = "Compare the R&D spending as a percentage of revenue across all three companies in 2023"
    print("\n=== Complex Query With Agent Decomposition ===")
    print(f"Q: {complex_q}")
    complex_res = run_agent_query(complex_q, top_k=10)
    print("Sub-queries:")
    print(len(complex_res.get("sub_queries", [])))
    print("Verification attempts:")
    orch = complex_res.get("orchestration_info", {})
    ver = orch.get("verification", {})
    print(ver.get("attempts", 0))
    print("Answer:")
    print(complex_res.get("answer", "(no answer)"))

    # Optional: save a concise transcript under data/samples/demo_transcript.json
    payload = {
        "simple": {"query": simple_q, "answer": simple_res.get("answer"), "sources_count": len(simple_res.get("sources", []))},
        "comparative": {"query": comp_q, "answer": comp_res.get("answer"), "has_comparison": "comparison_analysis" in orchestration},
        "complex": {
            "query": complex_q,
            "sub_queries": len(complex_res.get("sub_queries", [])),
            "verification_attempts": ver.get("attempts", 0),
            "answer": complex_res.get("answer"),
        },
    }

    out_dir = os.path.join("data", "samples")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "demo_transcript.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print("\nSaved demo transcript to data/samples/demo_transcript.json")


if __name__ == "__main__":
    main()


