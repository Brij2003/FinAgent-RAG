"""Offline tests: small made-up filings, the real embedding model and a fake Gemini."""

import json

import pytest
from fastapi.testclient import TestClient

import scrape_filings
from src.index import vector_index
from src.ingestion.extractor import chunk_filing
from src.llm import gemini_client
from web import app as web

FILLER = "<p>" + "The company describes general matters and ordinary operations here. " * 40 + "</p>"


def filing(name: str, revenue: str) -> str:
    return (
        "<html><body><ix:header>HIDDENXBRL</ix:header><p>Item 1. Business</p>" + FILLER * 3
        + "<p>Item 7. Management's Discussion</p>" + FILLER * 3
        + f"<table><tr><td>{name} total revenue</td><td></td><td>$</td><td>{revenue}</td></tr></table>"
        + "<p>Item 8. Financial Statements</p>" + FILLER + "</body></html>"
    )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "filings").mkdir()
    for t, rev in {"GOOG": "111", "MSFT": "222", "NVDA": "333"}.items():
        (tmp_path / f"filings/{t}_2024_10K.html").write_text(filing(t, rev))
    (tmp_path / "filings/sources.json").write_text(json.dumps({"NVDA_2024_10K.html": "https://www.sec.gov/x"}))
    vector_index._cache.update(emb=None, docs=None, metas=None)
    vector_index.build_index()

    prompts = []

    def fake(_client, prompt, model_name=None):
        prompts.append(prompt)
        if "Intent Analyzer" in prompt:
            return '{"requires_comparison": true, "requires_reasoning": false}'
        if "Retriever Agent" in prompt:
            return '{"sub_queries": [{"query": "total revenue", "ticker": "NVDA"}, {"query": "total revenue", "ticker": "MSFT"}]}'
        if "Verifier Agent" in prompt:
            return '{"sufficient": true}'
        if "Compare Agent" in prompt:
            return '{"comparison": "NVDA is larger"}'
        return '{"answer": "NVDA had 333 [1].", "reasoning": "From the table.", "citations": [1, 99, "x"]}'

    monkeypatch.setattr(gemini_client, "GOOGLE_API_KEY", "test")
    monkeypatch.setattr(gemini_client, "_configure_client", lambda: object())
    monkeypatch.setattr(gemini_client, "generate_json_text", fake)
    monkeypatch.setattr(web, "limiter", web.Limiter(per_ip=2, daily=3))
    web.cache.clear()
    c = TestClient(web.app)
    c.prompts = prompts
    yield c
    vector_index._cache.update(emb=None, docs=None, metas=None)


def ask(client, query, ip="1.1.1.1"):
    res = client.post("/api/ask", json={"query": query}, headers={"x-forwarded-for": ip})
    events = []
    for block in res.text.split("\n\n"):
        if block.startswith("event: "):
            name, data = block.split("\n", 1)
            events.append((name[7:], json.loads(data[6:])))
    return res, events


def test_answer_streams_steps_and_cites_the_right_table(client):
    res, events = ask(client, "Compare NVIDIA and Microsoft revenue")
    assert res.status_code == 200
    assert [d["agent"] for e, d in events if e == "step"] == ["Orchestrator", "Retriever", "Verifier", "Comparer", "Writer"]
    result = events[-1][1]
    assert events[-1][0] == "answer"
    # Both companies' revenue rows sit deep in their filings and must reach the writer
    text = "\n".join(s["excerpt"] for s in result["sources"])
    assert "| $ | 333 |" in text and "| $ | 222 |" in text and "111" not in text
    assert [s["n"] for s in result["sources"] if s["cited"]] == [1]
    assert any(s["url"] == "https://www.sec.gov/x" for s in result["sources"])
    assert "NVDA is larger" in client.prompts[-1]


def test_repeat_question_uses_cache_and_limits_apply(client):
    ask(client, "What was total revenue?")
    calls = len(client.prompts)
    _, events = ask(client, "what was  TOTAL revenue?")
    assert events[-1][0] == "answer" and len(client.prompts) == calls
    ask(client, "A second question")
    assert ask(client, "A third question")[0].status_code == 429
    assert ask(client, "Another visitor", ip="2.2.2.2")[0].status_code == 200
    assert ask(client, "Over daily cap", ip="3.3.3.3")[0].status_code == 429


def test_llm_failure_is_reported_and_not_cached(client, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("quota")

    monkeypatch.setattr(gemini_client, "generate_json_text", broken)
    _, events = ask(client, "What was total revenue?")
    assert events[-1][0] == "failed" and "quota" not in events[-1][1]["message"]
    assert not web.cache


def test_missing_key_and_bad_input(client, monkeypatch):
    assert client.post("/api/ask", json={"query": "hi"}).status_code == 422
    monkeypatch.setattr(gemini_client, "GOOGLE_API_KEY", "")
    assert ask(client, "What was total revenue?")[0].status_code == 503
    assert client.get("/api/health").json()["ok"] is False


def test_chunks_are_small_complete_and_tagged():
    text = "Item 7. MD&A\n" + "word " * 1000 + "\n" + "x" * 2500 + "\nItem 8. Statements\nend"
    chunks = list(chunk_filing(text))
    assert max(len(c) for c, _ in chunks) <= 900
    joined = "".join(c for c, _ in chunks)
    assert joined.count("word") >= 1000 and joined.count("x") >= 2500
    assert chunks[0][1] == "7" and chunks[-1] == ("Item 8. Statements\nend", "8")


def test_old_10k_is_found_in_older_sec_pages(monkeypatch):
    page = {"form": ["10-K"], "filingDate": ["2023-02-03"], "reportDate": ["2022-12-31"],
            "accessionNumber": ["1-23-4"], "primaryDocument": ["a.htm"]}

    class Resp:
        def raise_for_status(self): ...
        def json(self): return page

    monkeypatch.setattr(scrape_filings.requests, "get", lambda *a, **k: Resp())
    monkeypatch.setattr(scrape_filings.time, "sleep", lambda s: None)
    subs = {"filings": {"recent": {"form": ["4"], "filingDate": ["2026-01-01"]}, "files": [{"name": "old.json"}]}}
    assert scrape_filings.find_10k_for_year(subs, "2022") == {"accession": "1-23-4", "primary": "a.htm"}
