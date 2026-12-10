"""API tests. They replace the RAG chain with a fake, so they need no model,
no vector store and no API key, and they run in about a second.

Run from the project root:
    pip install pytest httpx
    pytest -q
"""

import pytest

from fastapi.testclient import TestClient

import app.main as main_module

# TestClient used WITHOUT "with" does not run the startup warm-up, so no models load.

client = TestClient(main_module.app)

FAKE_RESULT = {
    "answer": "Multi-head attention runs several attention functions in parallel [1].",
    "sources": [
        {"id": 1, "filename": "Attention is all you need.pdf", "page": 5, "distance": 0.875}
    ],
    "grounded": True,
}


def fake_answer(question: str, k: int = 5) -> dict:
    return FAKE_RESULT


def test_question_returns_answer_and_sources(monkeypatch):
    monkeypatch.setattr(main_module, "answer_question", fake_answer)
    response = client.post("/questions", json={"question": "What is multi-head attention?"})
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["sources"][0]["filename"] == "Attention is all you need.pdf"
    assert body["sources"][0]["page"] == 5
    assert "latency_s" in body



def test_ungrounded_answer_is_passed_through(monkeypatch):
    monkeypatch.setattr(
        main_module,
        "answer_question",
        lambda q, k=5: {"answer": "I couldn't find enough information.", "sources": [], "grounded": False},
    )
    body = client.post("/questions", json={"question": "How do I bake cookies?"}).json()
    assert body["grounded"] is False
    assert body["sources"] == []



def test_top_k_is_forwarded(monkeypatch):
    seen = {}

    def capture(question, k=5):
        seen["k"] = k
        return FAKE_RESULT

    monkeypatch.setattr(main_module, "answer_question", capture)
    client.post("/questions", json={"question": "What is BERT?", "top_k": 3})
    assert seen["k"] == 3


@pytest.mark.parametrize(
    "payload",
    [
        {},                                   # missing question
        {"question": ""},                     # empty
        {"question": "   "},                  # only spaces
        {"question": "ab"},                   # too short
        {"question": "x" * 1001},             # too long
        {"question": "What is BERT?", "top_k": 0},    # top_k too small
        {"question": "What is BERT?", "top_k": 11},   # top_k too large
        {"question": 123},                    # wrong type
    ],
)



def test_invalid_request_are_rejected(payload):
    assert client.post("questions", json=payload).status_code==422

def test_missing_vector_store_returns_503(monkeypatch):
    def boom(q, k=5):
        raise FileNotFoundError("no store")

    monkeypatch.setattr(main_module, "answer_question", boom)
    response = client.post("/questions", json={"question": "What is BERT?"})
    assert response.status_code == 503



def test_llm_rate_limit_returns_429(monkeypatch):
    class RateLimitError(Exception):
        pass

    def boom(q, k=5):
        raise RateLimitError("too many requests")

    monkeypatch.setattr(main_module, "answer_question", boom)
    response = client.post("/questions", json={"question": "What is BERT?"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"


def test_llm_timeout_returns_504(monkeypatch):
    class APITimeoutError(Exception):
        pass

    def boom(q, k=5):
        raise APITimeoutError("slow")

    monkeypatch.setattr(main_module, "answer_question", boom)
    assert client.post("/questions", json={"question": "What is BERT?"}).status_code == 504


def test_unexpected_error_returns_500_without_leaking_details(monkeypatch):
    def boom(q, k=5):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(main_module, "answer_question", boom)
    response = client.post("/questions", json={"question": "What is BERT?"})
    assert response.status_code == 500
    assert "secret" not in response.text



def test_health_ok(monkeypatch):
    monkeypatch.setattr(main_module, "get_vector_store", lambda: object())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_503_when_store_missing(monkeypatch):
    def boom():
        raise FileNotFoundError("no store")

    monkeypatch.setattr(main_module, "get_vector_store", boom)
    assert client.get("/health").status_code == 503


        