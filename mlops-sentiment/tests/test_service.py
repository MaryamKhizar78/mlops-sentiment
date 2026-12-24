import pytest
from fastapi.testclient import TestClient
from app import registry
from app.main import app
from scripts.evaluate import evaluate

client = TestClient(app)

@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("REGISTRY_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setenv("LOG_PATH", str(tmp_path / "logs/test.jsonl"))

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_valid_request():
    r = client.post("/predict", json={"text": "great phone"})
    assert r.status_code == 200 and r.json()["label"] == "positive"
    assert "X-Request-ID" in r.headers

@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "  "}, {"text": "x" * 501}])
def test_invalid_request(body):
    assert client.post("/predict", json=body).status_code == 422

def test_golden_size():
    assert evaluate("1.1.0")["cases"] >= 20

def test_gate():
    assert evaluate("1.1.0")["gate"] == "PASS"
    assert evaluate("1.2.0")["gate"] == "BLOCKED"

def test_rollback():
    registry.deploy("1.1.0")
    assert registry.rollback() == "1.0.0"
