"""Release -> blocked gate -> simulated incident -> rollback -> recovery checks."""
import os
from fastapi.testclient import TestClient
from app.model import ROOT

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "registry.json").unlink(missing_ok=True)
os.environ["LOG_PATH"] = str(ROOT / "logs/release.jsonl")
from app import registry
from app.main import app
from scripts.evaluate import evaluate

client, lines = TestClient(app), []

def say(msg):
    print(msg)
    lines.append(msg)

def smoke():
    cases = {"great phone": "positive", "terrible phone": "negative"}
    ok = client.get("/health").status_code == 200 and all(
        client.post("/predict", json={"text": t}).json()["label"] == e for t, e in cases.items())
    say(f"smoke test on {registry.read()['active']}: {'PASS' if ok else 'FAIL'}")
    return ok

def release(v):
    r = evaluate(v)
    say(f"gate {v}: {r['gate']} {r['metrics']}")
    if r["gate"] == "PASS":
        registry.deploy(v)
        say(f"deployed {v}")

release("1.1.0")
assert smoke()
release("1.2.0")
assert registry.read()["active"] == "1.1.0"
say("INCIDENT SIMULATION: forcing 1.2.0 live, bypassing the gate")
registry.deploy("1.2.0")
assert not smoke()
say(f"rolled back to {registry.rollback()}")
assert smoke()
say("recovery confirmed")
(ROOT / "reports/release_rollback.txt").write_text("\n".join(lines) + "\n")
