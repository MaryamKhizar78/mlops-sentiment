"""Simulate traffic, compute error rate / P95, raise alerts and check input drift."""
import json, math, os
from fastapi.testclient import TestClient
from app.model import ROOT, TRAIN, load_csv

LOG = ROOT / "logs/simulation.jsonl"
os.environ["LOG_PATH"] = str(LOG)
from app.main import app

MAX_ERROR_RATE, MAX_P95_MS, MAX_OOV = 0.05, 500, 0.40
vocab = {w for t in load_csv(TRAIN)[0] for w in t.split()}

def oov_rate(texts):  # share of words never seen in training
    words = [w for t in texts for w in t.lower().split()]
    return round(sum(w not in vocab for w in words) / len(words), 3)

LOG.unlink(missing_ok=True)
client = TestClient(app)
normal = ["the product is great", "bad service", "i found it helpful", "this app was slow"] * 9
drifted = ["yaar delivery bohat late thi", "zabardast mobile hai", "paisay zaya ho gaye",
           "camera kamaal ka hai"] * 3
invalid = [{"text": ""}, {"wrong": 1}, {"text": "   "}, {"text": "x" * 600}]
for t in normal + drifted:
    client.post("/predict", json={"text": t})
for body in invalid:
    client.post("/predict", json=body)

logs = [json.loads(line) for line in LOG.read_text().splitlines()]
lat = sorted(e["latency_ms"] for e in logs)
report = {"requests": len(logs),
          "error_rate": round(sum(e["status"] >= 400 for e in logs) / len(logs), 3),
          "p95_latency_ms": lat[math.ceil(0.95 * len(lat)) - 1],
          "oov_normal": oov_rate(normal), "oov_drifted": oov_rate(drifted)}
report["alerts"] = [msg for bad, msg in [
    (report["error_rate"] > MAX_ERROR_RATE, "HIGH_ERROR_RATE"),
    (report["p95_latency_ms"] > MAX_P95_MS, "HIGH_LATENCY"),
    (report["oov_drifted"] > MAX_OOV, "INPUT_DRIFT")] if bad]
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/monitoring.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
for a in report["alerts"]:
    print("ALERT:", a)
