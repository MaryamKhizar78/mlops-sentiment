"""Evaluate a version on the golden set and apply the release gate.
Exit code 0 = PASS, 1 = BLOCKED."""
import json, sys
from sklearn.metrics import accuracy_score, f1_score
from app.model import GOLDEN, ROOT, VERSIONS, get_model, load_csv, file_hash

THRESHOLDS = {"accuracy": 0.80, "macro_f1": 0.80}

def evaluate(version):
    x, y = load_csv(GOLDEN)
    pred = get_model(version).predict(x)
    metrics = {"accuracy": round(accuracy_score(y, pred), 4),
               "macro_f1": round(f1_score(y, pred, average="macro"), 4)}
    errors = [{"text": t, "expected": e, "got": str(p)} for t, e, p in zip(x, y, pred) if e != p]
    passed = all(metrics[k] >= v for k, v in THRESHOLDS.items())
    return {"version": version, "params": VERSIONS[version], "cases": len(x),
            "golden_hash": file_hash(GOLDEN), "metrics": metrics,
            "thresholds": THRESHOLDS, "gate": "PASS" if passed else "BLOCKED", "errors": errors}

if __name__ == "__main__":
    report = evaluate(sys.argv[1])
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / f"reports/eval_{sys.argv[1]}.json").write_text(json.dumps(report, indent=2))
    print(report["version"], report["metrics"], "->", report["gate"])
    sys.exit(0 if report["gate"] == "PASS" else 1)
