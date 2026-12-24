"""Log every version as an MLflow run and write a comparison table."""
import json, subprocess
import mlflow
from app.model import ROOT, TRAIN, VERSIONS, file_hash
from scripts.evaluate import evaluate

def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "uncommitted"

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("sentiment-release")
table = ["| version | accuracy | macro_f1 | gate | run_id |", "|---|---|---|---|---|"]
for v, params in VERSIONS.items():
    r = evaluate(v)
    with mlflow.start_run(run_name=v) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(r["metrics"])
        mlflow.set_tags({"model_version": v, "code_version": git_commit(),
                         "train_data_hash": file_hash(TRAIN), "golden_hash": r["golden_hash"]})
        mlflow.log_dict(r, "evaluation.json")
    m = r["metrics"]
    table.append(f"| {v} | {m['accuracy']} | {m['macro_f1']} | {r['gate']} | {run.info.run_id[:8]} |")
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/mlflow_comparison.md").write_text("\n".join(table) + "\n")
print("\n".join(table))
