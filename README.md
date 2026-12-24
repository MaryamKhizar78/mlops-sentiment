# Sentiment Service (Module 9: MLOps & LLMOps)
FastAPI sentiment classifier with MLflow tracking, release gate, monitoring, drift check and rollback.

## Setup (Python 3.12)
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # Linux / macOS
    pip install -r requirements.txt

## Run
    python -m pytest -q                 # tests
    python -m scripts.track             # MLflow runs + comparison
    python -m scripts.evaluate 1.1.0    # release gate (exit 0 pass, 1 blocked)
    python -m scripts.monitor           # 52 requests, alerts, drift
    python -m scripts.release_demo      # blocked gate, rollback, recovery
    uvicorn app.main:app --reload       # API docs: http://127.0.0.1:8000/docs
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000

## Versions
- Code: Git commit (tagged in MLflow as `code_version`)
- Data: SHA-256 hashes of `train.csv` and `golden.csv`
- Model: semantic versions in `app/model.py` (see RELEASE_NOTES.md)

## Gate
Accuracy >= 0.80 and macro F1 >= 0.80 on 26 fixed golden cases.

## Monitoring
Each request logs ID, path, version, status and latency to `logs/`.
Alerts: error rate > 5%, P95 > 500 ms, unseen-word (OOV) rate > 40% (input drift).
The simulation deliberately sends invalid requests and Roman Urdu text to trigger alerts.

## Evidence
Reports are in `reports/`, screenshots in `screenshots/`.

## Limitations
Data is small and synthetic, so scores do not reflect real-world performance.
The model is English only.
