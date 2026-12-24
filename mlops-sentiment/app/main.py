import json, logging, os, time, uuid
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator
from app import registry
from app.model import ROOT, get_model

app = FastAPI(title="Sentiment Service")
log = logging.getLogger("requests")
log.setLevel(logging.INFO)

def write_log(entry):
    path = os.getenv("LOG_PATH", str(ROOT / "logs/requests.jsonl"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")

@app.middleware("http")
async def monitor(request: Request, call_next):
    rid, start, status = str(uuid.uuid4()), time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        write_log({"request_id": rid, "path": request.url.path, "status": status,
                   "version": registry.read()["active"], "ts": time.time(),
                   "latency_ms": round((time.perf_counter() - start) * 1000, 2)})

class Input(BaseModel):
    text: str = Field(min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v

@app.get("/health")
def health():
    version = registry.read()["active"]
    get_model(version)
    return {"status": "ok", "version": version}

@app.post("/predict")
def predict(body: Input):
    version = registry.read()["active"]
    model = get_model(version)
    probs = model.predict_proba([body.text])[0]
    best = probs.argmax()
    return {"label": str(model.classes_[best]),
            "confidence": round(float(probs[best]), 3), "version": version}
