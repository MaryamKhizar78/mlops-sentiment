"""Tiny model registry: which version is live, and the previous good ones."""
import json, os
from app.model import ROOT

def _path():
    return os.getenv("REGISTRY_PATH", str(ROOT / "registry.json"))

def read():
    try:
        with open(_path()) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"active": "1.0.0", "history": []}

def _write(data):
    with open(_path(), "w") as f:
        json.dump(data, f, indent=2)

def deploy(version):
    r = read()
    if r["active"] != version:
        r["history"].append(r["active"])
        r["active"] = version
    _write(r)

def rollback():
    r = read()
    if not r["history"]:
        raise RuntimeError("No previous version to roll back to")
    r["active"] = r["history"].pop()
    _write(r)
    return r["active"]
