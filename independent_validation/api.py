"""Optional LOCAL read-only aggregate API; does not expose loan rows or raw notes."""
import os
import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from .handoff import aggregate

app=FastAPI(title="CreditRisk Validator — aggregate local API",version="1.0")
def root():
    return Path(os.environ.get("CREDIT_VALIDATION_ROOT","validation_artifacts"))
def latest():
    try:
        run_id=json.loads((root()/"latest.json").read_text())["run_id"]
        path=root()/run_id
        if path.resolve().parent!=root().resolve() or not (path/"validation_report.pdf").is_file():
            raise ValueError("Invalid completed run.")
        return aggregate(path)
    except (OSError,ValueError,KeyError):
        raise HTTPException(404,"No completed validation run.")
@app.get("/health")
def health():return {"status":"ok","scope":"local aggregate portfolio demo"}
@app.get("/latest")
def latest_summary():return latest()
