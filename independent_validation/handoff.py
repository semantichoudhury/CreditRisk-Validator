"""Aggregate validation evidence for downstream monitoring and run comparison."""
import argparse
import json
from pathlib import Path
import pandas as pd

def aggregate(run):
    run=Path(run)
    s=json.loads((run/"summary.json").read_text())
    performance=pd.read_csv(run/"performance.csv")
    hold=performance[performance.split=="test"][["model","n","auc","gini","ks","brier","calibration_gap"]]
    metrics=json.loads(hold.to_json(orient="records"))
    return {"schema_version":"1.0","run_id":s["run_id"],"validator_version":s["validator_version"],
            "data_sha256":s["data_sha256"],"split_manifest_sha256":s["split_manifest_sha256"],
            "validation_state":s["recommendation"],"developer_available":s["developer_available"],
            "holdout_metrics":metrics,"high_findings":s["high_findings"],"findings_count":s["findings_count"],
            "notes":"Aggregate handoff only; confirm the downstream RiskMonitor AI input contract before importing."}

def compare_runs(a,b):
    a,b=aggregate(a),aggregate(b)
    if (a["data_sha256"],a["split_manifest_sha256"])!=(b["data_sha256"],b["split_manifest_sha256"]):
        raise ValueError("Cannot interpret model changes on different data or splits as a paired comparison.")
    one=pd.DataFrame(a["holdout_metrics"]);two=pd.DataFrame(b["holdout_metrics"])
    merged=one.merge(two,on="model",suffixes=("_old","_new"),validate="one_to_one")
    for metric in ["auc","gini","ks","brier","calibration_gap"]:
        merged[metric+"_delta"]=merged[metric+"_new"]-merged[metric+"_old"]
    return merged

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",required=True)
    p.add_argument("--output",default="monitoring_handoff.json");p.add_argument("--compare-with")
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise SystemExit(f"Refusing to overwrite {out}")
    if a.compare_with:
        compare_runs(a.compare_with,a.run).to_csv(out,index=False)
    else:out.write_text(json.dumps(aggregate(a.run),indent=2)+"\n")
    print(out)
if __name__=="__main__":main()
