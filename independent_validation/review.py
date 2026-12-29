"""Append a run-scoped review event. This is a local demonstration, not access control."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd

def record(run_dir,finding_id,reviewer,owner,status,note):
    run_dir=Path(run_dir);summary=json.loads((run_dir/"summary.json").read_text())
    findings=pd.read_csv(run_dir/"findings.csv")
    if finding_id not in set(findings.finding_id):raise ValueError("Unknown finding ID.")
    if status not in ["Open","In review","Remediated (evidence pending)","Closed after review","Accepted risk (document justification)"]:
        raise ValueError("Invalid status.")
    if not reviewer.strip() or not owner.strip() or not note.strip():raise ValueError("Reviewer, owner and evidence note required.")
    event={"run_id":summary["run_id"],"timestamp_utc":datetime.now(timezone.utc).isoformat(),"finding_id":finding_id,
           "reviewer":reviewer,"owner":owner,"status":status,"note":note}
    with (run_dir/"review_log.jsonl").open("a") as f:f.write(json.dumps(event)+"\n")
    return event

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",required=True);p.add_argument("--finding",required=True)
    p.add_argument("--reviewer",required=True);p.add_argument("--owner",required=True)
    p.add_argument("--status",required=True);p.add_argument("--note",required=True)
    a=p.parse_args();print(record(a.run,a.finding,a.reviewer,a.owner,a.status,a.note))
if __name__=="__main__":main()
