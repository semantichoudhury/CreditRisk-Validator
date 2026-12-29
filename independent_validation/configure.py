"""Inspect an existing CSV and create a reviewed configuration interactively."""
import argparse
import json
from pathlib import Path
import pandas as pd
from .config import DEFAULTS

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",default="data/loan_portfolio.csv")
    p.add_argument("--output",default="validator_config.json")
    p.add_argument("--inspect-only",action="store_true")
    a=p.parse_args()
    dest=Path(a.output)
    if not a.inspect_only and dest.exists():
        raise SystemExit(f"{dest} already exists. Edit it or pick --output another name.")
    df=pd.read_csv(a.data,low_memory=False)
    print(f"Rows: {len(df):,}; columns: {len(df.columns)}")
    print(pd.DataFrame({"dtype":df.dtypes.astype(str),"missing":df.isna().sum(),
                        "unique":df.nunique()}).to_string())
    if a.inspect_only: return
    def choose(prompt, optional=False):
        while True:
            value=input(prompt).strip()
            if optional and not value:return None
            if value in df.columns:return value
            print("Use an exact column name from above.")
    def many(prompt, optional=False):
        while True:
            entries=[v.strip() for v in input(prompt).split(",") if v.strip()]
            if not entries and optional:return []
            if entries and all(v in df.columns for v in entries):return entries
            print("Enter comma-separated exact column names.")
    target=choose("Binary default target (0=nondefault; 1=default): ")
    values=pd.to_numeric(df[target], errors="coerce")
    if values.isna().any() or not set(values.unique()).issubset({0,1}) or values.nunique()!=2:
        raise SystemExit("Target is not binary 0/1. Create a documented binary target first, without modifying upstream data.")
    id_col=choose("Unique loan ID column (blank = source row ID): ",True)
    date=choose("Origination/vintage date column (blank = no time test): ",True)
    fmt=input("Date format, e.g. %Y-%m-%d (blank = infer): ").strip() if date else ""
    features=many("Approved origination-time predictor columns, comma separated: ")
    segments=many("Segment columns (optional): ",True)
    sensitivity=many("Numeric sensitivity-test features (optional): ",True)
    ead=choose("EAD column (optional): ",True)
    lgd=choose("LGD column, decimal 0–1 (optional): ",True)
    known=many("Known post-origination columns (optional): ",True)
    label=input("Data source/limitations (e.g. upstream synthetic portfolio): ").strip() or "User-selected portfolio; source not documented"
    verified=input("Have you independently checked availability of every listed predictor at origination? Type YES: ")=="YES"
    if not verified:raise SystemExit("No config written. Verify feature timing first.")
    cfg={**DEFAULTS,"data_path":a.data,"target":target,"id_column":id_col,"date_column":date,
         "date_format":fmt or None,"features":features,"segments":segments,"sensitivity_features":sensitivity,
         "ead_column":ead,"lgd_column":lgd,"known_post_origination_features":known,
         "split_strategy":"chronological" if date else "random","dataset_label":label,
         "approved_feature_attestation":True}
    dest.write_text(json.dumps(cfg,indent=2)+"\n")
    print(f"Saved {dest}. Review it before running.")

if __name__=="__main__":main()
