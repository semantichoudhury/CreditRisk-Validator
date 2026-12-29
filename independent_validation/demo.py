"""Generate an original synthetic portfolio with known feature timing."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DEFAULTS

def generate(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    month = rng.integers(0, 36, n)
    income = np.clip(rng.lognormal(11, .48, n), 15000, 250000)
    fico = np.clip(rng.normal(680, 48, n), 500, 820)
    dti = np.clip(rng.beta(2, 5, n), .02, .85)
    utilization = rng.beta(2.5, 3, n)
    grade = pd.cut(fico, [0, 625, 670, 710, 1000], labels=["D", "C", "B", "A"]).astype(str)
    amount = rng.integers(2000, 35001, n).astype(float)
    purpose = rng.choice(["home", "education", "personal", "auto"], n)
    logits = (-1.9 + .035*(680-fico) + 3*(dti-.30) +
              2*(utilization-.45) + .012*month +
              .25*(purpose=="personal"))
    probability = 1/(1+np.exp(-logits))
    default = rng.binomial(1, probability)
    return pd.DataFrame({
        "loan_id": [f"DEMO-{i:06d}" for i in range(n)],
        "origination_month": (pd.Timestamp("2023-01-01") + pd.to_timedelta(month*30, unit="D")).strftime("%Y-%m-%d"),
        "annual_income": income.round(2), "fico": fico.round(1),
        "dti": dti.round(4), "utilization": utilization.round(4),
        "loan_grade": grade, "loan_amount": amount, "loan_purpose": purpose,
        "ead": amount, "lgd": .4, "default": default,
    })

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=3000)
    p.add_argument("--output", default="independent_validation_data/demo_portfolio.csv")
    p.add_argument("--config", default="validator_demo_config.json")
    args=p.parse_args()
    if args.rows < 300: p.error("--rows must be at least 300")
    path=Path(args.output); target=Path(args.config)
    if path.exists() or target.exists():
        raise SystemExit("Demo data or config already exists. Reuse the existing config or choose new --output and --config paths.")
    path.parent.mkdir(parents=True, exist_ok=True)
    generate(args.rows).to_csv(path, index=False)
    cfg={**DEFAULTS, "data_path": str(path), "target": "default",
         "id_column":"loan_id","date_column":"origination_month",
         "features":["annual_income","fico","dti","utilization","loan_grade","loan_amount","loan_purpose"],
         "segments":["loan_grade","loan_purpose"],"sensitivity_features":["dti","utilization","fico"],
         "ead_column":"ead","lgd_column":"lgd","approved_feature_attestation":True,
         "split_strategy":"chronological","dataset_label":"Original synthetic demo; simulated vintages, not historical evidence"}
    target=Path(args.config)
    if target.exists(): raise SystemExit(f"Refusing to overwrite {target}; choose --config a new name.")
    target.write_text(json.dumps(cfg, indent=2)+"\n")
    print(f"Demo data: {path}\nConfiguration: {target}")

if __name__=="__main__": main()
