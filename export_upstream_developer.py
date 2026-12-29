"""Fit the upstream developer algorithms on the validator's frozen training rows.

Run from the CreditRisk-Validator repository root. The original developer source,
saved model artifacts and validator_config.json are never overwritten.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from independent_validation.config import load_config
from independent_validation.data import load_data, split_data
from independent_validation.developer_bridge import write_developer_export
from independent_validation.metrics import check_probabilities
from independent_validation.run import sha
from credit_risk import config as developer_config
from credit_risk.woe import WoEEncoder
from credit_risk.scorecard import Scorecard
from credit_risk.gbm import GBMModel


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "package metadata unavailable"


def check_frozen_manifest(config, run):
    df = load_data(config)
    summary = json.loads((run / "summary.json").read_text())
    manifest_path = run / "split_manifest.csv"
    data_hash = sha(config["data_path"])
    manifest_hash = sha(manifest_path)
    if data_hash != summary["data_sha256"]:
        raise ValueError("Data bytes differ from the selected validation run. Rerun validator_config.json first.")
    if manifest_hash != summary["split_manifest_sha256"]:
        raise ValueError("Frozen split manifest changed. Do not proceed.")
    manifest = pd.read_csv(manifest_path, dtype={"row_id": "string"})
    if manifest.row_id.isna().any() or manifest.row_id.duplicated().any():
        raise ValueError("Invalid frozen manifest IDs.")
    if set(manifest.row_id) != set(df["_validation_row_id"]):
        raise ValueError("Frozen manifest does not cover exactly these loan IDs.")
    manifest = manifest.set_index("row_id").loc[df["_validation_row_id"].tolist()]
    y = df[config["target"]].to_numpy()
    if not np.array_equal(pd.to_numeric(manifest.target).to_numpy(), y):
        raise ValueError("Frozen target labels do not match the current data.")
    train, val, test = split_data(df, config)
    expected = np.empty(len(df), dtype=object)
    expected[train] = "train"
    expected[val] = "validation"
    expected[test] = "test"
    if not np.array_equal(manifest.split.to_numpy(), expected):
        raise ValueError("Current split configuration differs from the frozen manifest.")
    return df, train, val, test, data_hash, manifest_hash


def source_fingerprint():
    h = hashlib.sha256()
    for path in sorted((ROOT / "src" / "credit_risk").rglob("*.py")):
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="validator_config.json")
    parser.add_argument("--run", help="Completed validation_artifacts/RUN_ID. Defaults to latest.")
    parser.add_argument("--output-config", default="validator_integrated_config.json")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--confirm-feature-timing", action="store_true",
                        help="Only use after reviewing the actual developer feature definitions.")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        raise SystemExit("Run this script from the CreditRisk-Validator repository root.")
    cfg = load_config(args.config)
    if Path(cfg["data_path"]).name != "loan_portfolio.csv":
        raise SystemExit("This adapter expects the upstream synthetic loan_portfolio.csv, not the standalone demo.")
    root = Path("validation_artifacts")
    run = Path(args.run) if args.run else root / json.loads((root / "latest.json").read_text())["run_id"]
    if not (run / "validation_report.pdf").is_file():
        raise SystemExit("Select a completed validation run.")
    df, train, val, test, data_hash, manifest_hash = check_frozen_manifest(cfg, run)

    spec = developer_config.SYNTHETIC_SPEC
    features = list(spec.model_features)
    if spec.target != cfg["target"]:
        raise ValueError("Developer and validator target definitions disagree.")
    if len(features) != len(set(features)) or not set(features).issubset(df.columns):
        raise ValueError("Developer feature specification does not match this data.")
    forbidden = {cfg["target"], "_validation_row_id", "days_past_due", "default",
                 *cfg["known_post_origination_features"]}
    forbidden.update(c for c in (cfg["id_column"], cfg["date_column"]) if c)
    overlap = forbidden.intersection(features)
    if overlap:
        raise ValueError(f"Potential target/post-origination/identifier leakage in developer features: {sorted(overlap)}. Investigate before continuing.")
    print("Frozen validation run:", run)
    print("Data:", cfg["data_path"])
    print("Target:", spec.target)
    print("Frozen partition counts:", {"train": len(train), "validation": len(val), "test": len(test)})
    print("Developer features:", features)
    extra = sorted(set(features) - set(cfg["features"]))
    print("Developer-only predictors (review feature timing and suitability):", extra)
    print("Independent-only predictors:", sorted(set(cfg["features"]) - set(features)))
    if args.inspect_only:
        print("Preflight passed. No models fitted and no files written.")
        return
    if not args.confirm_feature_timing:
        raise SystemExit("Review the actual developer feature definitions first, then pass --confirm-feature-timing.")
    output_config = Path(args.output_config)
    if output_config.exists() or output_config.resolve() == Path(args.config).resolve():
        raise FileExistsError("Refusing to overwrite existing configuration; select a new --output-config.")

    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "src/credit_risk"))
    source_hash = source_fingerprint()

    X_train = df.iloc[train][features].copy()
    y_train = df.iloc[train][cfg["target"]].copy()
    X_test = df.iloc[test][features].copy()
    # Only fit on training observations; no validation or test data enters fit.
    print("Training developer WoE encoder and logistic scorecard on frozen TRAIN rows...")
    encoder = WoEEncoder(spec.numeric, spec.categorical)
    Xtr_woe = encoder.fit_transform(X_train, y_train)
    Xte_woe = encoder.transform(X_test)
    scorecard = Scorecard(encoder).fit(Xtr_woe, y_train)
    champion_pd = check_probabilities(np.asarray(scorecard.predict_pd(Xte_woe), dtype=float).reshape(-1))

    print("Training developer XGBoost on frozen TRAIN rows...")
    gbm = GBMModel(spec).fit(X_train, y_train)
    challenger_pd = check_probabilities(np.asarray(gbm.predict_pd(X_test), dtype=float).reshape(-1))
    if len(champion_pd) != len(test) or len(challenger_pd) != len(test):
        raise ValueError("Developer probability length does not match the frozen test set.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("independent_validation_data") / "developer_runs" / stamp
    out.mkdir(parents=True, exist_ok=False)
    export = write_developer_export(
        manifest=run / "split_manifest.csv",
        row_ids=df.iloc[test]["_validation_row_id"].tolist(),
        targets=df.iloc[test][cfg["target"]].to_numpy(),
        champion_pd=champion_pd,
        challenger_pd=challenger_pd,
        destination=out / "developer_predictions.csv",
    )
    joblib.dump(encoder, out / "woe_encoder.joblib")
    joblib.dump(scorecard, out / "scorecard.joblib")
    gbm.model.save_model(str(out / "xgboost.json"))
    (out / "features.json").write_text(json.dumps(spec.to_dict(), indent=2) + "\n")
    prov = {
        "model_version": f"upstream_algorithms_refit_{stamp}",
        "upstream_commit": commit,
        "upstream_source_sha256": source_hash,
        "upstream_worktree_dirty": dirty,
        "label_definition": "Same upstream synthetic binary default flag, 0=non-default, 1=default.",
        "prediction_horizon": "Same synthetic target for both models; no empirical duration verified.",
        "data_sha256": data_hash,
        "split_manifest_sha256": manifest_hash,
        "holdout_not_used_for_fit_or_tuning": True,
        "same_target_horizon": True,
        "developer_features": features,
        "fit_rows": len(train),
        "test_rows": len(test),
        "prediction_file_sha256": sha(export),
        "model_artifacts": str(out),
        "xgboost_version": package_version("xgboost"),
        "scikit_learn_version": package_version("scikit-learn"),
        "notes": "Re-fit of upstream developer algorithms using the independent validator frozen train split. Not previously saved baseline models."
    }
    (out / "developer_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    integrated = {**cfg, "developer_predictions": str(export), "developer_provenance": prov}
    # Exclusive creation protects existing config even if another process creates it during fitting.
    with output_config.open("x") as f:
        json.dump(integrated, f, indent=2)
        f.write("\n")
    print("Developer probability export:", export)
    print("Test predictions:", len(test))
    print("Integrated configuration:", output_config)
    print("Next: python -m independent_validation.run --config", output_config)


if __name__ == "__main__":
    main()
