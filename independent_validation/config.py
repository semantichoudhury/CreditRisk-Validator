from pathlib import Path
import json

DEFAULTS = {
    "data_path": "data/loan_portfolio.csv",
    "target": None,
    "id_column": None,
    "date_column": None,
    "date_format": None,
    "features": [],
    "segments": [],
    "sensitivity_features": [],
    "ead_column": None,
    "lgd_column": None,
    "approved_feature_attestation": False,
    "known_post_origination_features": [],
    "split_strategy": "random",
    "seed": 42,
    "dataset_label": "synthetic or public data; document the source",
    "developer_predictions": None,
    "developer_provenance": None,
    "default_ead": 10000.0,
    "default_lgd": 0.40,
    "thresholds": {"auc_min": 0.65, "calibration_gap_max": 0.05,
                   "psi_warn": 0.10, "psi_high": 0.25,
                   "missing_warn_pct": 5.0, "benchmark_auc_gap": 0.03,
                   "segment_min_n": 30},
    "scenarios": [
        {"name": "base", "weight": 0.50, "pd_multiplier": 1.0, "lgd_multiplier": 1.0},
        {"name": "adverse", "weight": 0.30, "pd_multiplier": 1.3, "lgd_multiplier": 1.125},
        {"name": "severe", "weight": 0.20, "pd_multiplier": 1.7, "lgd_multiplier": 1.25}
    ],
    "bootstrap_reps": 200
}

def load_config(path):
    raw = json.loads(Path(path).read_text())
    out = {**DEFAULTS, **raw}
    out["thresholds"] = {**DEFAULTS["thresholds"], **raw.get("thresholds", {})}
    if not out["target"] or not out["features"]:
        raise ValueError("Set target and a nonempty origination-time feature allowlist.")
    if not out["approved_feature_attestation"]:
        raise ValueError("Review feature timing and set approved_feature_attestation=true.")
    if len(set(out["features"])) != len(out["features"]):
        raise ValueError("Feature names must be unique.")
    if out["split_strategy"] not in ("random", "chronological"):
        raise ValueError("split_strategy must be random or chronological.")
    if out["split_strategy"] == "chronological" and not out["date_column"]:
        raise ValueError("Chronological split needs a date_column.")
    if not 20 <= int(out["bootstrap_reps"]) <= 5000:
        raise ValueError("bootstrap_reps must be between 20 and 5000.")
    t = out["thresholds"]
    if not (0 <= t["auc_min"] <= 1 and 0 <= t["calibration_gap_max"] <= 1
            and 0 <= t["psi_warn"] <= t["psi_high"] and 0 <= t["missing_warn_pct"] <= 100
            and 0 <= t["benchmark_auc_gap"] <= 1 and t["segment_min_n"] >= 2):
        raise ValueError("Invalid validation thresholds.")
    return out
