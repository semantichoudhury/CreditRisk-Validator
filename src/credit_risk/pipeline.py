"""
End-to-end orchestration: data → WoE/IV → scorecard + XGBoost → metrics → ECL.

``run_pipeline`` returns a :class:`PipelineResult` bundling every artifact so
both the training script and the Streamlit dashboard can reuse one code path.
Artifacts are persisted with :func:`save_artifacts` / :func:`load_artifacts`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config, ecl, explain, metrics, validation
from .data import generate_portfolio
from .gbm import GBMModel
from .scorecard import Scorecard
from .woe import WoEEncoder


@dataclass
class PipelineResult:
    encoder: WoEEncoder
    scorecard: Scorecard
    gbm: GBMModel
    metrics: dict
    iv_summary: pd.DataFrame
    scorecard_table: pd.DataFrame
    ecl_portfolio: pd.DataFrame            # per-loan ECL detail
    ecl_summary: pd.DataFrame              # aggregated by stage
    spec: config.FeatureSpec
    # --- validation artifacts ---
    gains_table: pd.DataFrame
    calibration: pd.DataFrame
    masterscale: pd.DataFrame
    psi_vintage: pd.DataFrame
    shap_importance: pd.DataFrame
    data: pd.DataFrame = field(repr=False)


def run_pipeline(
    df: pd.DataFrame | None = None,
    spec: config.FeatureSpec = config.SYNTHETIC_SPEC,
    test_size: float = 0.3,
    random_state: int = config.RANDOM_STATE,
) -> PipelineResult:
    if df is None:
        df = generate_portfolio(random_state=random_state)

    X = df[spec.model_features]
    y = df[spec.target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # --- Feature engineering: WoE / IV (fit on train only) -------------
    encoder = WoEEncoder(spec.numeric, spec.categorical)
    Xtr_woe = encoder.fit_transform(X_train, y_train)
    Xte_woe = encoder.transform(X_test)

    # --- Champion: logistic scorecard ----------------------------------
    scorecard = Scorecard(encoder).fit(Xtr_woe, y_train)
    sc_pd_test = scorecard.predict_pd(Xte_woe)

    # --- Challenger: XGBoost -------------------------------------------
    gbm = GBMModel(spec).fit(X_train, y_train)
    gbm_pd_test = gbm.predict_pd(X_test)

    # --- Discrimination metrics on the held-out test set ---------------
    sc_score_test = scorecard.score(Xte_woe)
    sc_rating_test = scorecard.rating(sc_score_test)
    model_metrics = {
        "scorecard": metrics.evaluate(y_test, sc_pd_test).as_dict(),
        "xgboost": metrics.evaluate(y_test, gbm_pd_test).as_dict(),
        "psi_train_test": round(metrics.psi(scorecard.predict_pd(Xtr_woe), sc_pd_test), 4),
        "default_rate": round(float(y.mean()), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        # --- validation diagnostics ---
        "scorecard_ci": {m: validation.bootstrap_metric_ci(y_test, sc_pd_test, m)
                         for m in ("auroc", "gini", "ks")},
        "hosmer_lemeshow": validation.hosmer_lemeshow(y_test, sc_pd_test),
        "out_of_time": validation.out_of_time_validation(df, spec),
    }

    # --- Validation artifacts ------------------------------------------
    gains = validation.gains_table(y_test, sc_pd_test)
    calibration = validation.calibration_table(y_test, sc_pd_test)
    masterscale = validation.rating_masterscale(sc_rating_test, sc_pd_test, y_test)
    shap_importance = explain.shap_importance(gbm, X_test)

    # --- IFRS 9 ECL on the full book (scored by the champion) ----------
    full_woe = encoder.transform(X)
    pd_full = scorecard.predict_pd(full_woe)
    ecl_portfolio = ecl.compute_ecl(df, pd_full)
    ecl_summary = ecl.portfolio_summary(ecl_portfolio)

    psi_vintage = (
        validation.psi_by_vintage(scorecard.score(full_woe), df["vintage"])
        if "vintage" in df.columns else pd.DataFrame()
    )

    return PipelineResult(
        encoder=encoder,
        scorecard=scorecard,
        gbm=gbm,
        metrics=model_metrics,
        iv_summary=encoder.iv_summary(),
        scorecard_table=scorecard.scorecard_table(),
        ecl_portfolio=ecl_portfolio,
        ecl_summary=ecl_summary,
        spec=spec,
        gains_table=gains,
        calibration=calibration,
        masterscale=masterscale,
        psi_vintage=psi_vintage,
        shap_importance=shap_importance,
        data=df,
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_artifacts(result: PipelineResult, models_dir: Path = config.MODELS_DIR,
                   reports_dir: Path = config.REPORTS_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(result.encoder, models_dir / "woe_encoder.joblib")
    joblib.dump(result.scorecard, models_dir / "scorecard.joblib")
    result.gbm.model.save_model(models_dir / "xgboost.json")
    (models_dir / "features.json").write_text(
        json.dumps(result.spec.to_dict(), indent=2), encoding="utf-8"
    )

    config.METRICS_JSON.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    result.scorecard_table.to_csv(config.SCORECARD_CSV, index=False)
    result.iv_summary.to_csv(reports_dir / "iv_summary.csv", index=False)
    result.ecl_portfolio.to_csv(config.ECL_CSV, index=False)
    result.ecl_summary.to_csv(reports_dir / "ecl_summary.csv")
    # Validation artifacts
    result.gains_table.to_csv(reports_dir / "gains_table.csv", index=False)
    result.calibration.to_csv(reports_dir / "calibration.csv", index=False)
    result.masterscale.to_csv(reports_dir / "rating_masterscale.csv", index=False)
    result.shap_importance.to_csv(reports_dir / "shap_importance.csv", index=False)
    if not result.psi_vintage.empty:
        result.psi_vintage.to_csv(reports_dir / "psi_by_vintage.csv", index=False)
    from .report import write_validation_report
    write_validation_report(result, reports_dir / "validation_report.md")


def load_artifacts(models_dir: Path = config.MODELS_DIR):
    """Load the trained encoder, scorecard and XGBoost model from disk."""
    from xgboost import XGBClassifier

    spec = config.SYNTHETIC_SPEC
    features_path = models_dir / "features.json"
    if features_path.exists():
        spec = config.FeatureSpec.from_dict(json.loads(features_path.read_text(encoding="utf-8")))

    encoder = joblib.load(models_dir / "woe_encoder.joblib")
    scorecard = joblib.load(models_dir / "scorecard.joblib")
    gbm = GBMModel(spec)
    gbm.model = XGBClassifier()
    gbm.model.load_model(models_dir / "xgboost.json")
    return encoder, scorecard, gbm
