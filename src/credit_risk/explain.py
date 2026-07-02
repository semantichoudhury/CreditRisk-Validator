"""
Model explainability for the XGBoost challenger.

Uses XGBoost's **built-in TreeSHAP** (``pred_contribs=True``) — exact Shapley
values for tree ensembles — so we get principled, additive feature attributions
without the extra ``shap`` dependency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from .gbm import GBMModel


def shap_contributions(gbm: GBMModel, X: pd.DataFrame) -> np.ndarray:
    """Return the (n_samples, n_features+1) SHAP matrix (last column = bias)."""
    prepared = gbm.prepare_features(X)
    dmatrix = xgb.DMatrix(prepared, enable_categorical=True)
    return gbm.model.get_booster().predict(dmatrix, pred_contribs=True)


def shap_importance(gbm: GBMModel, X: pd.DataFrame) -> pd.DataFrame:
    """Global feature importance = mean absolute SHAP value per feature."""
    contribs = shap_contributions(gbm, X)[:, :-1]  # drop bias term
    mean_abs = np.abs(contribs).mean(axis=0)
    return (
        pd.DataFrame({"feature": gbm.spec.model_features, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
