"""
Weight-of-Evidence (WoE) binning and Information Value (IV).

WoE recodes each predictor into the log-odds of *good* vs *bad* within a bin,
which linearises the relationship with the log-odds of default — exactly what a
logistic scorecard wants. IV summarises each feature's univariate predictive
power.

Conventions
-----------
* ``event`` = default (target == 1, "bad"); ``non-event`` = "good".
* ``WoE = ln( P(good | bin) / P(bad | bin) )`` — higher WoE ⇒ lower risk.
* A 0.5 count adjustment prevents division-by-zero in sparse bins.
* IV interpretation (Siddiqi): <0.02 unpredictive · 0.02–0.1 weak ·
  0.1–0.3 medium · 0.3–0.5 strong · >0.5 suspiciously strong (check leakage).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_SMOOTHING = 0.5


def iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "unpredictive"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious"


@dataclass
class FeatureBinning:
    """WoE mapping for a single feature."""

    feature: str
    kind: str                     # "numeric" | "categorical"
    edges: np.ndarray | None      # bin edges for numeric features
    labels: list                  # bin labels (intervals or category values)
    woe: dict                     # label -> WoE
    iv: float
    table: pd.DataFrame           # per-bin diagnostics

    def apply(self, series: pd.Series) -> pd.Series:
        if self.kind == "numeric":
            binned = pd.cut(series, bins=self.edges, include_lowest=True)
            keys = binned.astype(str)
        else:
            keys = series.astype(str)
        default_woe = 0.0
        return keys.map(self.woe).fillna(default_woe).astype(float)


def _woe_table(labels: pd.Series, target: pd.Series) -> tuple[pd.DataFrame, dict, float]:
    """Compute the WoE table, WoE map and IV for an already-binned feature."""
    grouped = pd.DataFrame({"bin": labels.astype(str), "target": target.to_numpy()})
    agg = grouped.groupby("bin", observed=True)["target"].agg(["count", "sum"])
    agg = agg.rename(columns={"count": "n", "sum": "bad"})
    agg["good"] = agg["n"] - agg["bad"]

    total_good = agg["good"].sum()
    total_bad = agg["bad"].sum()
    dist_good = (agg["good"] + _SMOOTHING) / (total_good + _SMOOTHING * len(agg))
    dist_bad = (agg["bad"] + _SMOOTHING) / (total_bad + _SMOOTHING * len(agg))

    agg["event_rate"] = agg["bad"] / agg["n"]
    agg["woe"] = np.log(dist_good / dist_bad)
    agg["iv"] = (dist_good - dist_bad) * agg["woe"]

    iv = float(agg["iv"].sum())
    woe_map = agg["woe"].to_dict()
    return agg.reset_index(), woe_map, iv


class WoEEncoder:
    """Fit WoE bins on training data and transform any frame to WoE features."""

    def __init__(self, numeric_features, categorical_features, n_bins: int = 8):
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.n_bins = n_bins
        self.bins_: dict[str, FeatureBinning] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoEEncoder":
        y = pd.Series(np.asarray(y), index=X.index)
        for feat in self.numeric_features:
            self.bins_[feat] = self._fit_numeric(X[feat], y)
        for feat in self.categorical_features:
            self.bins_[feat] = self._fit_categorical(X[feat], y)
        return self

    def _fit_numeric(self, series: pd.Series, y: pd.Series) -> FeatureBinning:
        # Quantile edges, de-duplicated so low-cardinality columns don't explode.
        quantiles = np.linspace(0, 1, self.n_bins + 1)
        edges = np.unique(np.quantile(series.dropna(), quantiles))
        edges[0], edges[-1] = -np.inf, np.inf
        binned = pd.cut(series, bins=edges, include_lowest=True)
        table, woe_map, iv = _woe_table(binned, y)
        return FeatureBinning(
            feature=series.name, kind="numeric", edges=edges,
            labels=list(woe_map), woe=woe_map, iv=iv, table=table,
        )

    def _fit_categorical(self, series: pd.Series, y: pd.Series) -> FeatureBinning:
        table, woe_map, iv = _woe_table(series.astype(str), y)
        return FeatureBinning(
            feature=series.name, kind="categorical", edges=None,
            labels=list(woe_map), woe=woe_map, iv=iv, table=table,
        )

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {f"{feat}_woe": binning.apply(X[feat]) for feat, binning in self.bins_.items()}
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def iv_summary(self) -> pd.DataFrame:
        rows = [
            {"feature": f, "iv": b.iv, "strength": iv_strength(b.iv)}
            for f, b in self.bins_.items()
        ]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    @property
    def woe_feature_names(self) -> list[str]:
        return [f"{feat}_woe" for feat in self.bins_]
