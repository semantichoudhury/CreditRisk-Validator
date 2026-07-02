"""
Interactive credit-risk dashboard (Streamlit).

    streamlit run app/dashboard.py

Five tabs cover the full workflow: portfolio overview, WoE/IV feature analysis,
model performance (scorecard vs XGBoost), the points scorecard with a live
borrower-scoring form, and an IFRS 9 ECL cockpit with scenario sliders that
re-stage the book and recompute expected loss in real time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from credit_risk import config, ecl, validation
from credit_risk.config import ECLParams
from credit_risk.datasets import resolve_dataset
from credit_risk.pipeline import load_artifacts, run_pipeline, save_artifacts

st.set_page_config(page_title="Credit Risk — PD & IFRS 9 ECL", page_icon="🏦", layout="wide")
ACCENT = "#2E4057"


@st.cache_resource(show_spinner="Loading data and models…")
def load_all():
    bundle = resolve_dataset()
    try:
        encoder, scorecard, gbm = load_artifacts()
    except (FileNotFoundError, OSError):
        result = run_pipeline(bundle.df, spec=bundle.spec)
        save_artifacts(result)
        encoder, scorecard, gbm = result.encoder, result.scorecard, result.gbm

    df = bundle.df
    woe = encoder.transform(df[bundle.spec.model_features])
    pd_sc = scorecard.predict_pd(woe)
    score = scorecard.score(woe)
    rating = scorecard.rating(score)

    metrics = {}
    if config.METRICS_JSON.exists():
        metrics = json.loads(config.METRICS_JSON.read_text(encoding="utf-8"))
    return bundle, encoder, scorecard, gbm, df, woe, pd_sc, score, rating, metrics


bundle, encoder, scorecard, gbm, df, woe, pd_sc, score, rating, metrics = load_all()

st.title("🏦 Credit Risk — PD Scorecard & IFRS 9 ECL")
st.caption(
    f"Data source: **{bundle.name}** · {len(df):,} loans · "
    f"default rate {df[bundle.spec.target].mean():.1%}"
)

tab_overview, tab_features, tab_perf, tab_validation, tab_scorecard, tab_ecl = st.tabs(
    ["📊 Overview", "🔍 Feature Analysis", "🎯 Model Performance", "🧪 Validation",
     "💳 Scorecard", "🏦 IFRS 9 ECL"]
)

# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------
with tab_overview:
    base_ecl = ecl.compute_ecl(df, pd_sc)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Loans", f"{len(df):,}")
    c2.metric("Default rate", f"{df[bundle.spec.target].mean():.1%}")
    c3.metric("Total EAD", f"${base_ecl['ead'].sum()/1e6:,.1f}M")
    c4.metric("Total ECL", f"${base_ecl['ecl'].sum()/1e6:,.1f}M")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(x=score, nbins=40, title="Credit score distribution",
                           color_discrete_sequence=[ACCENT])
        fig.update_layout(xaxis_title="Scorecard points", yaxis_title="Loans")
        st.plotly_chart(fig, width="stretch")
    with right:
        by_purpose = df.assign(pd=pd_sc).groupby("purpose")["pd"].mean().sort_values()
        fig = px.bar(by_purpose, orientation="h", title="Average PD by loan purpose",
                     color_discrete_sequence=[ACCENT])
        fig.update_layout(xaxis_title="Mean PD", yaxis_title="", showlegend=False)
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# 2. Feature analysis (WoE / IV)
# ---------------------------------------------------------------------------
with tab_features:
    iv = encoder.iv_summary()
    st.subheader("Information Value")
    fig = px.bar(iv.sort_values("iv"), x="iv", y="feature", orientation="h", color="strength",
                 title="Feature Information Value (predictive power)")
    st.plotly_chart(fig, width="stretch")

    feat = st.selectbox("Inspect a feature's WoE bins", list(encoder.bins_))
    binning = encoder.bins_[feat]
    table = binning.table.copy()
    fig = go.Figure()
    fig.add_bar(x=table["bin"].astype(str), y=table["event_rate"], name="Event (default) rate",
                marker_color="#C44E52", yaxis="y2", opacity=0.4)
    fig.add_scatter(x=table["bin"].astype(str), y=table["woe"], name="WoE",
                    mode="lines+markers", marker_color=ACCENT)
    fig.update_layout(
        title=f"{feat} — WoE and default rate by bin (IV={binning.iv:.3f})",
        yaxis=dict(title="WoE"), yaxis2=dict(title="Default rate", overlaying="y", side="right"),
        xaxis_title="Bin",
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(table, width="stretch")

# ---------------------------------------------------------------------------
# 3. Model performance
# ---------------------------------------------------------------------------
with tab_perf:
    st.subheader("Discrimination (held-out test set)")
    if metrics:
        perf = pd.DataFrame({"Scorecard (LR)": metrics["scorecard"], "XGBoost": metrics["xgboost"]}).T
        perf.columns = [c.upper() for c in perf.columns]
        st.dataframe(perf.style.format("{:.3f}"), width="stretch")
        st.caption(f"PSI (train vs test): {metrics.get('psi_train_test', float('nan')):.4f} "
                   "— below 0.10 indicates a stable model.")
    else:
        st.info("Run `python scripts/train.py` to compute held-out metrics.")

    y = df[bundle.spec.target].to_numpy()
    pd_gbm = gbm.predict_pd(df[bundle.spec.model_features])

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        for label, scores, color in [("Scorecard", pd_sc, ACCENT), ("XGBoost", pd_gbm, "#C44E52")]:
            fpr, tpr, _ = roc_curve(y, scores)
            fig.add_scatter(x=fpr, y=tpr, mode="lines", name=label, line_color=color)
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"),
                        showlegend=False)
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        st.plotly_chart(fig, width="stretch")
    with col2:
        order = np.argsort(pd_sc)
        ys = y[order]
        cum_bad = np.cumsum(ys) / max(ys.sum(), 1)
        cum_good = np.cumsum(1 - ys) / max((1 - ys).sum(), 1)
        x = np.linspace(0, 1, len(ys))
        fig = go.Figure()
        fig.add_scatter(x=x, y=cum_good, mode="lines", name="Cumulative good", line_color=ACCENT)
        fig.add_scatter(x=x, y=cum_bad, mode="lines", name="Cumulative bad", line_color="#C44E52")
        fig.update_layout(title="KS separation (scorecard)", xaxis_title="Population sorted by score",
                          yaxis_title="Cumulative share")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# 4. Validation (calibration, gains/KS, out-of-time)
# ---------------------------------------------------------------------------
with tab_validation:
    y_all = df[bundle.spec.target].to_numpy()

    if metrics:
        ci = metrics["scorecard_ci"]
        hl = metrics["hosmer_lemeshow"]
        oot = metrics.get("out_of_time")
        c1, c2, c3 = st.columns(3)
        c1.metric("Gini (95% CI)", f"{ci['gini']['point']:.3f}",
                  f"[{ci['gini']['ci_low']:.3f}, {ci['gini']['ci_high']:.3f}]")
        c2.metric("Hosmer–Lemeshow p", f"{hl['p_value']:.3f}",
                  "well calibrated" if hl["p_value"] > 0.05 else "recalibrate")
        if oot:
            c3.metric(f"Out-of-time AUROC ({oot['test_year']})", f"{oot['auroc']:.3f}",
                      f"PSI {oot['score_psi']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Calibration")
        calib = validation.calibration_table(y_all, pd_sc)
        fig = go.Figure()
        fig.add_scatter(x=calib["predicted"], y=calib["observed"], mode="markers+lines",
                        name="Model", line_color=ACCENT)
        lim = float(max(calib["predicted"].max(), calib["observed"].max()))
        fig.add_scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfect",
                        line=dict(dash="dash", color="grey"))
        fig.update_layout(xaxis_title="Predicted PD", yaxis_title="Observed default rate")
        st.plotly_chart(fig, width="stretch")
    with col2:
        st.subheader("Rating masterscale")
        ms = validation.rating_masterscale(rating, pd_sc, y_all)
        fig = go.Figure()
        fig.add_bar(x=ms["grade"], y=ms["predicted_pd"], name="Predicted PD", marker_color=ACCENT)
        fig.add_bar(x=ms["grade"], y=ms["observed_dr"], name="Observed default", marker_color="#C44E52")
        fig.update_layout(barmode="group", xaxis_title="Rating grade", yaxis_title="Default rate")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Gains / KS by decile")
    gains = validation.gains_table(y_all, pd_sc)
    st.dataframe(
        gains.style.format({"bad_rate": "{:.1%}", "cum_bad_rate": "{:.1%}",
                            "cum_good_rate": "{:.1%}", "ks": "{:.3f}", "lift": "{:.2f}"}),
        width="stretch",
    )

    if "vintage" in df.columns and df["vintage"].notna().any():
        st.subheader("Score stability by vintage (PSI vs earliest)")
        psi_v = validation.psi_by_vintage(score, df["vintage"])
        st.dataframe(psi_v.style.format({"psi_vs_base": "{:.4f}"}), width="stretch")


# ---------------------------------------------------------------------------
# 5. Scorecard + borrower scoring
# ---------------------------------------------------------------------------
with tab_scorecard:
    st.subheader("Points scorecard")
    st.caption("Base score 600 · 50:1 base odds · 20 points to double the odds.")
    st.dataframe(scorecard.scorecard_table(), width="stretch", height=320)

    st.subheader("Score a borrower")
    with st.form("score_form"):
        cols = st.columns(3)
        inputs = {}
        for i, feat in enumerate(bundle.spec.numeric):
            col = cols[i % 3]
            median = float(df[feat].median())
            inputs[feat] = col.number_input(feat, value=round(median, 2))
        for i, feat in enumerate(bundle.spec.categorical):
            col = cols[i % 3]
            options = sorted(df[feat].astype(str).unique())
            inputs[feat] = col.selectbox(feat, options)
        submitted = st.form_submit_button("Score")

    if submitted:
        row = pd.DataFrame([inputs])
        row_woe = encoder.transform(row)
        pd_hat = float(scorecard.predict_pd(row_woe)[0])
        pts = float(scorecard.score(row_woe)[0])
        grade = scorecard.rating(np.array([pts]))[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Probability of default", f"{pd_hat:.2%}")
        m2.metric("Credit score", f"{pts:.0f}")
        m3.metric("Rating grade", grade)

# ---------------------------------------------------------------------------
# 6. IFRS 9 ECL cockpit
# ---------------------------------------------------------------------------
with tab_ecl:
    st.subheader("Scenario assumptions")
    c1, c2, c3 = st.columns(3)
    lgd_base = c1.slider("Baseline LGD", 0.20, 0.90, ECLParams.lgd_base, 0.05)
    macro = c2.slider("Macro PD multiplier (stress)", 0.5, 3.0, 1.0, 0.1)
    sicr_abs = c3.slider("SICR absolute PD threshold", 0.05, 0.50, ECLParams.sicr_pd_absolute, 0.05)

    params = ECLParams(lgd_base=lgd_base, macro_pd_multiplier=macro, sicr_pd_absolute=sicr_abs)
    result = ecl.compute_ecl(df, pd_sc, params)
    summary = ecl.portfolio_summary(result)

    base = ecl.portfolio_summary(ecl.compute_ecl(df, pd_sc))
    total_ecl = summary.loc["Total", "total_ecl"]
    delta = total_ecl - base.loc["Total", "total_ecl"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Total ECL", f"${total_ecl/1e6:,.2f}M", f"{delta/1e6:+,.2f}M vs base")
    k2.metric("Portfolio coverage", f"{summary.loc['Total', 'coverage_ratio']:.2%}")
    k3.metric("Stage 2 + 3 loans", f"{int((result['stage'] >= 2).sum()):,}")

    disp = summary.copy()
    for col in ("total_ead", "total_ecl"):
        disp[col] = disp[col].map(lambda v: f"${v/1e6:,.2f}M")
    for col in ("avg_pd", "coverage_ratio"):
        disp[col] = disp[col].map(lambda v: f"{v:.2%}")
    disp["n_loans"] = disp["n_loans"].map(lambda v: f"{int(v):,}")
    st.dataframe(disp, width="stretch")

    c1, c2 = st.columns(2)
    stages = result["stage"].value_counts().reindex([1, 2, 3]).fillna(0)
    with c1:
        fig = px.bar(x=[f"Stage {i}" for i in stages.index], y=stages.values,
                     title="Loans by IFRS 9 stage", color_discrete_sequence=[ACCENT])
        fig.update_layout(xaxis_title="", yaxis_title="Loans")
        st.plotly_chart(fig, width="stretch")
    with c2:
        ecl_by_stage = result.groupby("stage")["ecl"].sum().reindex([1, 2, 3]).fillna(0)
        fig = px.bar(x=[f"Stage {i}" for i in ecl_by_stage.index], y=ecl_by_stage.values / 1e6,
                     title="ECL by stage ($M)", color_discrete_sequence=["#C44E52"])
        fig.update_layout(xaxis_title="", yaxis_title="ECL ($M)")
        st.plotly_chart(fig, width="stretch")
