"""Independent Streamlit dashboard; run from the CreditRisk-Validator repository root."""
import json
from pathlib import Path
import sys
import pandas as pd
import streamlit as st

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from independent_validation.review import record

st.set_page_config(page_title="CreditRisk Validator",page_icon="🔎",layout="wide")
st.title("CreditRisk Validator")
st.caption("Independent credit risk validation • personal portfolio • evidence, not regulatory certification")
root=REPO/"validation_artifacts"
runs=sorted([p for p in root.glob("*") if (p/"summary.json").is_file() and (p/"validation_report.pdf").is_file()],reverse=True)
if not runs:
    st.info("No completed run found. Run python -m independent_validation.run --config validator_demo_config.json first.")
    st.stop()
run=st.sidebar.selectbox("Validation run",runs,format_func=lambda p:p.name)
summary=json.loads((run/"summary.json").read_text())
cfg=json.loads((run/"config_snapshot.json").read_text())
def read(name):return pd.read_csv(run/f"{name}.csv")
def download(name,label=None):
    path=run/name
    st.download_button(label or f"Download {name}",data=path.read_bytes(),file_name=name,
                       mime="application/pdf" if name.endswith(".pdf") else ("text/csv" if name.endswith(".csv") else "application/json"))
perf=read("performance");hold=perf[perf.split=="test"]
findings=read("findings")
st.sidebar.caption(f"Dataset: {summary['dataset_label']}")
st.sidebar.caption(f"Split: {summary['split_strategy']}")
st.sidebar.caption(f"Developer predictions: {'Aligned' if summary['developer_available'] else 'Not supplied'}")
st.subheader(summary["recommendation"])
if not summary["developer_available"]:
    st.warning("Benchmark-only run. This is not an independent opinion on the frozen upstream developer model.")
cols=st.columns(4)
cols[0].metric("Portfolio rows",f"{summary['n_rows']:,}")
cols[1].metric("Test loans",f"{summary['split_counts']['test']:,}")
cols[2].metric("High findings",summary["high_findings"])
cols[3].metric("Illustrative weighted ECL",f"{summary['weighted_ecl']:,.2f}")
tabs=st.tabs(["Executive review","Data & leakage","Benchmarks","Calibration","Stability & vintages",
              "Segments","Sensitivity & stress","Explainability","Findings & review","Reports"])
with tabs[0]:
    st.subheader("Review scope")
    st.write({"Version":summary["validator_version"],"Run":summary["run_id"],"Data":summary["dataset_label"],
              "Split":summary["split_strategy"],"Code commit":summary["git_commit"]})
    st.dataframe(hold[["model","n","auc","gini","ks","brier","calibration_gap"]],hide_index=True,use_container_width=True)
    st.subheader("Limitations")
    for item in summary["limitations"]: st.write("• "+item)
    st.write("Thresholds are configurable and illustrative.");st.json(cfg["thresholds"])
with tabs[1]:
    q=read("data_quality")
    st.dataframe(q,use_container_width=True,hide_index=True)
    st.bar_chart(q.set_index("column")["missing_pct"])
    leaks=read("leakage_checks")
    if leaks.empty:st.info("No automated leakage-name or exact-copy flags. Feature lineage review remains mandatory.")
    else:st.dataframe(leaks,use_container_width=True,hide_index=True)
    download("data_quality.csv")
with tabs[2]:
    st.subheader("Held-out performance")
    st.dataframe(hold,hide_index=True,use_container_width=True)
    st.bar_chart(hold.set_index("model")[["auc","gini","ks"]])
    st.subheader("ROC curves (common FPR grid)")
    roc=read("roc_curves").pivot(index="fpr",columns="model",values="tpr")
    roc["random_reference"]=roc.index
    st.line_chart(roc)
    st.caption("Bootstrap AUC intervals use resampling of the final test set; validation set was used for interpretability only.")
    st.dataframe(perf,hide_index=True,use_container_width=True)
    download("performance.csv")
with tabs[3]:
    cal=read("calibration")
    model=st.selectbox("Calibration model",cal.model.unique(),key="cal_model")
    selected=cal[cal.model==model]
    st.dataframe(selected,hide_index=True,use_container_width=True)
    st.scatter_chart(selected,x="predicted",y="observed",size="n")
    st.caption("A well-calibrated model has similar predicted and observed default rates; sparse bands need caution.")
    download("calibration.csv")
with tabs[4]:
    st.subheader("Train vs test feature PSI")
    psi=read("feature_stability")
    st.dataframe(psi,hide_index=True,use_container_width=True)
    st.bar_chart(psi.set_index("feature")["psi"])
    st.subheader("Score PSI")
    st.dataframe(read("score_stability"),hide_index=True,use_container_width=True)
    vintage=read("vintage_backtesting")
    if vintage.empty:st.info("No vintage results available.")
    else:
        st.dataframe(vintage,use_container_width=True,hide_index=True)
        if summary["split_strategy"]!="chronological":st.warning("Vintage grouping of random holdout is not out-of-time validation.")
        if "synthetic" in summary["dataset_label"].lower():st.caption("Simulated vintage evidence only.")
    download("feature_stability.csv")
with tabs[5]:
    seg=read("segment_analysis")
    fields=st.multiselect("Segment fields",seg.segment.unique(),default=list(seg.segment.unique()))
    st.dataframe(seg[seg.segment.isin(fields)],hide_index=True,use_container_width=True)
    st.caption("Sparse/single-class segments suppress discrimination metrics. Segment analysis is not demographic fairness certification.")
    download("segment_analysis.csv")
with tabs[6]:
    sens=read("sensitivity")
    st.subheader("Validator logistic: bounded ±10% feature shocks")
    if sens.empty:st.info("No numeric sensitivity features configured.")
    else:st.dataframe(sens,hide_index=True,use_container_width=True)
    st.subheader("One-period stress loss")
    stress=read("stress_scenarios")
    st.caption(f"PD model: {summary['stress_model']}. {summary['stress_assumptions']}")
    st.dataframe(stress,hide_index=True,use_container_width=True)
    st.bar_chart(stress.set_index("name")["ecl"])
    st.caption("Illustrative PD×LGD×EAD scenario losses, not complete IFRS 9.")
    download("stress_scenarios.csv")
with tabs[7]:
    st.subheader("Permutation importance on validation split")
    exp=read("explainability")
    model=st.selectbox("Independent model",exp.model.unique(),key="exp_model")
    sel=exp[exp.model==model]
    st.dataframe(sel,hide_index=True,use_container_width=True)
    st.bar_chart(sel.set_index("feature")["auc_drop"])
    st.caption("Predictive dependence, not a causal effect; correlated predictors can shift importance.")
    download("explainability.csv")
with tabs[8]:
    st.subheader("Risk-based findings")
    st.dataframe(findings,hide_index=True,use_container_width=True)
    events=[json.loads(line) for line in (run/"review_log.jsonl").read_text().splitlines() if line.strip()]
    if events:st.dataframe(pd.DataFrame(events),hide_index=True,use_container_width=True)
    st.caption("Local demonstration only; does not enforce identity, permissions or immutable enterprise audit controls.")
    with st.form("review"):
        fid=st.selectbox("Finding",findings.finding_id)
        reviewer=st.text_input("Reviewer")
        owner=st.text_input("Finding owner")
        status=st.selectbox("Status",["Open","In review","Remediated (evidence pending)","Closed after review","Accepted risk (document justification)"])
        note=st.text_area("Evidence / justification")
        submitted=st.form_submit_button("Record review event")
    if submitted:
        try:
            record(run,fid,reviewer,owner,status,note)
            st.success("Review event appended.");st.rerun()
        except (ValueError,OSError) as e:st.error(str(e))
    download("findings.csv")
with tabs[9]:
    st.subheader("Run outputs")
    download("validation_report.pdf","Download independent validation report (PDF)")
    download("summary.json","Download run summary (JSON)")
    download("config_snapshot.json","Download frozen configuration")
    download("split_manifest.csv","Download split manifest")
    download("developer_predictions_template.csv","Download developer export template")
    download("review_template.json","Download conceptual review checklist")
    st.caption("PDF is a snapshot at run time; later human review events are available in the findings tab.")
