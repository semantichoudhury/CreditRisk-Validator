import pandas as pd

def evaluate_findings(cfg,quality,leaks,duplicates,perf,stability,segments,developer_available,score_stability=None):
    rows=[]
    def add(sev,category,description,evidence,remediation):
        rows.append({"finding_id":f"F{len(rows)+1:03d}","severity":sev,"category":category,
                     "finding":description,"evidence":evidence,"remediation":remediation,
                     "owner":"Unassigned","status":"Open"})
    t=cfg["thresholds"]
    if duplicates:
        add("Medium","Data quality","Duplicate input rows detected",str(duplicates),"Investigate repeated loans; document disposition.")
    for r in quality[quality.approved_predictor & (quality.missing_pct>t["missing_warn_pct"])].itertuples():
        add("Medium","Data quality",f"{r.column}: missingness threshold breached",f"{r.missing_pct:.2f}%","Investigate missingness and its timing; assess imputation.")
    for r in leaks.itertuples():
        add("High" if r.blocking else "Medium","Leakage",f"{r.feature}: {r.issue}","Automated screening; investigate feature provenance","Document availability at point of prediction or exclude.")
    for r in perf[perf["split"]=="test"].itertuples():
        if pd.notna(r.auc) and r.auc<t["auc_min"]:
            add("High","Discrimination",f"{r.model}: AUC below illustrative threshold",f"AUC {r.auc:.4f}","Investigate discriminatory ability and business suitability.")
        if abs(r.calibration_gap)>t["calibration_gap_max"]:
            add("Medium","Calibration",f"{r.model}: material mean PD gap",f"gap {r.calibration_gap:+.4f}","Assess calibration by risk bands; evaluate recalibration on separate data.")
    for r in stability.itertuples():
        if pd.notna(r.psi) and r.psi>=t["psi_warn"]:
            add("High" if r.psi>=t["psi_high"] else "Medium","Stability",f"{r.feature}: PSI threshold breached",f"PSI {r.psi:.4f}","Review population changes and implications.")
    if score_stability is not None:
        for r in score_stability.itertuples():
            if pd.notna(r.score_psi) and r.score_psi>=t["psi_warn"]:
                add("High" if r.score_psi>=t["psi_high"] else "Medium","Score stability",
                    f"{r.model}: score distribution shifted",f"Score PSI {r.score_psi:.4f}",
                    "Assess model usage and changes in score distribution.")
    if not segments.empty:
        for r in segments.itertuples():
            if r.n<t["segment_min_n"]:continue
            if pd.notna(r.auc) and r.auc<t["auc_min"]:
                add("Medium","Segments",f"{r.model}: weak discrimination in {r.segment}={r.value}",f"n={r.n}, AUC={r.auc:.4f}","Assess representativeness and subgroup performance.")
    if cfg["split_strategy"]!="chronological":
        add("Medium","Backtesting","No time-based holdout assessed","Random stratified split","Obtain origination vintages and a frozen later-period test.")
    elif "synthetic" in cfg["dataset_label"].lower():
        add("Medium","Backtesting","Chronological test is simulated, not historical evidence",cfg["dataset_label"],"Obtain actual public historical vintages if the use case warrants.")
    if not developer_available:
        add("High","Scope","No aligned frozen developer predictions supplied","Only independently trained validator models were evaluated","Obtain same-holdout champion predictions and provenance before giving a developer-model opinion.")
    else:
        hold=perf[perf["split"]=="test"].set_index("model")
        dev=hold.loc["developer_champion","auc"]
        independent=hold.loc[["validator_logistic","validator_hgb"],"auc"].max()
        if independent-dev>t["benchmark_auc_gap"]:
            add("Medium","Benchmarking","Independent benchmark materially exceeds developer champion AUC",f"Difference {independent-dev:.4f}","Investigate the performance/interpretability trade-off; do not select using holdout alone.")
    if not cfg["ead_column"] or not cfg["lgd_column"]:
        add("Medium","Stress assumptions","At least one exposure/loss input is illustrative","Flat configured EAD/LGD used where absent","Validate exposure and severity definitions with suitable data.")
    add("Info","Governance","Conceptual soundness and manual review remain required","Automated results do not establish regulatory compliance","Complete conceptual review, validate assumptions and obtain independent human review.")
    return pd.DataFrame(rows)

def recommendation(findings,developer_available):
    if not developer_available:return "INSUFFICIENT DEVELOPER-MODEL EVIDENCE"
    if (findings.severity=="High").any():return "ESCALATE FOR MATERIAL FINDINGS / HUMAN REVIEW"
    if (findings.severity=="Medium").any():return "CONDITIONAL REVIEW / REMEDIATION REQUIRED"
    return "NO AUTOMATED MATERIAL BREACHES / HUMAN REVIEW REQUIRED"
