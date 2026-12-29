from pathlib import Path
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,KeepTogether

def write_pdf(out,summary,perf,findings,stress):
    path=Path(out)/"validation_report.pdf"
    doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=19*mm,bottomMargin=18*mm)
    styles=getSampleStyleSheet();styles["Normal"].leading=14
    def para(s,style="Normal"):return Paragraph(escape(str(s)),styles[style])
    def cell(v):
        if pd.isna(v):v="N/A"
        elif isinstance(v,float):v=f"{v:.4f}"
        return para(v)
    def table(frame,widths):
        rows=[[para(c,"BodyText") for c in frame.columns]]+[[cell(v) for v in row] for row in frame.itertuples(index=False,name=None)]
        t=Table(rows,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#DDEBF4")),
            ("VALIGN",(0,0),(-1,-1),"TOP"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F3F6F9")]),
            ("BOTTOMPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6)]))
        return t
    story=[para("CreditRisk Validator | Independent Validation","Title"),Spacer(1,5*mm),
           para("Personal portfolio — analytical evidence, not a regulatory certification.","Italic"),
           para("Executive recommendation","Heading2"),para(summary["recommendation"]),
           para("Run and scope","Heading2")]
    for label,key in [("Run ID","run_id"),("Data source","dataset_label"),("Split","split_strategy"),
                      ("Input rows","n_rows"),("Train / validation / test","split_counts"),("Developer predictions used","developer_available"),
                      ("Code commit","git_commit"),("Data SHA256","data_sha256")]:
        story += [para(f"{label}: {summary[key]}"),Spacer(1,1*mm)]
    story += [para("Conceptual soundness","Heading2"),para("Manual conceptual review, intended use, feature timing and target definition must be completed using the review template. No automated opinion substitutes for human independent challenge."),
              para("Held-out performance","Heading2")]
    p=perf[perf["split"]=="test"][["model","n","auc","gini","ks","brier","calibration_gap"]].copy()
    p.columns=["Model","N","AUC","Gini","KS","Brier","PD gap"]
    story += [table(p,[44*mm,13*mm,17*mm,17*mm,17*mm,20*mm,22*mm]),Spacer(1,3*mm),
              para("See run artifacts for calibration bands, AUC confidence intervals, feature stability, segments, vintage analysis, sensitivity and permutation importance."),
              para("Illustrative one-period stress test","Heading2"),para(f"PD source: {summary['stress_model']}. Exposure and severity assumptions: {summary['stress_assumptions']} Not a full IFRS 9 lifetime impairment calculation.")]
    s=stress[["name","weight","pd_multiplier","lgd_multiplier","ecl","weighted_ecl"]].copy()
    s["ecl"]=s.ecl.round(2);s["weighted_ecl"]=s.weighted_ecl.round(2)
    s.columns=["Scenario","Weight","PD factor","LGD factor","Loss","Weighted"]
    story += [table(s,[28*mm,20*mm,23*mm,23*mm,29*mm,29*mm]),para(f"Scenario-weighted illustrative loss: {summary['weighted_ecl']:,.2f}"),
              PageBreak(),para("Supporting validation evidence","Heading1")]
    quality=pd.read_csv(Path(out)/"data_quality.csv")
    leakage=pd.read_csv(Path(out)/"leakage_checks.csv")
    story += [para("Data quality and leakage","Heading2"),para(f"Input columns: {len(quality)}; approved predictors: {int(quality.approved_predictor.sum())}; duplicate observations excluding ID: {summary['duplicates']}; leakage screening flags: {len(leakage)}.")]
    missing=quality.loc[quality.approved_predictor,["column","missing_pct","n_missing"]].sort_values("missing_pct",ascending=False).head(8)
    story += [table(missing,[85*mm,32*mm,33*mm]),para("Calibration and discrimination uncertainty","Heading2")]
    ci=perf[perf["split"]=="test"][["model","auc_ci_low","auc_ci_high","cal_intercept","cal_slope"]]
    story += [table(ci,[44*mm,28*mm,28*mm,25*mm,25*mm]),para("Stability","Heading2")]
    stability=pd.read_csv(Path(out)/"feature_stability.csv").sort_values("psi",ascending=False).head(8)
    story += [table(stability[["feature","psi","train_missing_pct","test_missing_pct"]],[59*mm,22*mm,35*mm,34*mm])]
    if summary.get("split_dates"):story += [para(f"Split date bounds: {summary['split_dates']}")]
    story += [PageBreak(),para("Sensitivity, segmentation and explainability","Heading1")]
    sens=pd.read_csv(Path(out)/"sensitivity.csv")
    if sens.empty:story += [para("No numeric sensitivity features configured.")]
    else:
        story += [para("Bounded feature shocks on independent logistic model","Heading2"),
                  table(sens[["feature","shock_fraction","baseline_mean_pd","stressed_mean_pd","delta_mean_pd"]].head(12),[40*mm,25*mm,28*mm,29*mm,28*mm])]
    seg=pd.read_csv(Path(out)/"segment_analysis.csv")
    view=seg.loc[(seg.model=="validator_logistic") & (seg.status=="evaluated"),["segment","value","n","auc","calibration_gap"]].head(10)
    story += [para("Selected eligible segments (full results in CSV)","Heading2")]
    if not view.empty:story += [table(view,[40*mm,40*mm,15*mm,22*mm,33*mm])]
    else:story += [para("No sufficiently supported segments for the selected benchmark.")]
    exp=pd.read_csv(Path(out)/"explainability.csv")
    story += [para("Top independent logistic permutation importance (validation split)","Heading2"),
              table(exp[exp.model=="validator_logistic"][["feature","auc_drop","std"]].head(6),[80*mm,35*mm,35*mm]),
              para("Developer explainability and sensitivity require separately supplied developer model access."),
              PageBreak(),para("Validation findings and limitations","Heading1")]
    for row in findings.itertuples():
        story += [KeepTogether([para(f"{row.finding_id} | {row.severity} | {row.category}","Heading3"),
           para(row.finding),para(f"Evidence: {row.evidence}"),
           para(f"Recommended remediation: {row.remediation}"),Spacer(1,3*mm)])]
    story += [para("Review and approval","Heading2"),
              para("The findings ledger is initially open and unassigned. Record actual review, ownership, remediation and evidence in the run-specific review log. No automated result is approval.")]
    def footer(canvas,doc):
        canvas.setFont("Helvetica",8);canvas.setFillColor(colors.HexColor("#52616B"))
        canvas.drawString(18*mm,10*mm,"Portfolio project | Independent validation")
        canvas.drawRightString(192*mm,10*mm,f"Page {doc.page}")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return path
