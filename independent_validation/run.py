"""Run from the repository root: python -m independent_validation.run --config ..."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_curve
from . import __version__
from .config import load_config
from .data import load_data,audit,split_data,feature_stability
from .models import build_models,model_importance,sensitivity
from .metrics import performance,calibration,psi_numeric,stress_ecl,check_probabilities
from .findings import evaluate_findings,recommendation
from .report import write_pdf

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def json_dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+"\n")

def git_commit():
    try:return subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except (subprocess.SubprocessError,FileNotFoundError):return "not in Git"

def source_fingerprint():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()

def save_manifest(df,cfg,train,val,test,out):
    split=np.empty(len(df),dtype=object)
    split[train]="train";split[val]="validation";split[test]="test"
    table=pd.DataFrame({"row_id":df._validation_row_id,"split":split,"target":df[cfg["target"]]})
    if cfg["date_column"]:table["date"]=df[cfg["date_column"]]
    table.to_csv(out/"split_manifest.csv",index=False)
    template=table[table.split=="test"][["row_id","target"]].copy()
    template["champion_pd"]="";template["challenger_pd"]=""
    template.to_csv(out/"developer_predictions_template.csv",index=False)
    return sha(out/"split_manifest.csv")

def developer_scores(cfg,df,test,data_hash,manifest_hash):
    if not cfg["developer_predictions"]:return {}
    prov=cfg["developer_provenance"] or {}
    for k in ["model_version","upstream_commit","label_definition","prediction_horizon","data_sha256","split_manifest_sha256"]:
        if not prov.get(k):raise ValueError(f"Developer comparison missing provenance: {k}")
    if prov["data_sha256"]!=data_hash or prov["split_manifest_sha256"]!=manifest_hash:
        raise ValueError("Developer provenance data or split hash does not match this run.")
    if prov.get("holdout_not_used_for_fit_or_tuning") is not True or prov.get("same_target_horizon") is not True:
        raise ValueError("Explicit holdout and target/horizon attestations required.")
    pred=pd.read_csv(cfg["developer_predictions"],dtype={"row_id":"string"})
    if not {"row_id","target","champion_pd"}.issubset(pred):raise ValueError("Developer export requires row_id,target,champion_pd.")
    if pred.row_id.isna().any() or pred.row_id.duplicated().any():raise ValueError("Duplicate or missing developer row ID.")
    expected=df.iloc[test]._validation_row_id.astype("string")
    if set(pred.row_id)!=set(expected):raise ValueError("Developer prediction IDs must EXACTLY match the frozen test split.")
    aligned=pred.set_index("row_id").loc[expected.to_list()]
    if not np.array_equal(pd.to_numeric(aligned.target).to_numpy(),df.iloc[test][cfg["target"]].to_numpy()):
        raise ValueError("Developer targets do not match trusted holdout labels.")
    scores={"developer_champion":check_probabilities(aligned.champion_pd.to_numpy())}
    if "challenger_pd" in aligned and aligned.challenger_pd.notna().any():
        scores["developer_challenger"]=check_probabilities(aligned.challenger_pd.to_numpy())
    return scores

def grouped_metrics(frame,p,y,model,group_name,groups,min_n):
    out=[]
    groups=pd.Series(groups).reset_index(drop=True).fillna("<missing>").astype(str)
    for value,ix in groups.groupby(groups,sort=True).groups.items():
        indices=np.asarray(list(ix),dtype=int)
        result=performance(np.asarray(y)[indices],np.asarray(p)[indices])
        if result["n"]<min_n or result["defaults"] in (0,result["n"]):
            for field in ("auc","gini","ks","auc_ci_low","auc_ci_high","cal_intercept","cal_slope"):result[field]=None
            status="insufficient sample or classes"
        else:status="evaluated"
        out.append({"model":model,"segment":group_name,"value":value,"status":status,**result})
    return out

def run(config_path,output_root="validation_artifacts"):
    cfg=load_config(config_path);df=load_data(cfg)
    quality,leaks,duplicates=audit(df,cfg)
    if not leaks.empty and leaks.blocking.any():
        print(leaks.to_string(index=False))
        raise ValueError("Blocking data/leakage screen; investigate and revise feature allowlist.")
    tr,va,te=split_data(df,cfg)
    root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc);run_id=now.strftime("%Y%m%dT%H%M%S%fZ")
    out=root/run_id;out.mkdir()
    data_hash=sha(cfg["data_path"]);manifest_hash=save_manifest(df,cfg,tr,va,te,out)
    json_dump(out/"config_snapshot.json",cfg)
    X=df[cfg["features"]].copy();y=df[cfg["target"]]
    # Convert nonnumeric predictors to consistent strings, preserving missing values.
    for f in X.columns:
        if not pd.api.types.is_numeric_dtype(X[f]):
            X[f]=X[f].map(lambda v: str(v) if pd.notna(v) else np.nan)
    models=build_models(X.iloc[tr],cfg["seed"])
    scores={};rows=[];cals=[];segments=[];vintages=[];importances=[];stability=[];rocs=[]
    ytest=y.iloc[te].to_numpy()
    for name,model in models.items():
        model.fit(X.iloc[tr],y.iloc[tr])
        for split,ix in [("train",tr),("validation",va),("test",te)]:
            p=model.predict_proba(X.iloc[ix])[:,1]
            rows.append({"model":name,"split":split,**performance(y.iloc[ix],p,
                         cfg["bootstrap_reps"] if split=="test" else 0,cfg["seed"])})
            if split=="test":scores[name]=p
            if split=="train":train_p=p
        stability.append({"model":name,"score_psi":psi_numeric(train_p,scores[name])})
        imp=model_importance(model,X.iloc[va],y.iloc[va],cfg["seed"])
        imp.insert(0,"model",name);importances.append(imp)
    dev=developer_scores(cfg,df,te,data_hash,manifest_hash)
    for name,p in dev.items():
        scores[name]=p
        rows.append({"model":name,"split":"test",**performance(ytest,p,cfg["bootstrap_reps"],cfg["seed"])})
        stability.append({"model":name,"score_psi":None}) # no developer train scores
    developer_available=bool(dev)
    testframe=df.iloc[te].reset_index(drop=True)
    for name,p in scores.items():
        fpr,tpr,_=roc_curve(ytest,p)
        # Use a common false-positive-rate grid for the dashboard comparison.
        grid=np.linspace(0,1,101)
        rocs.append(pd.DataFrame({"model":name,"fpr":grid,"tpr":np.interp(grid,fpr,tpr)}))
        cal=calibration(ytest,p);cal.insert(0,"model",name);cals.append(cal)
        for field in cfg["segments"]:
            segments+=grouped_metrics(testframe,p,ytest,name,field,testframe[field],cfg["thresholds"]["segment_min_n"])
        bands=pd.cut(p,[0,.05,.10,.20,.40,1],include_lowest=True).astype(str)
        segments+=grouped_metrics(testframe,p,ytest,name,"predicted_pd_band",bands,cfg["thresholds"]["segment_min_n"])
        if cfg["date_column"]:
            dates=pd.to_datetime(testframe[cfg["date_column"]],format=cfg["date_format"],errors="coerce")
            if dates.notna().all():
                vintages+=grouped_metrics(testframe,p,ytest,name,"vintage_month",dates.dt.to_period("M").astype(str),cfg["thresholds"]["segment_min_n"])
    perf=pd.DataFrame(rows);seg=pd.DataFrame(segments);vintage=pd.DataFrame(vintages,columns=seg.columns)
    feature_psi=feature_stability(df,tr,te,cfg["features"])
    sens=sensitivity(models["validator_logistic"],X.iloc[tr],X.iloc[te],cfg["sensitivity_features"])
    stress_model="developer_champion" if developer_available else "validator_logistic"
    ead=pd.to_numeric(testframe[cfg["ead_column"]],errors="coerce").to_numpy() if cfg["ead_column"] else cfg["default_ead"]
    lgd=pd.to_numeric(testframe[cfg["lgd_column"]],errors="coerce").to_numpy() if cfg["lgd_column"] else cfg["default_lgd"]
    stress=stress_ecl(scores[stress_model],ead,lgd,cfg["scenarios"])
    findings=evaluate_findings(cfg,quality,leaks,duplicates,perf,feature_psi,seg,developer_available,pd.DataFrame(stability))
    assumptions=f"EAD: {cfg['ead_column'] or ('flat '+str(cfg['default_ead']))}; LGD: {cfg['lgd_column'] or ('flat '+str(cfg['default_lgd']))}."
    summary={"run_id":run_id,"validator_version":__version__,"run_time_utc":now.isoformat(),
             "dataset_label":cfg["dataset_label"],"data_sha256":data_hash,"split_manifest_sha256":manifest_hash,
             "git_commit":git_commit(),"validator_source_sha256":source_fingerprint(),"python":sys.version.split()[0],"scikit_learn":sklearn.__version__,
             "n_rows":len(df),"split_strategy":cfg["split_strategy"],
             "split_counts":{"train":len(tr),"validation":len(va),"test":len(te)},
             "developer_available":developer_available,"developer_provenance":cfg["developer_provenance"] if developer_available else None,
             "stress_model":stress_model,"stress_assumptions":assumptions,"weighted_ecl":float(stress.weighted_ecl.sum()),
             "duplicates":duplicates,"findings_count":len(findings),"high_findings":int((findings.severity=="High").sum()),
             "recommendation":recommendation(findings,developer_available),
             "limitations":["Synthetic data is not historical evidence unless actual historical data is used.",
                            "Automated feature timing screen is not a substitute for documentation review.",
                            "Thresholds are illustrative; no employer or regulatory thresholds are implied.",
                            "Simplified ECL is one-period scenario-weighted, not full IFRS 9.",
                            "Sensitivity and permutation importance assess validator models, not frozen developer models."]}
    if cfg["split_strategy"]=="chronological":
        date=pd.to_datetime(df[cfg["date_column"]],format=cfg["date_format"],errors="raise")
        summary["split_dates"]={name:[str(date.iloc[ix].min()),str(date.iloc[ix].max())] for name,ix in [("train",tr),("validation",va),("test",te)]}
    pd.DataFrame({"row_id":testframe._validation_row_id,"target":ytest,**scores}).to_csv(out/"holdout_predictions.csv",index=False)
    for name,table in {"data_quality":quality,"leakage_checks":leaks,"performance":perf,
                      "calibration":pd.concat(cals,ignore_index=True),"roc_curves":pd.concat(rocs,ignore_index=True),"segment_analysis":seg,
                      "vintage_backtesting":vintage,"feature_stability":feature_psi,
                      "score_stability":pd.DataFrame(stability),"sensitivity":sens,
                      "stress_scenarios":stress,"explainability":pd.concat(importances,ignore_index=True),
                      "findings":findings}.items():
        table.to_csv(out/f"{name}.csv",index=False)
    json_dump(out/"summary.json",summary)
    write_pdf(out,summary,perf,findings,stress)
    (out/"review_log.jsonl").touch()
    json_dump(out/"review_template.json",{"run_id":run_id,"conceptual_soundness":"Pending","feature_timing":"Pending",
               "target_horizon":"Pending","data_representativeness":"Pending","limitations":"Pending","human_reviewer":"Pending"})
    temp=root/".latest.tmp";json_dump(temp,{"run_id":run_id});temp.replace(root/"latest.json")
    print(perf[perf.split=="test"][["model","n","auc","gini","ks","brier","calibration_gap"]].to_string(index=False))
    print(f"Recommendation: {summary['recommendation']}\nRun artifacts: {out}")
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--output-root",default="validation_artifacts")
    a=p.parse_args();run(a.config,a.output_root)
if __name__=="__main__":main()
