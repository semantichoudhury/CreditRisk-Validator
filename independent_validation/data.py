import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .metrics import psi_numeric, psi_categorical

def load_data(cfg):
    df=pd.read_csv(cfg["data_path"],low_memory=False,
                   dtype={cfg["id_column"]:"string"} if cfg["id_column"] else None)
    needed=set(cfg["features"]+cfg["segments"]+cfg["sensitivity_features"]+
               [cfg[k] for k in ("target","id_column","date_column","ead_column","lgd_column") if cfg[k]])
    if needed-set(df.columns):raise ValueError(f"Columns missing: {sorted(needed-set(df.columns))}")
    if cfg["target"] in cfg["features"] or cfg["id_column"] in cfg["features"] or cfg["date_column"] in cfg["features"]:
        raise ValueError("Target, identifier and split date may not be model predictors.")
    if "_validation_row_id" in df.columns:raise ValueError("Reserved column _validation_row_id already exists.")
    target=pd.to_numeric(df[cfg["target"]],errors="coerce")
    if target.isna().any() or not set(target.unique()).issubset({0,1}) or target.nunique()!=2:
        raise ValueError("Target must contain binary 0/1 labels, both classes, no missing.")
    df[cfg["target"]]=target.astype(int)
    ids=df[cfg["id_column"]].astype("string") if cfg["id_column"] else pd.Series([f"ROW-{i:08d}" for i in range(len(df))],dtype="string")
    if ids.isna().any() or ids.duplicated().any():raise ValueError("Row IDs must be present and unique.")
    df["_validation_row_id"]=ids
    return df

def audit(df,cfg):
    input_df=df.drop(columns=["_validation_row_id"])
    quality=pd.DataFrame({"column":input_df.columns,"dtype":input_df.dtypes.astype(str).values,
         "n_missing":input_df.isna().sum().values,"missing_pct":(input_df.isna().mean()*100).values,
         "unique_values":input_df.nunique().values})
    quality["approved_predictor"]=quality.column.isin(cfg["features"])
    flags=[]
    y=df[cfg["target"]]
    patterns=r"(^|_)(loan_status|recoveries|total_pymnt|total_payment|out_prncp|last_pymnt|post_default|future_default|charge_off|charged_off|default_flag|default|target|label)(_|$)"
    for feature in cfg["features"]:
        v=df[feature]; nonnull=v.notna()
        if feature in cfg["known_post_origination_features"]:
            flags.append({"feature":feature,"issue":"Declared post-origination feature","blocking":True})
        if re.search(patterns,feature.lower()):
            flags.append({"feature":feature,"issue":"Suspicious timing/label name; investigate","blocking":False})
        num=pd.to_numeric(v,errors="coerce")
        valid=num.notna()
        if valid.sum()>1 and valid.mean()>=.95 and num[valid].nunique()==2 and set(num[valid].unique()).issubset({0,1}):
            if (num[valid].to_numpy()==y[valid].to_numpy()).all() or (num[valid].to_numpy()==1-y[valid].to_numpy()).all():
                flags.append({"feature":feature,"issue":"Exact target or inverse-target copy","blocking":True})
        if not nonnull.any():flags.append({"feature":feature,"issue":"Predictor entirely missing","blocking":True})
        if pd.api.types.is_numeric_dtype(v) and np.isinf(pd.to_numeric(v,errors="coerce")).any():
            flags.append({"feature":feature,"issue":"Infinite numeric predictor","blocking":True})
    return quality,pd.DataFrame(flags,columns=["feature","issue","blocking"]),int(input_df.drop(columns=[cfg["id_column"]] if cfg["id_column"] else []).duplicated().sum())

def split_data(df,cfg):
    y=df[cfg["target"]]
    if cfg["split_strategy"]=="chronological":
        dates=pd.to_datetime(df[cfg["date_column"]],format=cfg["date_format"],errors="coerce")
        if dates.isna().any():raise ValueError("Unparseable/missing dates; fix or choose random split.")
        unique=np.sort(dates.unique()); n=len(unique)
        if n<5:raise ValueError("Need at least five distinct dates for chronological split.")
        a,b=unique[max(1,int(n*.6))],unique[max(2,int(n*.8))]
        tr=np.flatnonzero(dates<a); va=np.flatnonzero((dates>=a)&(dates<b)); te=np.flatnonzero(dates>=b)
    else:
        idx=np.arange(len(df))
        tr,rest=train_test_split(idx,test_size=.4,random_state=cfg["seed"],stratify=y)
        va,te=train_test_split(rest,test_size=.5,random_state=cfg["seed"],stratify=y.iloc[rest])
    for name,ix in [("train",tr),("validation",va),("test",te)]:
        if len(ix)<20 or y.iloc[ix].nunique()!=2:raise ValueError(f"{name} has too few rows or only one class.")
    if len(set(tr)&set(va)) or len(set(tr)&set(te)) or len(set(va)&set(te)):
        raise AssertionError("Split overlap.")
    return tr,va,te

def feature_stability(df,train,test,features):
    out=[]
    for f in features:
        a,b=df.iloc[train][f],df.iloc[test][f]
        if pd.api.types.is_numeric_dtype(a):value=psi_numeric(a,b)
        else:value=psi_categorical(a,b)
        out.append({"feature":f,"psi":value,"train_missing_pct":100*a.isna().mean(),
                    "test_missing_pct":100*b.isna().mean()})
    return pd.DataFrame(out)
