import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

def build_models(X,seed):
    numeric=X.select_dtypes(include="number").columns.tolist()
    categorical=[f for f in X.columns if f not in numeric]
    def preprocessor():
        return ColumnTransformer([
            ("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
            ("category",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),
                                  ("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=5,max_categories=30,sparse_output=False))]),categorical),
        ],sparse_threshold=0)
    return {"validator_logistic":Pipeline([("prep",preprocessor()),("model",LogisticRegression(max_iter=1000,random_state=seed))]),
            "validator_hgb":Pipeline([("prep",preprocessor()),("model",HistGradientBoostingClassifier(max_iter=80,random_state=seed))])}

def model_importance(model,X_val,y_val,seed):
    # Validation-only sample; do not tune on the final holdout.
    if len(X_val)>3000:
        idx=np.random.default_rng(seed).choice(len(X_val),size=3000,replace=False)
        X_val,y_val=X_val.iloc[idx],y_val.iloc[idx]
    if y_val.nunique()<2:return pd.DataFrame(columns=["feature","auc_drop","std"])
    imp=permutation_importance(model,X_val,y_val,scoring="roc_auc",n_repeats=4,random_state=seed,n_jobs=1)
    return pd.DataFrame({"feature":X_val.columns,"auc_drop":imp.importances_mean,"std":imp.importances_std}).sort_values("auc_drop",ascending=False)

def sensitivity(model,X_train,X_test,features):
    baseline=model.predict_proba(X_test)[:,1];out=[]
    for feature in features:
        if feature not in X_test or not pd.api.types.is_numeric_dtype(X_test[feature]):
            raise ValueError(f"Sensitivity feature must be an approved numeric predictor: {feature}")
        values=pd.to_numeric(X_train[feature],errors="coerce").dropna()
        low,high=values.min(),values.max()
        for delta in [-.10,.10]:
            shocked=X_test.copy();shocked[feature]=(shocked[feature]*(1+delta)).clip(low,high)
            p=model.predict_proba(shocked)[:,1]
            out.append({"feature":feature,"shock_fraction":delta,"baseline_mean_pd":float(baseline.mean()),
                        "stressed_mean_pd":float(p.mean()),"delta_mean_pd":float((p-baseline).mean()),
                        "train_min":float(low),"train_max":float(high)})
    return pd.DataFrame(out,columns=["feature","shock_fraction","baseline_mean_pd","stressed_mean_pd","delta_mean_pd","train_min","train_max"])
