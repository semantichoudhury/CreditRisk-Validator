import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression

def check_probabilities(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError("Probabilities must be a nonempty finite 1D array in [0,1].")
    return p

def performance(y,p,bootstrap=0,seed=42):
    p=check_probabilities(p); y=np.asarray(y)
    if len(y)!=len(p) or not np.isin(y,[0,1]).all():raise ValueError("Binary labels aligned with probabilities required.")
    out={"n":len(y),"defaults":int(y.sum()),"observed":float(y.mean()),"predicted":float(p.mean()),
         "calibration_gap":float(p.mean()-y.mean()),"brier":float(brier_score_loss(y,p)),
         "log_loss":float(log_loss(y,p,labels=[0,1])),"auc":None,"gini":None,"ks":None,
         "auc_ci_low":None,"auc_ci_high":None,"cal_intercept":None,"cal_slope":None}
    if len(np.unique(y))<2:return out
    auc=float(roc_auc_score(y,p)); out.update(auc=auc,gini=2*auc-1,
                 ks=float(ks_2samp(p[y==1],p[y==0]).statistic))
    clipped=np.clip(p,1e-6,1-1e-6)
    z=np.log(clipped/(1-clipped)).reshape(-1,1)
    if np.std(z)>1e-12:
        reg=LogisticRegression(C=1e6,max_iter=1000).fit(z,y)
        out.update(cal_intercept=float(reg.intercept_[0]),cal_slope=float(reg.coef_[0,0]))
    if bootstrap:
        rng=np.random.default_rng(seed); samples=[]
        for _ in range(bootstrap):
            ix=rng.integers(0,len(y),len(y))
            if len(np.unique(y[ix]))==2:samples.append(roc_auc_score(y[ix],p[ix]))
        if samples:
            out["auc_ci_low"],out["auc_ci_high"]=map(float,np.quantile(samples,[.025,.975]))
    return out

def calibration(y,p):
    data=pd.DataFrame({"y":y,"pd":check_probabilities(p)})
    data["band"]=pd.cut(data.pd,np.linspace(0,1,11),include_lowest=True)
    result=data.groupby("band",observed=True).agg(
        n=("y","size"),observed=("y","mean"),predicted=("pd","mean")).reset_index()
    result["band"]=result.band.astype(str)
    return result

def psi_numeric(reference,current,bins=10):
    ref=np.asarray(reference,float); cur=np.asarray(current,float)
    ref=ref[np.isfinite(ref)];cur=cur[np.isfinite(cur)]
    if not len(ref) or not len(cur):return None
    edges=np.unique(np.quantile(ref,np.linspace(0,1,bins+1)))
    if len(edges)<2:
        lower,upper=edges[0]-1e-9,edges[0]+1e-9
        edges=np.array([-np.inf,lower,upper,np.inf])
    else:edges=np.r_[-np.inf,edges[1:-1],np.inf]
    a=np.histogram(ref,bins=edges)[0];b=np.histogram(cur,bins=edges)[0]
    a=(a+.5)/(a.sum()+.5*len(a));b=(b+.5)/(b.sum()+.5*len(b))
    return float(np.sum((b-a)*np.log(b/a)))

def psi_categorical(ref,cur):
    a=pd.Series(ref).fillna("<missing>").astype(str).value_counts()
    b=pd.Series(cur).fillna("<missing>").astype(str).value_counts()
    keys=a.index.union(b.index); a=a.reindex(keys,fill_value=0)+.5;b=b.reindex(keys,fill_value=0)+.5
    a=a/a.sum();b=b/b.sum()
    return float(((b-a)*np.log(b/a)).sum())

def stress_ecl(p,ead,lgd,scenarios):
    p=check_probabilities(p);ead=np.broadcast_to(np.asarray(ead,float),p.shape);lgd=np.broadcast_to(np.asarray(lgd,float),p.shape)
    if not np.isfinite(ead).all() or (ead<0).any() or not np.isfinite(lgd).all() or (lgd<0).any() or (lgd>1).any():
        raise ValueError("EAD must be nonnegative; LGD must be in [0,1].")
    weights=np.array([s["weight"] for s in scenarios],float)
    if not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1):
        raise ValueError("Nonnegative scenario weights must sum to one.")
    names=[s["name"] for s in scenarios]
    if len(names)!=len(set(names)):raise ValueError("Scenario names must be unique.")
    out=[]
    for s in scenarios:
        pm,lm=float(s["pd_multiplier"]),float(s["lgd_multiplier"])
        if not np.isfinite([pm,lm]).all() or min(pm,lm)<0:raise ValueError("Invalid stress multipliers.")
        stressed_pd=np.clip(p*pm,0,1);stressed_lgd=np.clip(lgd*lm,0,1)
        loss=float(np.sum(stressed_pd*ead*stressed_lgd))
        out.append({**s,"mean_pd":float(stressed_pd.mean()),"mean_lgd":float(stressed_lgd.mean()),
                    "ecl":loss,"weighted_ecl":loss*float(s["weight"])})
    return pd.DataFrame(out)
