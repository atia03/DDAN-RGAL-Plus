import numpy as np
from sklearn import metrics as sk
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

def calibrate(logits,y):
    def nll(t):
        return sk.log_loss(y,softmax(logits/t,axis=1),labels=np.arange(5))
    return float(minimize_scalar(nll,bounds=(.05,10.),method="bounded").x)

def reliability(y,p,bins=15):
    confidence=p.max(1)
    good=p.argmax(1)==y
    rows=[]
    for i in range(bins):
        idx=np.minimum((confidence*bins).astype(int),bins-1)==i
        if idx.any():rows.append(dict(bin=i,count=int(idx.sum()),confidence=float(confidence[idx].mean()),accuracy=float(good[idx].mean())))
    return rows

def risk(y,p,u):
    order=np.argsort(u,kind="stable")
    count=np.arange(1,len(y)+1)
    return count/len(y),np.cumsum((p.argmax(1)!=y)[order])/count

def metrics(y,p,u=None):
    y=np.asarray(y,dtype=int)
    p=np.asarray(p,dtype=float)
    if len(y)!=len(p) or not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5):raise ValueError("Invalid probabilities")
    pred=p.argmax(1)
    err=(pred!=y).astype(float)
    labels=np.arange(5)
    m=sk.confusion_matrix(y,pred,labels=labels)
    active=np.unique(y)
    prec,rec,f1,support=sk.precision_recall_fscore_support(y,pred,labels=labels,zero_division=0)
    per=[]
    for i in labels:
        pos=y==i
        auc=ap=None
        if 0<pos.sum()<len(y):
            auc=float(sk.roc_auc_score(pos,p[:,i]))
            ap=float(sk.average_precision_score(pos,p[:,i]))
        per.append(dict(index=int(i),support=int(support[i]),precision=float(prec[i]) if pos.any() else None,recall=float(rec[i]) if pos.any() else None,f1=float(f1[i]) if pos.any() else None,specificity=float((pred[~pos]!=i).mean()) if (~pos).any() else None,auroc=auc,ap=ap))
    bins=reliability(y,p)
    gaps=[abs(r["confidence"]-r["accuracy"]) for r in bins]
    if u is None:u=1-p.max(1)
    keep=u<=.85
    corr=spearmanr(u,err).statistic if np.ptp(err)>0 and np.ptp(u)>0 else None
    return dict(n=len(y),accuracy=float(1-err.mean()),error=float(err.mean()),balanced_accuracy=float(rec[active].mean()),macro_precision=float(prec[active].mean()),macro_recall=float(rec[active].mean()),macro_f1=float(f1[active].mean()),weighted_f1=float(f1@support/len(y)),micro_f1=float(1-err.mean()),mcc=float(sk.matthews_corrcoef(y,pred)) if len(active)>1 else None,kappa=float(sk.cohen_kappa_score(y,pred)) if len(active)>1 else None,confusion=m.tolist(),per_class=per,macro_auroc=float(np.mean([r["auroc"] for r in per if r["auroc"]!=None])) if len(active)>1 else None,average_precision=float(np.mean([r["ap"] for r in per if r["ap"]!=None])) if len(active)>1 else None,ece=sum(r["count"]*g for r,g in zip(bins,gaps))/len(y),mce=max(gaps),confidence=float(p.max(1).mean()),brier=float(np.square(p-np.eye(5)[y]).sum(1).mean()),nll=float(-np.log(p[np.arange(len(y)),y].clip(1e-15)).mean()),reliability=bins,aurc=float(risk(y,p,u)[1].mean()),error_correlation=float(corr) if corr!=None else None,coverage=float(keep.mean()),accepted_accuracy=float(1-err[keep].mean()) if keep.any() else None,uncertainty_correct=float(u[err==0].mean()) if (err==0).any() else None,uncertainty_incorrect=float(u[err==1].mean()) if err.any() else None)

def grouped(y,p,groups):
    import pandas as pd
    frame=pd.DataFrame(p)
    frame["g"]=groups
    frame["y"]=y
    # Mixed-label components contribute one observation per observed label.
    means=frame.groupby(["g","y"]).mean()
    out=metrics(means.index.get_level_values("y").to_numpy(),means.to_numpy())
    agg=frame.assign(correct=(p.argmax(1)==y)).groupby("g").correct.agg(["sum","count"]).to_numpy()
    rng=np.random.default_rng(42)
    samples=[]
    for _ in range(2000):
        hit,n=agg[rng.integers(len(agg),size=len(agg))].sum(0)
        samples.append(hit/n)
    out["image_accuracy_cluster_ci"]=np.quantile(samples,[.025,.975]).tolist()
    return out
