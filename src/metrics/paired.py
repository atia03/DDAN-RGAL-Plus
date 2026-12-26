import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

def comparisons(rows):
    frame=pd.DataFrame(rows).pivot(index="seed",columns="method",values="accuracy")
    if len(frame)!=5 or frame.isna().any().any():raise ValueError("Requires paired five-seed results")
    results=[]
    for k in frame:
        x=frame[k].to_numpy()
        d=frame.full.to_numpy()-x
        var=x.std(ddof=1)
        margin=stats.t.ppf(.975,4)*var/np.sqrt(5)
        results.append(dict(method=k,mean=x.mean(),std=var,median=np.median(x),iqr=stats.iqr(x),minimum=x.min(),maximum=x.max(),lower=x.mean()-margin,upper=x.mean()+margin,paired_difference=d.mean(),dz=d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else None,p=stats.ttest_rel(frame.full,x).pvalue if d.std(ddof=1)>0 else None))
    valid=[r for r in results if r["p"] is not None]
    if valid:
        for r,p in zip(valid,multipletests([r["p"] for r in valid],method="holm")[1]):r["holm"]=p
    return results
