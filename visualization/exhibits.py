import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.protocol import OUT,registry,read
from evaluation.synthesis import tables
from src.metrics.scientific import risk
from src.interpretability.feature_views import embeddings,explanations

DEST=OUT/"figures"
DEST.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.prop_cycle":plt.cycler(color=["#176477","#bd532d","#6d548b","#859642","#353d51","#168573","#ba7938","#678db5"]),"pdf.fonttype":42,"svg.fonttype":"none"})

def publish(fig,key,frames):
    fig.tight_layout()
    for i,ax in enumerate(fig.axes):
        ax.text(.01,1.07,chr(65+i),weight="bold",transform=ax.transAxes)
    for ext in ("png","pdf","svg","tiff"):
        fig.savefig(DEST/f"{key}.{ext}",dpi=600,bbox_inches="tight",**({"pil_kwargs":{"compression":"tiff_lzw"}} if ext=="tiff" else {}))
    plt.close(fig)
    with pd.ExcelWriter(DEST/(key+".xlsx")) as w:
        for k,v in frames.items():v.to_excel(w,sheet_name=k,index=False)

def panels(key,data,label,cols,kind="bar"):
    fig,axes=plt.subplots(1,len(cols),figsize=(10,4),squeeze=False)
    for ax,col in zip(axes.flat,cols):
        if kind=="line":
            for name,g in data.groupby("run"):ax.plot(g[label],g[col],label=name)
            ax.legend(fontsize=6)
        elif kind=="box":
            parts=list(data.groupby(label))
            ax.boxplot([v[col] for k,v in parts],labels=[str(k) for k,v in parts])
        else:
            vals=data.groupby(label,sort=False)[col].mean()
            ax.bar(range(len(vals)),vals,color="#176477")
            ax.set_xticks(range(len(vals)),vals.index)
        ax.set_title(col.replace("_"," "))
        ax.tick_params(axis="x",rotation=65,labelsize=6)
        ax.grid(axis="y",alpha=.2)
    publish(fig,key,{"data":data})

def main():
    state=registry()
    t=tables(state)
    h=t["History"]
    h=h[h.run.str.startswith("full_")]
    panels("01_training",h,"epoch",["train_ce","f1"],"line")
    perf=pd.concat([t["source_test"],t["field_test"]])
    perf=perf[~perf.run.str.startswith("vary_")].copy()
    perf["cohort"]=perf.method+" "+perf.partition
    panels("02_comparison",perf,"cohort",["accuracy","macro_f1"])
    gap=t["Reality_gap"]
    panels("03_gap",gap[~gap.run.str.startswith("vary_")],"method",["gap_pp","mmd2"])
    per=t["Per_class"]
    panels("04_class",per[(per.partition=="field_test") & per.run.str.startswith("full_")],"index",["precision","recall","f1"])
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    conf=t["Confusion"]
    conf=conf[(conf.partition=="field_test") & conf.run.isin(["full_42","source_42","static_42"])]
    for ax,(method,g) in zip(axes,conf.groupby("method")):
        matrix=g.pivot(index="truth",columns="pred",values="count").to_numpy()
        ax.imshow(matrix/matrix.sum(1,keepdims=True),vmin=0,vmax=1,cmap="Blues")
        for (i,j),n in np.ndenumerate(matrix):ax.text(j,i,n,ha="center",va="center",color="white" if n>matrix[i].sum()*.55 else "black")
        ax.set(title=method,xlabel="Predicted",ylabel="Observed")
    publish(fig,"05_confusion",{"counts":conf})
    panels("06_rgam",h,"epoch",["train_coefficient","train_mmd2"],"line")
    panels("07_ugfa",h,"epoch",["train_uncertainty","train_max_weight","train_rejected"],"line")
    panels("08_ablation",t["Ablation"],"method",["macro_f1","accuracy"])
    panels("09_sensitivity",t["Sensitivity"],"run",["macro_f1","accuracy"])
    panels("10_efficiency",t["Efficiency"],"run",["accuracy","macro_f1"])
    rel=t["Reliability"]
    rel=rel[(rel.run=="full_42") & (rel.partition=="field_test") & rel["mode"].isin(["raw","calibrated"])]
    fig,ax=plt.subplots(1,2,figsize=(9,4))
    ax[0].plot([0,1],[0,1],"k--")
    for name,g in rel.groupby("mode"):
        ax[0].plot(g.confidence,g.accuracy,"o-",label=name)
        ax[1].bar(g.bin,g["count"],alpha=.5,label=name)
    for a in ax:a.legend()
    ax[0].set(xlabel="Confidence",ylabel="Accuracy")
    ax[1].set(xlabel="Confidence bin",ylabel="Images")
    publish(fig,"11_calibration",{"bins":rel})
    d=np.load(OUT/"full_42/field_test.npz")
    coverage,errors=risk(d["y"],d["p"],d["uncertainty"])
    fig,ax=plt.subplots(1,3,figsize=(10,3.6))
    ax[0].plot(coverage,errors)
    ax[0].set(xlabel="Coverage",ylabel="Risk")
    raw=pd.DataFrame({k:d[k] for k in ["entropy","variance","uncertainty","y"]})
    raw["correct"]=d["p"].argmax(1)==d["y"]
    for a,col in zip(ax[1:],["entropy","variance"]):
        for name,g in raw.groupby("correct"):a.hist(g[col],bins=25,alpha=.55,label="Correct" if name else "Incorrect")
        a.legend();a.set_xlabel(col)
    publish(fig,"12_risk",{"risk":pd.DataFrame(dict(coverage=coverage,risk=errors)),"uncertainty":raw})
    stress=t["Robustness"]
    stress["condition"]=stress.method+" "+stress.kind+" "+stress.level.astype(str)
    panels("13_robustness",stress,"condition",["relative_drop","ece"])
    emb=embeddings()
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    for ax,((method,red),g) in zip(axes.flat,emb.groupby(["method","reducer"])):
        for dom,sub in g.groupby("domain"):ax.scatter(sub.x,sub.y,c=sub.label,s=7,cmap="viridis",marker="o" if dom=="source" else "x",alpha=.65,label=dom)
        ax.legend(fontsize=6);ax.set_title(method+" / "+red)
    publish(fig,"14_features",{"coordinates":emb})
    maps=list(explanations(state))
    fig,axes=plt.subplots(len(maps)//2,2,figsize=(7,3*len(maps)//2))
    frames={"samples":pd.DataFrame([m for m,_,_ in maps])}
    for i,(ax,(meta,mask,img)) in enumerate(zip(axes.flat,maps)):
        ax.imshow(img);ax.axis("off");ax.set_title(meta["selection"]+" / "+meta["method"])
        frames[f"cam{i}"]=pd.DataFrame(mask)
    publish(fig,"15_interpretation",frames)
    panels("16_deployment",t["Benchmark"],"runtime",["median_ms","p95","fps"])
    bias=t["Crop_bias"]
    panels("17_bias",bias[(bias.factor=="crop") & bias.run.str.startswith("full_")],"value",["accuracy","macro_f1"])
    panels("18_variability",t["Comparison"],"method",["accuracy","macro_f1"],"box")
if __name__=="__main__":main()
