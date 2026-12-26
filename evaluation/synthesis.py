import json
import pandas as pd,numpy as np
from experiments.protocol import OUT,SPLIT,registry,read,BASE,save
from src.metrics.paired import comparisons

def tables(state):
    rows={}
    def add(key,d):rows.setdefault(key,[]).append(d)
    for name,r in state["runs"].items():
        c=r["config"]
        ident=dict(run=name,method=c["method"],seed=c["seed"],checkpoint=r.get("best_sha256"),checkpoint_path=r["checkpoint"])
        add("Registry",dict(**ident,**{k:str(v) for k,v in r.items() if k not in ("config","checkpoint")}))
        add("Configuration",dict(run=name,**c))
        if r["status"]!="trained":add("Incomplete",dict(**ident,status=r["status"],error=r.get("error")))
        if r.get("train_parameters"):add("Architecture",dict(**ident,**r["train_parameters"],inference=r["inference_parameters"]["total"]))
        dest=OUT/name
        if (dest/"history.json").exists():
            for x in read(dest/"history.json"):add("History",dict(**ident,**x))
        if not (dest/"metrics.json").exists():continue
        obj=read(dest/"metrics.json")
        assert obj["checkpoint"]==r["best_sha256"]
        for part,p in obj["partitions"].items():
            q=dict(**ident,partition=part)
            for mode in ("raw","calibrated","mc","group"):
                m=p[mode]
                add("Metrics",dict(**q,mode=mode,temperature=obj["temperature"] if mode=="calibrated" else 1,**{k:v for k,v in m.items() if not isinstance(v,list)},ci=m.get("image_accuracy_cluster_ci")))
                for item in m["reliability"]:add("Reliability",dict(**q,mode=mode,**item))
            for item in p["raw"]["per_class"]:add("Per_class",dict(**q,**item))
            for i,line in enumerate(p["raw"]["confusion"]):
                for j,n in enumerate(line):add("Confusion",dict(**q,truth=i,pred=j,count=n))
            for item in p.get("bias",[]):add("Crop_bias",dict(**q,**item))
        if "gap_pp" in obj:add("Reality_gap",dict(**ident,gap_pp=obj["gap_pp"],**obj["features"]))
        if (dest/"stress.json").exists():
            for x in read(dest/"stress.json"):add("Robustness",dict(**ident,**x))
    out={k:pd.DataFrame(v) for k,v in rows.items()}
    out.setdefault("Incomplete",pd.DataFrame(columns=["run","status","error"]))
    out["Hardware"]=pd.DataFrame([dict(item=k,value=str(v)) for k,v in state["hardware"].items()]+[dict(item=k,value=state[k]) for k in ["python","torch","git"]])
    for name in ("sources","class_distribution","eligible_counts","support_groups"):out[name]=pd.read_csv(SPLIT/(name+".csv"))
    out["Limitations"]=pd.DataFrame({"limitations":read("reports/dataset/preparation/verification.json")["limitations"]+["Five paired seeds give imprecise intervals. Holm family covers comparisons to full on field accuracy.","PlantDoc macro metrics use observed classes only. Healthy predictions on diseased images still count as errors."]})
    h=out.get("History")
    if h is not None:
        out["Validation"]=h[["run","epoch","f1","accuracy"]]
        out["RGAM_UGFA"]=h.filter(regex="run|epoch|gap|mmd|coefficient|uncertainty|rejected|weight|entropy|epistemic")
    if "Metrics" in out:
        metrics=out["Metrics"]
        raw=metrics[metrics["mode"]=="raw"]
        for key in raw.partition.unique():out[key]=raw[raw.partition==key]
        out["Calibration"]=metrics[metrics["mode"].isin(["raw","calibrated"])]
        out["Uncertainty"]=metrics[metrics["mode"]=="mc"]
        out["Comparison"]=raw[(raw.partition=="field_test") & ~raw.run.str.startswith("vary_")]
        out["Ablation"]=out["Comparison"][out["Comparison"].method.isin(["full","source","static","no_rgam","no_ugfa"])]
        out["Sensitivity"]=raw[(raw.partition=="target_validation") & (raw.run.str.startswith("vary_") | (raw.run=="full_42"))]
        out["Efficiency"]=raw[(raw.partition=="field_test") & (raw.run.str.startswith("vary_fraction") | (raw.run=="full_42"))]
        out["Statistics"]=pd.DataFrame(comparisons(out["Comparison"].to_dict("records")))
    if (OUT/"deployment/results.json").exists():
        d=read(OUT/"deployment/results.json")
        out["Benchmark"]=pd.DataFrame([dict(runtime=k,**d[k]) for k in ["cpu","gpu","model","int8"]])
        out["Deployment"]=pd.json_normalize(d)
    return out

def report():
    state=registry()
    data=tables(state)
    dest=OUT/"tables"
    dest.mkdir(exist_ok=True)
    with pd.ExcelWriter(OUT/"research.xlsx",engine="xlsxwriter",engine_kwargs={"options":{"strings_to_urls":False,"strings_to_formulas":False}}) as writer:
        for name,df in data.items():
            df.to_excel(writer,sheet_name=name,index=False,freeze_panes=(1,1))
            df.to_csv(dest/(name+".csv"),index=False)
            df.to_json(dest/(name+".json"),orient="records",double_precision=15)
            df.to_latex(dest/(name+".tex"),index=False,escape=True,float_format="%.5g")
        paths=sorted((OUT/"figures").glob("*.xlsx"))
        pd.DataFrame({"figure_data":[str(p) for p in paths]}).to_excel(writer,sheet_name="Figure_index",index=False)
        for p in paths:
            for i,(key,frame) in enumerate(pd.read_excel(p,sheet_name=None).items()):
                frame.to_excel(writer,sheet_name=f"Fig{p.stem[:2]}_{i}",index=False)
if __name__=="__main__":report()

