import io, hashlib, zipfile
from tools.watch_queue import LIVE, REG, OUT, Path, read, save, summary, json, os, time

def verify(r):
    import torch
    result={}
    for kind in ("last","best"):
        path=Path(r["checkpoint"]).with_name(kind+".pt")
        buf=io.BytesIO(read(path))
        with zipfile.ZipFile(buf) as archive:
            if archive.testzip() is not None:raise ValueError("CRC mismatch")
        buf.seek(0)
        data=torch.load(buf,map_location="cpu",weights_only=True)
        if any(data[k]!=r[k] for k in ("hash","manifest_hash")):raise ValueError("Identity mismatch")
        if not data["model"] or not all(torch.isfinite(x).all() for x in data["model"].values()):
            raise ValueError("Invalid model tensors")
        result[kind+"_sha256"]=hashlib.sha256(buf.getbuffer()).hexdigest()
        if kind=="last":
            history=data["history"]
            if [x["epoch"] for x in history]!=list(range(1,r["epoch"]+1)):raise ValueError("Epoch mismatch")
            if not data["scale"] or not data["opts"][0]["state"]:raise ValueError("Missing training state")
            result.update(epoch=len(history),scale=data["scale"]["scale"],rng="rng" in data,
                          scheduler="scheduler" in data,controller=data["model"].get("controller.value"))
            if result["controller"] is not None:result["controller"]=float(result["controller"])
            if r["config"]["method"] in ("full","no_ugfa") and result["controller"] is None:
                raise ValueError("Missing RGAM buffer")
            if "scheduler" in data:
                if data["scheduler"]["next_epoch"]!=len(history) or not data["rng"]["cuda"]:
                    raise ValueError("Incomplete resume data")
            for i,opt in enumerate(data["opts"]):
                if opt:
                    for j,g in enumerate(opt["param_groups"]):result[f"lr_{i}_{j}"]=g["lr"]
        elif data["epoch"]!=r["best"] or (r.get("best_sha256") and result["best_sha256"]!=r["best_sha256"]):
            raise ValueError("Best mismatch")
    result.update(best=r["best"],checked=time.time())
    return result

def main():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    state=json.loads(read(REG))
    d=summary(state)
    ledger=LIVE/"checks.json"
    checks=json.loads(ledger.read_text()) if ledger.exists() else {}
    rows=[]
    for name,r in state["runs"].items():
        if not r["epoch"]:continue
        key=f"{name}/{r['epoch']}"
        if key not in checks:
            checks[key]=verify(r)
            save(ledger,checks)
        for item in json.loads(read(OUT/name/"history.json"))[:r["epoch"]]:
            proof=checks.get(f"{name}/{item['epoch']}",{})
            rows.append(dict(run=name,**item,**{k:v for k,v in proof.items() if k.startswith("lr_")}))
    h=pd.DataFrame(rows)
    temp=LIVE/"progress.tmp.xlsx"
    with pd.ExcelWriter(temp,engine="xlsxwriter",engine_kwargs={"options":{"strings_to_formulas":False}}) as w:
        for group,names in d["groups"].items():
            pd.DataFrame([dict(run=n,**state["runs"][n]) for n in names],columns=["run","status","epoch","best","score","seconds","error","config"]).to_excel(w,sheet_name=group,index=False)
        h.to_excel(w,sheet_name="History",index=False)
        pd.DataFrame.from_dict(checks,orient="index").to_excel(w,sheet_name="Integrity")
        pd.DataFrame([{k:v for k,v in d.items() if k not in ("groups","details")}]).to_excel(w,sheet_name="Timing",index=False)
    os.replace(temp,LIVE/"progress.xlsx")
    if h.empty:return
    name=(d["groups"]["active"] or [rows[-1]["run"]])[0]
    g=h[h.run==name]
    if g.empty:return
    fig,axes=plt.subplots(3,2,figsize=(10,9),layout="constrained")
    fig.suptitle(name+"  |  Completed epochs and source validation")
    for ax,cols in zip(axes.flat,[["accuracy","f1"],["train_ce","train_domain_loss"],["train_mmd2"],["train_coefficient","train_uncertainty"],["train_rejected","train_max_weight"],["seconds","train_seconds"]]):
        for col in cols:
            if col in g and g[col].notna().any():ax.plot(g.epoch,g[col],marker=".",label=col)
        if ax.lines:ax.legend()
        else:ax.set_visible(False)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
    for ext in ("png","pdf"):
        tmp=LIVE/("plot.tmp."+ext)
        fig.savefig(tmp,dpi=180)
        os.replace(tmp,LIVE/(name+"."+ext))
    plt.close(fig)
    # Keep the final reporting stage in sole control after training.
    if d["groups"]["active"] and d["groups"]["pending"]:
        from evaluation.synthesis import tables
        temp=LIVE/"research.tmp.xlsx"
        with pd.ExcelWriter(temp,engine="xlsxwriter",engine_kwargs={"options":{"strings_to_urls":False,"strings_to_formulas":False}}) as w:
            for title,frame in tables(state).items():
                frame.to_excel(w,sheet_name=title,index=False,freeze_panes=(1,1))
            pd.DataFrame.from_dict(checks,orient="index").to_excel(w,sheet_name="Integrity")
            pd.DataFrame([{"run":name,"path":str(LIVE/(name+".pdf"))}]).to_excel(w,sheet_name="Figure_index",index=False)
        os.replace(temp,OUT/"research.xlsx")

if __name__=="__main__":main()

