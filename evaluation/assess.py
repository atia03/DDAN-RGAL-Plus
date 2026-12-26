from pathlib import Path
import numpy as np
import torch,pandas as pd
from scipy.special import softmax
from scipy.spatial.distance import cdist,pdist
from src.models.research import Inference
from src.uncertainty.ugfa import mc
from src.adaptation.gap_controller import mmd2
from training.streams import stream
from src.metrics.scientific import metrics,grouped,calibrate
from experiments.protocol import OUT,BASE,SPLIT,digest,registry,save,seed_all,read,sha256

def load_run(name,state):
    if state["tasks"].get("frozen")!=digest(BASE):raise ValueError("Unfrozen config")
    run=state["runs"][name]
    if run["status"]!="trained" or sha256(Path(run["best_path"]))!=run["best_sha256"]:raise ValueError(name)
    ck=torch.load(run["best_path"],map_location="cpu",weights_only=True)
    if ck["hash"]!=run["hash"] or ck["manifest_hash"]!=run["manifest_hash"] or ck["config"]!=run["config"]:raise ValueError("Wrong checkpoint")
    net=Inference(run["config"],False)
    net.load_state_dict(ck["model"])
    return net.eval().cuda(),run["config"]

@torch.no_grad()
def predict(net,loader,c):
    batches=[]
    for x,y in loader:
        logits,z=net(x.cuda(non_blocking=True),True)
        uncertainty=mc(net.head,z,c)
        batches.append(dict(y=y,z=z,logits=logits,**uncertainty))
    return {k:torch.cat([b[k].cpu() for b in batches]).numpy() for k in batches[0] if k!="weights"}

def discrepancy(a,b):
    rng=np.random.default_rng(42)
    x,y=[torch.tensor(z[rng.permutation(len(z))[:1024]]).cuda() for z in (a["z"],b["z"])]
    result=dict(mmd2=mmd2(x,y).item(),mean_distance=torch.dist(x.mean(0),y.mean(0)).item())
    centers=[]
    for k in range(5):
        pair=[]
        for d in (a,b):
            z=d["z"][d["y"]==k]
            center=z.mean(0)
            pair.append(center)
        centers.append(pair)
    centers=np.array(centers)
    result["class_distances"]=np.linalg.norm(centers[:,0]-centers[:,1],axis=1).tolist()
    for j,d in enumerate((a,b)):
        result[f"inter_{j}"]=float(pdist(centers[:,j]).mean())
        result[f"intra_{j}"]=float(np.linalg.norm(d["z"]-centers[d["y"],j],axis=1).mean())
    return result

def biases(frame,y,p):
    out=[]
    for key in ("dataset","crop"):
        for label,sub in frame.groupby(key):
            idx=sub.index
            m=metrics(y[idx],p[idx])
            out.append(dict(factor=key,value=label,n=len(idx),support=np.bincount(y[idx],minlength=5).tolist(),accuracy=m["accuracy"],macro_f1=m["macro_f1"],binary_accuracy=float(((p[idx,4]>=.5)==(y[idx]==4)).mean()) if len(np.unique(y[idx]==4))>1 else None))
        # Leave one detected group out. Descriptive diagnostic only.
        hits=[]
        table=pd.crosstab(frame[key],frame.class_index).reindex(columns=range(5),fill_value=0)
        group=pd.crosstab([frame[key],frame.group_id],frame.class_index).reindex(columns=range(5),fill_value=0)
        for (level,g),counts in group.iterrows():
            train=table.loc[level]-counts
            if train.sum():hits.extend([1]*int(counts[train.idxmax()])+[0]*int(counts.sum()-counts[train.idxmax()]))
        if hits:out.append(dict(factor=key,value="leave_group_out_identity_only",n=len(hits),accuracy=float(np.mean(hits))))
    return out

def assess(name,state):
    dest=OUT/name
    result=dest/"metrics.json"
    run=state["runs"][name]
    if result.exists() and read(result)["checkpoint"]==run["best_sha256"]:return
    net,c=load_run(name,state)
    seed_all(c["seed"])
    cache={}
    report=dict(checkpoint=run["best_sha256"],partitions={})
    parts=["source_validation","target_validation"]
    if not name.startswith("vary_") or name.startswith("vary_fraction"):parts+=["source_test","field_test","plantdoc_benchmark"]
    for part in parts:
        frame=pd.read_csv(SPLIT/(part+".csv"))
        data=predict(net,stream(part,64,c,0),c)
        y=data["y"]
        if not np.array_equal(frame.class_index,y):raise ValueError("Order drift")
        if part=="source_validation":report["temperature"]=calibrate(data["logits"],y)
        p=softmax(data["logits"],axis=1)
        data["p"]=p
        np.savez_compressed(dest/(part+".npz"),**data)
        cache[part]=data
        summary=dict(raw=metrics(y,p,data["uncertainty"]),calibrated=metrics(y,softmax(data["logits"]/report["temperature"],axis=1),data["uncertainty"]),mc=metrics(y,data["mean"],data["uncertainty"]),group=grouped(y,p,frame.group_id))
        if part=="field_test":summary["bias"]=biases(frame,y,p)
        report["partitions"][part]=summary
    if "field_test" in cache:
        report["gap_pp"]=100*(report["partitions"]["source_test"]["raw"]["accuracy"]-report["partitions"]["field_test"]["raw"]["accuracy"])
        report["features"]=discrepancy(cache["source_test"],cache["field_test"])
    save(result,report)

if __name__=="__main__":
    torch.set_num_threads(3)
    state=registry()
    from experiments.protocol import require_frozen
    require_frozen(state)
    for name in state["runs"]:
        print("evaluation",name,flush=True)
        assess(name,state)
