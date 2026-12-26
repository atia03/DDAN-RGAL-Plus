import gc,time,os,traceback,random,zipfile
import numpy as np
import torch,pandas as pd
from sklearn.metrics import f1_score
from experiments.protocol import OUT,PROGRESS,SPLIT,read,save,seed_all,digest,sha256,Path
from training.streams import stream,cycle_batches
from src.models.research import ResearchModel,counts
from src.optimization.schedule import setup,schedule
from src.losses.alignment import optimize

def checkpoint(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    with zipfile.ZipFile(tmp) as archive:
        if archive.testzip() is not None:raise IOError("Checkpoint CRC failure")
    os.replace(tmp,path)

def capture_rng(loaders):
    algo,keys,pos,gauss,cached=np.random.get_state()
    return dict(python=random.getstate(),numpy=(algo,keys.tolist(),pos,gauss,cached),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                loaders=[loader.generator.get_state() if loader is not None else None for loader in loaders])

def restore_rng(rng,loaders):
    random.setstate(rng["python"])
    np.random.set_state(tuple(rng["numpy"]))
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"]:torch.cuda.set_rng_state_all(rng["cuda"])
    for loader,value in zip(loaders,rng["loaders"]):
        if value is not None:loader.generator.set_state(value)

@torch.no_grad()
def validate(net,loader):
    net.eval()
    labels,preds=[],[]
    for x,y in loader:
        logits=net(x.cuda(non_blocking=True))
        if not logits.isfinite().all():raise FloatingPointError("Validation logits")
        labels.extend(y.tolist())
        preds.extend(logits.argmax(1).tolist())
    return dict(f1=float(f1_score(labels,preds,average="macro",zero_division=0)),accuracy=sum(p==y for p,y in zip(preds,labels))/len(labels))

def budget(method):
    from tools.pilot import profile
    key=method if method in ("hybrid","resnet","dino") else "full"
    path=OUT/f"profile_{key}.json"
    rows=read(path) if path.exists() else []
    if [r["batch"] for r in rows]!=[8,16,32,64]:return profile(key)
    return max(r["batch"] for r in rows if r["stable"])

def train(name,state,batch=None):
    from torch.utils.tensorboard import SummaryWriter
    run=state["runs"][name]
    c=run["config"]
    if run["status"]=="trained":return
    seed=c["seed"]
    b=batch or budget(c["method"])
    seed_all(seed)
    last=Path(run["checkpoint"])
    best=last.with_name("best.pt")
    folder=OUT/name
    folder.mkdir(exist_ok=True)
    save(folder/"config.json",c)
    net=ResearchModel(c).cuda().train()
    opts=setup(net)
    scaler=torch.amp.GradScaler("cuda",init_scale=1024)
    history=[]
    rng=None
    if last.exists():
        old=torch.load(last,map_location="cpu",weights_only=True)
        if old["hash"]!=run["hash"] or old["manifest_hash"]!=run["manifest_hash"]:raise ValueError("Checkpoint identity")
        net.load_state_dict(old["model"])
        for o,s in zip(opts,old["opts"]):
            if o:o.load_state_dict(s)
        scaler.load_state_dict(old["scale"])
        history=old["history"]
        if len(history)<run["epoch"]:raise RuntimeError("Checkpoint behind registry")
        if old.get("scheduler",{}).get("next_epoch",len(history))!=len(history):
            raise RuntimeError("Scheduler position mismatch")
        rng=old.get("rng")
        if "scheduler" in old:
            if rng is None or not rng.get("cuda"):raise RuntimeError("Missing checkpoint RNG state")
            rates=[[g["lr"] for g in o.param_groups] if o else [] for o in opts]
            if rates!=old["scheduler"]["rates"]:raise RuntimeError("Restored learning rates differ")
            if scaler.state_dict()!=old["scale"]:raise RuntimeError("Scaler restore mismatch")
            if net.controller is not None and not torch.equal(net.controller.value.cpu(),old["model"]["controller.value"]):
                raise RuntimeError("Controller restore mismatch")
            for opt,saved in zip(opts,old["opts"]):
                if opt and (not saved or not saved["state"] or len(opt.state)!=len(saved["state"])):
                    raise RuntimeError("Incomplete optimizer restore")
        del old
    elif run["epoch"]:
        raise FileNotFoundError("Missing checkpoint for completed epochs")
    run.setdefault("start",time.time())
    run.update(status="running",batch=b,train_parameters=counts(net),inference_parameters=counts(net.inference),error=None)
    save(PROGRESS,state)
    accumulation=max(1,c["effective_batch"]//b)
    source=stream("source_train",b,c)
    target=stream("target_adaptation",b,c) if net.domain else None
    val=stream("source_validation",64,c,0)
    weights=torch.tensor(pd.read_csv(SPLIT/"class_weights.csv").weight.values,device="cuda",dtype=torch.float) if c["weighted"] else None
    top=max((r["f1"] for r in history),default=-1)
    best_epoch=next((r["epoch"] for r in history if r["f1"]==top),0)
    loaders=(source,target,val)
    if rng:restore_rng(rng,loaders)
    if history and run["epoch"]<len(history):
        save(folder/"history.json",history)
        pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
        run.update(epoch=len(history),best=best_epoch,score=top,seconds=sum(r["seconds"] for r in history))
        save(PROGRESS,state)
    with SummaryWriter(str(Path("logs/tensorboard")/name)) as writer:
        for epoch in range(len(history),c["epochs"]):
            if epoch-best_epoch>=c["patience"]:break
            start=time.perf_counter()
            seed_all(seed+epoch)
            source.generator.manual_seed(seed+epoch)
            if target:target.generator.manual_seed(seed+epoch+100000)
            cycle=cycle_batches(target) if target else None
            net.train()
            torch.cuda.reset_peak_memory_stats()
            sums={}
            for i,(x,y) in enumerate(source):
                phase=i%accumulation
                span=min(accumulation,len(source)-i+phase)
                schedule(opts,c,epoch+i/len(source))
                t=next(cycle).cuda(non_blocking=True) if cycle else None
                info=optimize(net,x.cuda(non_blocking=True),y.cuda(non_blocking=True),t,opts,scaler,span,phase+1==span,weights)
                for k,v in info.items():sums[k]=sums.get(k,0)+v.detach()*len(y)
                if i%50==0:
                    run.update(step=i+1,steps=len(source),heartbeat=time.time())
                    save(PROGRESS,state)
            train_seconds=time.perf_counter()-start
            row={"train_"+k:v.item()/len(source.dataset) for k,v in sums.items()}
            row.update(validate(net,val))
            row.update(epoch=epoch+1,lr=opts[0].param_groups[0]["lr"],train_seconds=train_seconds,seconds=time.perf_counter()-start,allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
            if not all(torch.isfinite(torch.tensor(v)) for v in row.values()):raise FloatingPointError(name)
            history.append(row)
            if row["f1"]>top:
                best_epoch=epoch+1
                top=row["f1"]
                checkpoint(best,dict(epoch=best_epoch,model=net.inference.state_dict(),config=c,manifest_hash=run["manifest_hash"],hash=run["hash"]))
            checkpoint(last,dict(model=net.state_dict(),hash=run["hash"],manifest_hash=run["manifest_hash"],opts=[o.state_dict() if o else None for o in opts],scale=scaler.state_dict(),history=history,
                                 rng=capture_rng(loaders),scheduler=dict(next_epoch=epoch+1,steps=len(source),
                                 rates=[[g["lr"] for g in o.param_groups] if o else [] for o in opts])))
            for k,v in row.items():writer.add_scalar(k,v,epoch+1)
            writer.flush()
            save(folder/"history.json",history)
            pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
            run.update(epoch=epoch+1,best=best_epoch,score=top,seconds=sum(r["seconds"] for r in history),step=len(source))
            state["upper_budget_hours_at_pilot_rate"]=sum(max(r["config"]["epochs"]-r["epoch"],0) for r in state["runs"].values() if r["status"]!="trained")*run["seconds"]/len(history)/3600
            save(PROGRESS,state)
            print(name,row,flush=True)
    run.update(status="trained",end=time.time(),best_path=str(best),best_sha256=sha256(best))
    save(PROGRESS,state)

def queue(state,names):
    torch.set_num_threads(2)
    for name in names:
        if state["runs"][name]["status"]=="trained":continue
        try:
            gc.collect()
            torch.cuda.empty_cache()
            try:train(name,state)
            except torch.cuda.OutOfMemoryError:
                b=state["runs"][name].get("batch",64)
                if b<=8:raise
            else:continue
            gc.collect()
            torch.cuda.empty_cache()
            train(name,state,b//2)
        except Exception:
            state["runs"][name].update(status="failed",error=traceback.format_exc())
            save(PROGRESS,state)
            raise
