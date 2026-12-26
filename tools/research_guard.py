"""Read-only observer of trainer state. Never launches or signals a trainer."""
from collections import deque
from tools.watch_queue import LIVE, ROOT, REG, OUT, read, save, locked, FileLock
from pathlib import Path
import hashlib, json, re, shutil, subprocess, time, traceback, zipfile, os

def digest(data):
    return hashlib.sha256(data).hexdigest()

def inventory():
    paths=[Path("run_complete_research.py"),Path("configs/research.yaml")]
    for root in ("src","training","experiments","evaluation","deployment","visualization","tools"):
        paths.extend(Path(root).rglob("*.py"))
    return {p.as_posix():digest(read(p)) for p in sorted(paths)}

def snapshot(state):
    path=LIVE/"source_baseline.json"
    if not path.exists():
        files=inventory()
        tmp=LIVE/"source.tmp"
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as archive:
            for file,h in files.items():
                data=read(Path(file))
                if digest(data)!=h:raise ValueError(file)
                archive.writestr(file,data)
        os.replace(tmp,LIVE/"source.zip")
        save(path,dict(time=time.time(),files=files,archive_sha256=digest(read(LIVE/"source.zip")),
             protocol=state["protocol"],queue={n:r["hash"] for n,r in state["runs"].items()},
             note="On-disk snapshot during training. The in-memory trainer predates the restart-state patch."))
    return json.loads(read(path))

def drift(base,state):
    current=inventory()
    return dict(changed_files=[k for k,v in base["files"].items() if current.get(k)!=v],
        protocol_changed=state["protocol"]!=base["protocol"],
        queue_changed=list(base["queue"])!=list(state["runs"]),
        config_mismatch=[n for n,r in state["runs"].items() if
        base["queue"].get(n)!=r["hash"] or digest(json.dumps(r["config"],sort_keys=True).encode())!=r["hash"]])

def gpu(text):
    def number(label):
        m=re.search(r"^\s*"+label+r"\s*:\s*(\d+)",text,re.M)
        return int(m[1]) if m else None
    d=dict(temp_C=number("GPU Current Temp"),slowdown_C=number("GPU Slowdown Temp"))
    for kind in ("HW","SW"):
        label=kind+" Thermal Slowdown"
        m=re.search(label+r"\s*:\s*(Not Active|Active)",text)
        d[kind]=m[1]=="Active" if m else None
        d[kind+"_us"]=number(label)
    return d

def thermal(samples):
    last=samples[-1]
    recent=[v for v in samples if last["time"]-v["time"]<=300]
    temps=[v["temp_C"] for v in recent if v.get("temp_C") is not None]
    d=dict(samples=len(temps),span_s=last["time"]-recent[0]["time"],
           mean_C=sum(temps)/len(temps) if temps else None,peak_C=max(temps,default=None))
    for k in ("HW","SW"):
        d[k+"_active_samples"]=sum(v.get(k) is True for v in recent)
        values=[v[k+"_us"] for v in recent if v.get(k+"_us") is not None]
        d[k+"_delta_us"]=sum(b-a for a,b in zip(values,values[1:]) if b>=a) if len(values)>1 else None
    d["sustained_at_slowdown"]=None
    if d["span_s"]>=270 and len(temps)==len(recent) and len(temps)>=20 and last.get("slowdown_C"):
        d["sustained_at_slowdown"]=min(temps)>=last["slowdown_C"]
    return d

def progress(state,busy,checks):
    groups={k:[] for k in ("completed","active","pending","failed","interrupted")}
    arch={}
    stops={}
    missing={}
    for name,r in state["runs"].items():
        c=r["config"]
        status={"trained":"completed","running":"active" if busy else "interrupted"}.get(r["status"],r["status"])
        groups[status].append(name)
        e=r["epoch"]
        a={"resnet":"ResNet50","dino":"DINOv2 ViT-S14","hybrid":"EfficientNet-B0 plus Transformer"}.get(c["method"],"EfficientNet-B0")
        row=arch.setdefault(a,dict(runs=0,epochs=0,seconds=0,budget=0))
        row["runs"]+=1
        row["epochs"]+=e
        row["seconds"]+=r.get("seconds",0)
        if status!="completed":row["budget"]+=c["epochs"]-e
        if e:
            gap=e-r["best"]
            reason="in progress" if status=="active" else status
            if status=="completed":
                reason="epoch limit" if e>=c["epochs"] else ("patience" if gap>=c["patience"] else "unexplained")
            stops[name]=dict(epoch=e,best=r["best"],without_improvement=gap,patience=c["patience"],reason=reason)
            gaps=[i for i in range(1,e+1) if f"{name}/{i}" not in checks]
            if gaps:missing[name]=gaps
    for row in arch.values():
        avg=row["seconds"]/row["epochs"] if row["epochs"] else None
        row.update(mean_s=avg,remaining_hours=avg*row["budget"]/3600 if avg else None)
    return dict(groups=groups,training=arch,early_stopping=stops,unchecked_epochs=missing,
        downstream={k:bool(state["tasks"].get(k)) for k in ("evaluate","robustness","deployment","figures","report","audit")},
        evaluation_only_training_epochs=0,downstream_remaining_hours=None)

def main():
    with FileLock(str(LIVE/"guard.lock"),timeout=0):
        base=snapshot(json.loads(read(REG)))
        samples=deque(maxlen=40)
        log=LIVE/"thermal_storage.jsonl"
        start=json.loads(log.open().readline())["checkpoint_bytes"] if log.exists() and log.stat().st_size else None
        prev=None
        while True:
            try:
                state=json.loads(read(REG))
                checks=json.loads(read(LIVE/"checks.json"))
                info=progress(state,locked(),checks)
                total=sum(p.stat().st_size for p in Path("checkpoints").rglob("*.pt") if p.is_file())
                if start is None:start=total
                item=dict(time=time.time(),checkpoint_bytes=total,growth_bytes=total-start,free_bytes=shutil.disk_usage(ROOT).free)
                try:
                    item.update(gpu(subprocess.check_output(["nvidia-smi","-i","0","-q","-d","PERFORMANCE,TEMPERATURE"],
                        timeout=7,text=True,creationflags=0x08000000)))
                except Exception as exc:item["error"]=str(exc)
                samples.append(item)
                with log.open("a") as f:f.write(json.dumps(item)+"\n")
                key=(info["groups"],info["early_stopping"],info["downstream"])
                if key!=prev:
                    identity=drift(base,state)
                    with (LIVE/"transitions.jsonl").open("a") as f:
                        f.write(json.dumps(dict(time=item["time"],**info,identity=identity))+"\n")
                    prev=key
                save(LIVE/"guard.json",dict(**info,identity=identity,current=item,rolling_5min=thermal(samples)))
                if state["tasks"].get("audit"):return
            except Exception:traceback.print_exc()
            time.sleep(12)

if __name__=="__main__":main()

