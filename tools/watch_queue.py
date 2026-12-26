"""CPU-only queue observer. No imports of model or dataset code."""
import os, sys, time, json, subprocess, shutil, traceback
from pathlib import Path
import psutil
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = Path("outputs/research")
LIVE = OUT / "live"
LIVE.mkdir(exist_ok=True, parents=True)
REG = Path("reports/project_progress.json")

def read(path):
    # Allow the trainer to atomically replace a file during observation on Windows.
    if os.name == "nt":
        import _winapi, msvcrt
        handle = _winapi.CreateFile(str(path), 0x80000000, 7, 0, 3, 128, 0)
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        with os.fdopen(fd, "rb") as f:
            return f.read()
    return path.read_bytes()

def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(temp, path)

def sample():
    mem = psutil.virtual_memory()
    d = dict(timestamp=time.time(), cpu_pct=psutil.cpu_percent(.5),
             ram_pct=mem.percent, ram_used_GiB=mem.used/2**30, ram_total_GiB=mem.total/2**30,
             free_GiB=shutil.disk_usage(ROOT).free/2**30)
    try:
        values = subprocess.check_output(["nvidia-smi","-i","0",
            "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"], text=True, timeout=8, creationflags=0x08000000)
        d.update(zip(["gpu_pct","gpu_C","vram_MiB","vram_total_MiB"],map(int,values.split(","))))
    except Exception as exc:
        d["gpu_error"]=str(exc)
    return d

def summary(state):
    groups = {k:[] for k in ("completed","active","failed","pending")}
    elapsed = epochs = remaining = 0
    details = {}
    for name,r in state["runs"].items():
        group = {"trained":"completed","running":"active","failed":"failed","pending":"pending"}[r["status"]]
        groups[group].append(name)
        elapsed += r.get("seconds",0)
        epochs += r["epoch"]
        if group != "completed":
            remaining += max(0,r["config"]["epochs"]-r["epoch"])
        if group=="active":
            details[name]={k:r.get(k) for k in ("epoch","step","steps","best","score","heartbeat","start")}
    avg=elapsed/epochs if epochs else None
    return dict(groups=groups,details=details,completed_epoch_seconds=elapsed,epochs=epochs,
                mean_seconds=avg,remaining_epoch_budget=remaining,
                estimated_budget_hours=avg*remaining/3600 if avg else None)

def locked():
    try:
        with FileLock(str(OUT/"experiment.lock"),timeout=0):
            return False
    except Timeout:
        return True

def main():
    with FileLock(str(LIVE/"observer.lock"),timeout=0):
        idle=0
        job=None
        refreshed=None
        while True:
            try:
                state=json.loads(read(REG))
                d=summary(state)
                busy=locked()
                d.update(resources=sample(),trainer_lock=busy)
                with (LIVE/"resources.jsonl").open("a") as f:
                    f.write(json.dumps(d["resources"])+"\n")
                save(LIVE/"status.json",d)
                key=(d["epochs"],len(d["groups"]["completed"]),len(d["groups"]["failed"]))
                if job is not None and job.poll() is not None:
                    if job.returncode: refreshed=None
                    job=None
                if job is None and key!=refreshed:
                    with (LIVE/"refresh.log").open("a") as log:
                        job=subprocess.Popen([sys.executable,"-s","-m","tools.live_report"],
                            env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),
                            stdout=log,stderr=log,creationflags=0x08000000)
                    refreshed=key
                if state["tasks"].get("audit") and not busy and job is None:return
                idle=0 if busy else idle+1
                if idle>=3 and not d["groups"]["failed"] and not state["tasks"].get("audit"):
                    # Only resume after lock release, never on slow epochs or missing heartbeats.
                    marker=LIVE/"last_attempt.json"
                    prior=json.loads(marker.read_text()) if marker.exists() else {}
                    token=[*key,sorted(state["tasks"])]
                    if prior.get("token")!=token and not locked():
                        save(marker,dict(token=token,time=time.time()))
                        with (LIVE/"recovery.log").open("a") as log:
                            subprocess.Popen([sys.executable,"-s","-u","run_complete_research.py","resume"],
                                stdout=log,stderr=log,creationflags=0x08000000)
                        idle=0
            except Exception:
                traceback.print_exc()
            time.sleep(30)

if __name__=="__main__":main()

