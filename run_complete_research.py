import argparse,sys,subprocess,time,traceback
from pathlib import Path

def main():
    from filelock import FileLock
    from experiments.protocol import registry,save,OUT,PROGRESS,read,hashes,digest,BASE
    from training.engine import queue,budget
    import torch
    modes="full resume verify smoke profile train baselines ablations sensitivity efficiency evaluate robustness deployment figures report audit".split()
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=modes,nargs="?",default="resume")
    mode=parser.parse_args().mode
    with FileLock(str(OUT/"experiment.lock"),timeout=0):
        state=registry()
        def mark(key,value=True):
            state["tasks"][key]=value
            state["updated"]=time.time()
            save(PROGRESS,state)
        torch.set_num_threads(2)
        full=mode in ("full","resume")
        if mode in ("verify","smoke") or not state["tasks"].get("core"):
            subprocess.run([sys.executable,"-s","-m","pytest","tests/test_research.py","-q",f"--basetemp=artifacts/pytest_research_{time.time_ns()}","--junitxml=reports/core.xml"],check=True)
            mark("core")
        if mode in ("verify","smoke"):return
        batch=budget("full")
        mark("profile",batch)
        if mode=="profile":return
        names=list(state["runs"])
        if full or mode=="train":
            queue(state,["full_42"])
            if hashes()!=state["manifests"]:raise ValueError("Manifest drift")
            mark("frozen",digest(BASE))
            if mode=="train":return
        if mode in ("baselines","ablations","sensitivity","efficiency"):
            keys={"baselines":("source_","resnet_","hybrid_","dino_","static_"),"ablations":("source_","static_","no_","full_"),"sensitivity":("vary_",),"efficiency":("vary_fraction","full_42")}
            queue(state,[n for n in names if n.startswith(keys[mode])])
            return
        if full:queue(state,names)
        if not state["tasks"].get("frozen") or any(r["status"]!="trained" for r in state["runs"].values()):raise RuntimeError("Evaluation requires frozen, trained registry")
        for stage,script in [("evaluate","evaluation.assess"),("robustness","evaluation.stress"),("deployment","deployment.export_cpu"),("figures","visualization.exhibits"),("report","evaluation.synthesis"),("audit","tools.verify_research")]:
            if (full and not state["tasks"].get(stage)) or stage==mode:
                subprocess.run([sys.executable,"-s","-u","-m",script],check=True)
                mark(stage)
if __name__=="__main__":
    try:main()
    except Exception:
        Path("logs/research_error.txt").write_text(traceback.format_exc())
        raise

