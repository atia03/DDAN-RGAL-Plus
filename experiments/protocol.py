import json,hashlib,os,subprocess,sys,time,random
from pathlib import Path
import yaml,torch,numpy as np
from src.utils.file_management.checksum_utils import sha256

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
SPLIT=Path("datasets/splits/fixed42")
OUT=Path("outputs/research")
OUT.mkdir(exist_ok=True,parents=True)
PROGRESS=Path("reports/project_progress.json")
BASE=yaml.safe_load(Path("configs/research.yaml").read_text())
CONFIG={k:v for k,v in BASE.items() if k not in ("grid","seeds")}
PARTS=["source_train","source_validation","target_adaptation","target_validation","source_test","field_test","plantdoc_benchmark","class_weights"]
def hashes():return {p:sha256(SPLIT/(p+".csv")) for p in PARTS}
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def require_frozen(state):
    if state["tasks"].get("frozen")!=digest(BASE) or state["protocol"]!=digest(BASE):
        raise RuntimeError("Protocol not frozen")
    expected=dict(plan())
    if list(expected)!=list(state["runs"]):raise RuntimeError("Experiment order or membership changed")
    for name,r in state["runs"].items():
        if r["status"]!="trained" or r["hash"]!=digest(expected[name]) or digest(r["config"])!=r["hash"]:
            raise RuntimeError("Unfinished or modified run "+name)
def save(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".new")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str),encoding="utf8")
    os.replace(tmp,path)
def read(path):return json.loads(Path(path).read_text(encoding="utf8"))
def seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark=False
def plan():
    for method in ["full","resnet","source","dino","hybrid","static","no_rgam","no_ugfa"]:
        for seed in BASE["seeds"]:
            yield f"{method}_{seed}",dict(CONFIG,method=method,seed=seed)
    for key,values in BASE["grid"].items():
        for v in values:
            yield f"vary_{key}_{v}",dict(CONFIG,method="full",seed=42,**{key:v})
def registry():
    if PROGRESS.exists():
        state=read(PROGRESS)
        if state["manifests"]!=hashes() or state["protocol"]!=digest(BASE):raise RuntimeError("Data or protocol changed")
        return state
    git=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True)
    state=dict(protocol=digest(BASE),manifests=hashes(),weights=read("artifacts/pretrained/sources.json"),hardware=read("artifacts/environment/hardware/hardware_information.json"),python=sys.version,torch=torch.__version__,git=git.stdout.strip() or None,aliases={"augmented DANN":"static","static DDAN-RGAL":"static","source-only":"source"},tasks={},runs={})
    for name,c in plan():
        state["runs"][name]=dict(config=c,hash=digest(c),manifest_hash=digest(state["manifests"]),status="pending",epoch=0,checkpoint=f"checkpoints/{name}/last.pt",results=f"outputs/research/{name}")
    save(PROGRESS,state)
    return state
