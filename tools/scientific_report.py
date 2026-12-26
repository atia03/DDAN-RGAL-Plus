"""Build a final verification record only after the numerical audit."""
from tools.research_guard import LIVE, OUT, progress, drift, read, digest
import json, os
from pathlib import Path

def render(state,checks):
    from experiments.protocol import require_frozen,sha256,save
    from tools.live_report import verify
    require_frozen(state)
    if set(checks)!=set(state["runs"]) or set(checks.values())!={"verified"}:
        raise ValueError("Missing numerical checks")
    baseline=json.loads(read(LIVE/"source_baseline.json"))
    if digest(read(LIVE/"source.zip"))!=baseline["archive_sha256"]:raise ValueError("Source archive changed")
    ledger=json.loads(read(LIVE/"checks.json"))
    verified={}
    for name,r in state["runs"].items():
        proof=verify(r)
        key=f"{name}/{r['epoch']}"
        if key in ledger and ledger[key]["last_sha256"]!=proof["last_sha256"]:
            raise ValueError("Last checkpoint changed: "+name)
        ledger[key]=proof
        verified[name]=proof
    info=progress(state,False,ledger)
    identity=drift(baseline,state)
    evidence={}
    for folder in ("tables","figures","deployment"):
        for p in (OUT/folder).glob("*"):
            if p.is_file():evidence[str(p)]=sha256(p)
    evidence["research.xlsx"]=sha256(OUT/"research.xlsx")
    for name in checks:
        for p in (OUT/name).glob("*"):
            if p.is_file() and p.suffix in (".json",".npz",".csv"):evidence[str(p)]=sha256(p)
    gaps=info["unchecked_epochs"]
    stops=info["early_stopping"]
    flags=[n for n,s in stops.items() if s["reason"]=="unexplained"]
    save(OUT/"verification_evidence.json",dict(protocol=state["protocol"],manifests=state["manifests"],
         source=identity,stopping=stops,unexplained=flags,training=info["training"],unchecked_epochs=gaps,
         final_checkpoints=verified,artifacts=evidence))
    lines=["# DDAN-RGAL+ scientific verification","",
        f"Numerical checks passed for {len(verified)} trained configurations. The audit compared stored labels and raw predictions, recomputed classification and calibration metrics, checked split groups, matched figure and table data to the workbook, and checked exported-model accuracy.",
        "",f"Completed epochs totaled {sum(r['epoch'] for r in state['runs'].values())}. Measured epoch time including validation totaled {sum(r['seconds'] for r in state['runs'].values())/3600:.3f} hours.",
        f"Patience ended {sum(v['reason']=='patience' for v in stops.values())} runs before their epoch limit. Unexplained stops were {flags}.",
        "",f"Checkpoint monitoring missed {sum(map(len,gaps.values()))} historical epochs. {sum(p['rng'] for p in verified.values())} final checkpoints contain explicit RNG snapshots. Persistent data-loader worker state was not archived.",
        "",baseline["note"],f"Source and configuration drift checks returned {identity}.",
        "","See verification_evidence.json for SHA-256 hashes, checkpoint coverage, and per-run stopping records. These checks cannot establish acquisition independence, authenticate field labels, or establish clinical or agricultural utility."]
    for name in ("Comparison","Statistics","Ablation","Sensitivity","Efficiency","Calibration","Benchmark","Deployment","Limitations"):
        path=OUT/"tables"/(name+".csv")
        if not path.exists():raise ValueError("Missing table "+name)
        lines.extend(["","## "+name,"","~~~csv",path.read_text(encoding="utf8").strip(),"~~~"])
    tmp=OUT/"verification.tmp"
    tmp.write_text("\n".join(lines),encoding="utf8")
    os.replace(tmp,OUT/"SCIENTIFIC_VERIFICATION.md")

