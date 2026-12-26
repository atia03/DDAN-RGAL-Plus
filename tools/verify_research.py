from pathlib import Path
import numpy as np,pandas as pd,torch
from experiments.protocol import OUT,registry,read,save,sha256,digest,SPLIT,BASE
from src.metrics.scientific import metrics

def verify():
    state=registry()
    checks={}
    for name,r in state["runs"].items():
        dest=OUT/name
        if r["status"]!="trained":
            checks[name]="incomplete"
            continue
        assert r["hash"]==digest(r["config"])
        assert sha256(Path(r["best_path"]))==r["best_sha256"]
        ck=torch.load(r["best_path"],weights_only=True,map_location="cpu")
        history=read(dest/"history.json")
        assert ck["epoch"]==max(history,key=lambda x:x["f1"])["epoch"]==r["best"]
        assert ck["manifest_hash"]==r["manifest_hash"]==digest(state["manifests"])
        assert ck["config"]["seed"]==r["config"]["seed"]
        obj=read(dest/"metrics.json")
        assert obj["checkpoint"]==r["best_sha256"]
        for part,result in obj["partitions"].items():
            data=np.load(dest/(part+".npz"))
            assert np.array_equal(data["y"],pd.read_csv(SPLIT/(part+".csv")).class_index)
            calc=metrics(data["y"],data["p"],data["uncertainty"])
            for key in ["accuracy","macro_f1","ece","aurc","nll","mcc"]:
                assert np.isclose(calc[key],result["raw"][key])
        checks[name]="verified"
    complete=all(v=="verified" for v in checks.values())
    if complete:
        from experiments.protocol import require_frozen
        require_frozen(state)
        assert state["tasks"]["frozen"]==digest(BASE)
        assert list(pd.read_csv(SPLIT/"target_adaptation.csv"))==["sample_id","path"]
        for key in ["source_train","source_validation","source_test","field_test","plantdoc_benchmark","target_validation"]:
            for other in ["source_train","source_validation","source_test","field_test","plantdoc_benchmark","target_validation"]:
                if key<other:assert not set(pd.read_csv(SPLIT/(key+".csv")).group_id)&set(pd.read_csv(SPLIT/(other+".csv")).group_id)
        paths=sorted((OUT/"figures").glob("*.xlsx"))
        assert len(paths)==18
        with pd.ExcelFile(OUT/"research.xlsx") as database:
            for p in paths:
                for i,df in enumerate(pd.read_excel(p,sheet_name=None).values()):
                    copy=database.parse(f"Fig{p.stem[:2]}_{i}")
                    pd.testing.assert_frame_equal(df,copy,check_dtype=False,check_exact=False)
                for ext in [".pdf",".png",".tiff",".svg"]:assert p.with_suffix(ext).stat().st_size>1000
            for path in (OUT/"tables").glob("*.csv"):
                frame=pd.read_csv(path,keep_default_na=False)
                copy=database.parse(path.stem,keep_default_na=False)
                assert len(frame)==len(copy)
                for col in frame.select_dtypes("number"):
                    assert np.allclose(frame[col].astype(float),copy[col].astype(float))
        dep=read(OUT/"deployment/results.json")
        for part in ("source_test","field_test","plantdoc_benchmark"):
            data=np.load(OUT/"full_42"/(part+".npz"))
            for kind in ("model","int8"):
                z=np.load(OUT/"deployment"/f"{part}_{kind}.npy")
                assert np.isclose((z.argmax(1)==data["y"]).mean(),dep[part][kind]["accuracy"])
        from tools.scientific_report import render
        render(state,checks)
    save(OUT/"audit.json",dict(complete=complete,checks=checks,limitations="Automated consistency checks cannot establish unknown acquisition relationships or independently authenticate field labels."))
if __name__=="__main__":verify()
