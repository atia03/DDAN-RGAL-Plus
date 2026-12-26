import numpy as np
import torch
from experiments.protocol import CONFIG
from src.metrics.scientific import metrics,calibrate,grouped
from src.metrics.paired import comparisons
from evaluation.stress import corrupt,MODES
from src.models.research import Inference
from deployment.export_cpu import export
from training.streams import stream

def test_metrics():
    y=np.arange(4)
    p=np.eye(5)[y]
    result=metrics(y,p)
    assert result["accuracy"]==1 and result["ece"]==0 and result["per_class"][4]["recall"] is None
    assert grouped(y,p,np.arange(4))["image_accuracy_cluster_ci"]==[1,1]
    assert calibrate(p,y)>0

def test_stats():
    result=comparisons([dict(seed=i,method=m,accuracy=.6+i/(100 if m=="full" else 200)) for m in ["full","source"] for i in range(5)])
    assert result[1]["paired_difference"]>0 and result[1]["holm"]<=1

def test_corruption():
    from PIL import Image
    c=dict(CONFIG,method="full",seed=42)
    a=np.asarray(Image.open(stream("source_validation",1,c,0).dataset.paths[0]).convert("RGB").resize((224,224)))
    for k in MODES:assert np.array_equal(corrupt(a,k,2,1),corrupt(a,k,2,1))

def test_onnx():
    from pathlib import Path
    torch.set_num_threads(2)
    ck=torch.load("checkpoints/full_42/best.pt",map_location="cpu",weights_only=True)
    c=ck["config"]
    net=Inference(c,False)
    net.load_state_dict(ck["model"])
    sessions,errors=export(net,c,Path("artifacts/validation_export"))
    x=next(iter(stream("source_validation",1,c,0)))[0]
    for s in sessions.values():
        z=s.run(None,{"images":x.numpy()})[0]
        assert z.shape==(1,5) and np.isfinite(z).all()
    print("validation smoke only",ck["epoch"],errors)
