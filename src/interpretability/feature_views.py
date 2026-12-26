import numpy as np,pandas as pd,torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from experiments.protocol import OUT,SPLIT
from evaluation.assess import load_run
from src.data.preprocessing.preprocessing_pipeline import pipeline

def embeddings():
    import umap
    rows=[]
    for method in ["source","full"]:
        sets=[np.load(OUT/(method+"_42")/(key+".npz")) for key in ["source_test","field_test"]]
        rng=np.random.default_rng(42)
        ids=[rng.permutation(len(d["y"]))[:500] for d in sets]
        z=np.concatenate([d["z"][i] for d,i in zip(sets,ids)])
        y=np.concatenate([d["y"][i] for d,i in zip(sets,ids)])
        for key,reducer in [("PCA",PCA(2,random_state=42)),("t-SNE",TSNE(random_state=42)),("UMAP",umap.UMAP(random_state=42,n_jobs=1))]:
            points=reducer.fit_transform(z)
            rows.append(pd.DataFrame(dict(method=method,reducer=key,x=points[:,0],y=points[:,1],label=y,domain=np.repeat(["source","field"],500),row=np.concatenate(ids))))
    return pd.concat(rows,ignore_index=True)

def explanations(state):
    from pytorch_grad_cam import GradCAM,GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    net,c=load_run("full_42",state)
    d=np.load(OUT/"full_42/field_test.npz")
    paths=pd.read_csv(SPLIT/"field_test.csv").path
    hit=d["p"].argmax(1)==d["y"]
    u=d["uncertainty"]
    samples=[("lowest",u.argmin()),("highest",u.argmax())]
    for label,mask in [("correct",hit),("incorrect",~hit)]:
        if mask.any():samples.append((label,np.flatnonzero(mask)[0]))
    for label,i in samples:
        x=pipeline("field_test")(paths[i]).unsqueeze(0).cuda()
        rgb=(x[0].permute(1,2,0).cpu().numpy()*[.229,.224,.225]+[.485,.456,.406]).clip(0,1).astype("float32")
        for cls in (GradCAM,GradCAMPlusPlus):
            with cls(model=net,target_layers=[net.body[-1]]) as cam:
                pred=int(d["p"][i].argmax())
                mask=cam(input_tensor=x,targets=[ClassifierOutputTarget(pred)])[0]
                yield dict(selection=label,row=int(i),path=paths[i],method=cls.__name__,prediction=pred,truth=int(d["y"][i]),uncertainty=float(u[i])),mask,show_cam_on_image(rgb,mask,use_rgb=True)
