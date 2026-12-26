import cv2,numpy as np,torch,pandas as pd
from torch.utils.data import Dataset,DataLoader
from PIL import Image
from experiments.protocol import registry,OUT,SPLIT,save
from evaluation.assess import load_run
from src.metrics.scientific import metrics
from src.data.preprocessing.preprocessing_pipeline import pipeline
from torchvision.transforms import Compose

MODES=["noise","motion","blur","brightness","contrast","jpeg","occlusion","resolution","combined"]
def corrupt(a,kind,s,i):
    rng=np.random.default_rng(42+i)
    if kind=="combined":
        for op in ("noise","blur","brightness","jpeg"):a=corrupt(a,op,s,i)
        return a
    if kind=="noise":x=a+rng.normal(0,10*s,a.shape)
    elif kind=="motion":
        k=4*s+1
        f=np.zeros((k,k));f[k//2]=1/k
        return cv2.filter2D(a,-1,f)
    elif kind=="blur":return cv2.GaussianBlur(a,(0,0),s)
    elif kind=="brightness":x=a*(1-.2*s)
    elif kind=="contrast":x=(a.astype(float)-128)*(1-.25*s)+128
    elif kind=="jpeg":return cv2.imdecode(cv2.imencode(".jpg",a[:,:,::-1],[1,[60,30,10][s-1]])[1],1)[:,:,::-1].copy()
    elif kind=="occlusion":
        x=a.copy();n=32*s;r,c=rng.integers(225-n,size=2);x[r:r+n,c:c+n]=128
    elif kind=="resolution":return cv2.resize(cv2.resize(a,(224>>s,224>>s)),(224,224))
    else:raise ValueError(kind)
    return np.clip(x,0,255).astype("uint8")

class Stress(Dataset):
    def __init__(self):
        self.data=pd.read_csv(SPLIT/"field_test.csv")
        ops=pipeline("field_test").transforms
        self.finish=Compose(ops[3:])
        self.images=[np.asarray(Compose(ops[:3])(p)) for p in self.data.path]
    def __len__(self):return len(self.images)
    def __getitem__(self,i):return self.finish(Image.fromarray(corrupt(self.images[i],self.kind,self.level,i)))

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    state=registry()
    from experiments.protocol import require_frozen
    require_frozen(state)
    dataset=Stress()
    for name in state["runs"]:
        if not name.startswith(("full_","source_")):continue
        net,c=load_run(name,state)
        path=OUT/name/"stress.json"
        from experiments.protocol import read
        clean=read(OUT/name/"metrics.json")["partitions"]["field_test"]["raw"]["accuracy"]
        rows=read(path) if path.exists() else []
        for kind in MODES:
            for level in (1,2,3):
                if any(r["kind"]==kind and r["level"]==level for r in rows):continue
                dataset.kind,dataset.level=kind,level
                p=torch.cat([net(x.cuda()).softmax(1).cpu() for x in DataLoader(dataset,64)]).numpy()
                m=metrics(dataset.data.class_index.values,p)
                rows.append(dict(kind=kind,level=level,relative_drop=1-m["accuracy"]/clean if clean else None,**{k:m[k] for k in ["macro_f1","accuracy","confidence","ece"]}))
                save(path,rows)
if __name__=="__main__":main()
