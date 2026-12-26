import torch
from src.data.loaders.domain_dataloader import loader
from experiments.protocol import SPLIT

class CachedResize:
    def __init__(self,transform):
        from torchvision.transforms import Compose
        self.decode=Compose(transform.transforms[:3])
        self.augment=Compose(transform.transforms[3:])
        self.cache={}
    def __call__(self,path):
        if path not in self.cache:self.cache[path]=self.decode(path)
        return self.augment(self.cache[path])

def stream(part,b,c,workers=None):
    ds=loader(part,workers=0,batch_size=b).dataset
    if part=="target_adaptation":ds.transform=CachedResize(ds.transform)
    train=part in ("source_train","target_adaptation")
    if part=="target_adaptation" and c["fraction"]<1:
        order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(c["seed"]))
        ds=torch.utils.data.Subset(ds,order[:round(len(ds)*c["fraction"])].tolist())
    num=c["workers"] if workers is None else workers
    return torch.utils.data.DataLoader(ds,batch_size=b,shuffle=train,num_workers=num,persistent_workers=num>0,pin_memory=torch.cuda.is_available(),prefetch_factor=2 if num else None,generator=torch.Generator().manual_seed(c["seed"]))

def cycle_batches(loader):
    while True:yield from loader

