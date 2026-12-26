import math
import torch
from torch.nn import functional as F

def entropy(p):
    return -(p*p.clamp_min(1e-8).log()).sum(-1)/math.log(p.size(-1))

def weighting(u,temp,gate):
    if temp<=0:raise ValueError("Temperature")
    kept=u<=gate
    scores=torch.where(kept,-u.float()/temp,-torch.inf)
    shift=scores.max().nan_to_num(neginf=0.)
    w=(scores-shift).exp()
    return w/w.sum().clamp_min(1e-12)

@torch.no_grad()
def mc(head,z,c,retain=False):
    with torch.autocast(z.device.type,enabled=False):
        z=z.float()
        preds=[]
        for size in range(0,c["passes"],10):
            expanded=z.expand(min(10,c["passes"]-size),-1,-1)
            preds.append(head[-1](F.dropout(expanded,c["dropout"],training=True)).softmax(-1))
        p=torch.cat(preds)
        mean=p.mean(0)
        h=entropy(mean)
        var=p.var(0,unbiased=False).sum(-1)
        ep=(var/(1-1/mean.size(-1))).clamp(0,1)
        u=(c["gamma"]*h+(1-c["gamma"])*ep).clamp(0,1)
        output=dict(mean=mean,entropy=h,variance=var,epistemic=ep,uncertainty=u,weights=weighting(u,c["temperature"],c["gate"]))
        if retain:output["samples"]=p
        return output
