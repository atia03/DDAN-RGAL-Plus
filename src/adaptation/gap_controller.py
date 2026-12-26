import torch
from torch import nn

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,coefficient):
        ctx.coefficient=coefficient
        return x.view_as(x)
    @staticmethod
    def backward(ctx,grad):
        return -grad*ctx.coefficient,None

def kernel(x,sigma=None):
    dist=torch.cdist(x.float(),x.float(),compute_mode="donot_use_mm_for_euclid_dist").square()
    if sigma is None:
        i,j=torch.triu_indices(len(x),len(x),1,device=x.device)
        sigma=dist[i,j].median().sqrt().detach() if len(i) else x.new_tensor(1.)
    return torch.exp(-dist/(2*torch.as_tensor(sigma,device=x.device).float().square().clamp_min(1e-8)))

def mmd2(x,y,sigma=None):
    n,m=len(x),len(y)
    if min(n,m)<2:return (x.float().sum()+y.float().sum())*0
    k=kernel(torch.cat([x,y]),sigma)
    def off(block):
        return (block.sum()-block.trace())/(len(block)*(len(block)-1))
    return off(k[:n,:n])+off(k[n:,n:])-2*k[:n,n:].mean()

class Controller(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.register_buffer("value",torch.tensor(float(c["static"])))
    def coefficient(self,gap):
        c=self.c
        return c["lo"]+(c["hi"]-c["lo"])*torch.sigmoid(c["slope"]*(gap-c["threshold"]))
    @torch.no_grad()
    def forward(self,x,y):
        raw=mmd2(x,y)
        if min(len(x),len(y))>=2:self.value.lerp_(self.coefficient(raw.clamp_min(0)),1-self.c["ema"])
        return raw,self.value.clone()
