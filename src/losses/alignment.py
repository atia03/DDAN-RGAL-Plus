import torch
from torch.nn import functional as F
from src.adaptation.gap_controller import Reverse
from src.uncertainty.ugfa import mc

def domain_loss(logits,n,w):
    source=F.softplus(logits[:n].float()).mean()
    target=(F.softplus(-logits[n:].float())*w).sum()
    return (source+target)/2

def optimize(model,x,y,t,opts,scaler,divisor=1,step=True,class_weights=None):
    c=model.c
    opt,disc=opts
    info={}
    def update(params,optimizer):
        scaler.unscale_(optimizer)
        norm=torch.nn.utils.clip_grad_norm_(params,c["clip"])
        if not torch.isfinite(norm) and not scaler.is_enabled():raise FloatingPointError("gradient")
        scaler.step(optimizer)
    with torch.autocast(x.device.type,enabled=x.is_cuda):
        if disc is None:logits=model(x)
        else:
            logits,a,b=model(x,t)
            z=torch.cat((a,b))
            if model.controller:
                raw,coeff=model.controller(a,b)
                info.update(mmd2=raw,gap=raw.clamp_min(0))
            else:coeff=x.new_tensor(c["static"])
            if model.ugfa:
                stats=mc(model.inference.head,b,c)
                w=stats["weights"]
                info.update(uncertainty=stats["uncertainty"].mean(),entropy=stats["entropy"].mean(),epistemic=stats["epistemic"].mean(),rejected=(w==0).float().mean(),max_weight=w.max())
            else:w=x.new_full((len(t),),1/len(t))
            pred=model.domain(z.detach())
            d=domain_loss(pred,len(x),w)
    if disc is not None:
        scaler.scale(d/divisor).backward()
        if step:update(model.domain.parameters(),disc)
        model.domain.requires_grad_(False)
        explicit=c["pathway"]=="alternating"
        with torch.autocast(x.device.type,enabled=x.is_cuda,cache_enabled=False):
            rev=z if explicit else Reverse.apply(z,coeff)
            adv=domain_loss(model.domain(rev),len(x),w)
            signed=-coeff*adv if explicit else adv
        model.domain.requires_grad_(True)
        info.update(coefficient=coeff,domain_loss=d.detach(),alignment=adv.detach(),domain_accuracy=.5*((pred[:len(x)]<0).float().mean()+(pred[len(x):]>=0).float().mean()))
    else:signed=0
    ce=F.cross_entropy(logits.float(),y,weight=class_weights,label_smoothing=c["smoothing"])
    loss=ce+signed
    if not torch.isfinite(loss):raise FloatingPointError("objective")
    scaler.scale(loss/divisor).backward()
    if step:
        update(model.inference.parameters(),opt)
        scaler.update()
        for o in opts:
            if o:o.zero_grad(set_to_none=True)
    return dict(info,ce=ce.detach(),accuracy=(logits.argmax(1)==y).float().mean().detach(),scale=x.new_tensor(scaler.get_scale()))
