import torch,math

def setup(model):
    c=model.c
    def adam(groups,lr):
        return torch.optim.AdamW(groups,lr=lr,weight_decay=c["weight_decay"],eps=1e-8,betas=(.9,.999))
    net=model.inference
    feature=[p for m in (net.body,net.pool) for p in m.parameters() if p.requires_grad]
    opt=adam([dict(params=feature,lr=c["lr"]),dict(params=net.head.parameters(),lr=c["lr_head"])],c["lr"])
    disc=adam(model.domain.parameters(),c["lr_domain"]) if model.domain else None
    for o in (opt,disc):
        if o:
            for group in o.param_groups:group["base"]=group["lr"]
    return opt,disc

def schedule(opts,c,epoch):
    progress=epoch-c["warmup"]
    mult=(epoch+1)/c["warmup"] if progress<0 else .5*(1+math.cos(math.pi*(progress%c["restart"])/c["restart"]))
    for o in opts:
        if o:
            for group in o.param_groups:
                group["lr"]=c["lr_min"]+(group["base"]-c["lr_min"])*mult
