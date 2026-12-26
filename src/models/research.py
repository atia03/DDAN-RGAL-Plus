from pathlib import Path
import torch
from torch import nn
from torchvision import models
from src.adaptation.gap_controller import Controller

METHODS={"full":(True,True),"static":(False,False),"no_rgam":(False,True),"no_ugfa":(True,False),"source":None,"resnet":None,"dino":None,"hybrid":None}

def counts(net):
    total=sum(p.numel() for p in net.parameters())
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    return dict(total=total,trainable=trainable,frozen=total-trainable)

class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Conv2d(1280,256,1)
        self.position=nn.Parameter(torch.randn(1,49,256)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(256,8,1024,batch_first=True,activation="gelu"),2)
    def forward(self,x):
        tokens=self.project(x).flatten(2).transpose(1,2)
        return self.encoder(tokens+self.position).mean(1)

class Inference(nn.Module):
    def __init__(self,c,pretrained=True):
        super().__init__()
        name=c["method"]
        kind=name if name in ("dino","resnet") else "b0"
        state=torch.load(Path("artifacts/pretrained")/(kind+".pth"),map_location="cpu",weights_only=True) if pretrained else None
        if kind=="dino":
            import timm
            from timm.models.vision_transformer import checkpoint_filter_fn
            self.body=timm.create_model("vit_small_patch14_dinov2",img_size=224,num_classes=0)
            if state:self.body.load_state_dict(checkpoint_filter_fn(state,self.body))
            self.pool=nn.Identity()
            dim=384
        else:
            base=models.resnet50() if kind=="resnet" else models.efficientnet_b0()
            if state:base.load_state_dict(state)
            self.body=nn.Sequential(*list(base.children())[:-2]) if kind=="resnet" else base.features
            self.pool=Hybrid() if name=="hybrid" else nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten())
            dim={"resnet":2048,"hybrid":256}.get(name,1280)
        self.frozen=c["freeze"] or kind=="dino"
        if self.frozen:self.body.requires_grad_(False).eval()
        self.head=nn.Sequential(nn.Dropout(c["dropout"]),nn.Linear(dim,5))
    def train(self,mode=True):
        super().train(mode)
        if self.frozen:self.body.eval()
        return self
    def features(self,x):return self.pool(self.body(x))
    def forward(self,x,return_features=False):
        z=self.features(x)
        logits=self.head(z)
        return (logits,z) if return_features else logits
    def hook(self,callback):
        return self.body.register_forward_hook(callback)
    @staticmethod
    def stats(z):
        return nn.functional.normalize(z.float()),z.float().mean(0),z.float().std(0,unbiased=False)

class Discriminator(nn.Sequential):
    def __init__(self,dims):
        layers=[]
        width=1280
        for size in dims:
            layers.extend([nn.Linear(width,size),nn.SiLU(),nn.Dropout(.3)])
            width=size
        super().__init__(*layers,nn.Linear(width,1),nn.Flatten(0))

class ResearchModel(nn.Module):
    def __init__(self,c,pretrained=True):
        super().__init__()
        self.c=c
        self.inference=Inference(c,pretrained)
        flags=METHODS[c["method"]]
        self.domain=Discriminator(c["hidden"]) if flags else None
        self.controller=Controller(c) if flags and flags[0] else None
        self.ugfa=bool(flags and flags[1])
    def forward(self,x,target=None):
        if target is None:return self.inference(x)
        z=self.inference.features(torch.cat([x,target]))
        return self.inference.head(z[:len(x)]),z[:len(x)],z[len(x):]

