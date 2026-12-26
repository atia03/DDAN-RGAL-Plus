import torch,pytest
from experiments.protocol import CONFIG,OUT,save,seed_all,registry
from src.adaptation.gap_controller import Controller,Reverse,kernel,mmd2
from src.uncertainty.ugfa import entropy,weighting,mc
from src.losses.alignment import optimize,domain_loss
from src.models.research import ResearchModel,METHODS,counts
from src.optimization.schedule import setup,schedule
from training.streams import stream

@pytest.mark.parametrize("device",["cpu","cuda"])
@pytest.mark.parametrize("scale",[0.,.1,1.])
def test_reverse(device,scale):
    x=torch.randn(7,4,device=device,requires_grad=True)
    v=torch.randn_like(x)
    y=Reverse.apply(x,scale)
    assert torch.equal(x,y)
    y.backward(v)
    torch.testing.assert_close(x.grad,-scale*v)

def test_gap():
    seed_all(42)
    x=torch.randn(10,128,requires_grad=True)
    y=torch.randn(5,128)+6
    k=kernel(x)
    torch.testing.assert_close(k,k.T)
    assert kernel(torch.zeros_like(x)).eq(1).all()
    same=mmd2(x,x)
    assert same<=0 and mmd2(x[:1],y)==0
    assert torch.isclose(mmd2(torch.zeros(2,2),torch.ones(3,2),1.),torch.tensor(1.2642411))
    ctrl=Controller(CONFIG)
    raw,w=ctrl(x,y)
    assert raw>0 and not w.requires_grad and not raw.requires_grad
    torch.testing.assert_close(raw,mmd2(x.cuda(),y.cuda()).cpu(),atol=2e-5,rtol=2e-5)
    curve=ctrl.coefficient(torch.arange(10)*.02)
    assert curve.diff().ge(0).all() and curve.min()>=.01 and curve.max()<=1
    torch.testing.assert_close(w,.09+.1*ctrl.coefficient(raw))
    copy=Controller(CONFIG)
    copy.load_state_dict(ctrl.state_dict())
    assert copy.value==w
    save(OUT/"gap_test.json",dict(same=same.item(),shift=raw.item(),curve=curve.tolist(),ema=w.item()))

def test_mc():
    net=ResearchModel(dict(CONFIG,method="full")).cuda().eval().inference
    bn=net.body[0][1].running_mean.clone()
    z=net.features(torch.randn(4,3,224,224,device="cuda"))
    logits=net.head(z)
    seed_all(42)
    with torch.autocast("cuda"):a=mc(net.head,z,CONFIG,True)
    seed_all(42)
    b=mc(net.head,z,CONFIG,True)
    assert torch.equal(a["mean"],b["mean"]) and a["variance"].min()>0
    assert torch.equal(net.head(z),logits) and torch.equal(net.body[0][1].running_mean,bn)
    torch.testing.assert_close(a["variance"],a["samples"].var(0,unbiased=False).sum(1))
    torch.testing.assert_close(a["uncertainty"],.5*(a["entropy"]+a["epistemic"]))
    assert a["entropy"].min()>=0 and a["entropy"].max()<=1
    assert torch.isclose(entropy(torch.full((1,5),.2)),torch.ones(1))
    save(OUT/"mc_test.json",{k:v.tolist() for k,v in a.items() if k!="samples"})

def test_gate():
    w=weighting(torch.tensor([.1,.5,.95]),1.5,.85)
    assert w[0]>w[1]>w[2]==0 and w.sum().isclose(torch.tensor(1.))
    zero=weighting(torch.ones(3),.5,.8)
    logits=torch.zeros(5,requires_grad=True)
    domain_loss(logits,2,zero).backward()
    assert zero.sum()==0 and logits.grad[2:].eq(0).all() and logits.grad[:2].gt(0).all()

@pytest.mark.parametrize("method",list(METHODS)+["alternating"])
def test_step(method,tmp_path):
    seed_all(42)
    alt=method=="alternating"
    c=dict(CONFIG,method="full" if alt else method,seed=42,pathway="alternating" if alt else "grl")
    net=ResearchModel(c).cuda().train()
    before=net.inference.head[-1].weight.detach().clone()
    opts=setup(net)
    schedule(opts,c,0)
    assert opts[0].param_groups[0]["lr"]<c["lr"]
    schedule(opts,c,5)
    x,y=next(iter(stream("source_train",3,c,0)))
    t=next(iter(stream("target_adaptation",3,c,0)))
    assert isinstance(t,torch.Tensor)
    flags=METHODS[c["method"]]
    if flags:
        assert net.controller is not None if flags[0] else net.controller is None
        assert net.ugfa==flags[1]
        d=net.domain[0].weight.detach().clone()
    with torch.no_grad():
        out,z=net.inference(x.cuda(),True)
        assert out.shape==(3,5)
        if flags:assert z.shape==(3,1280)
    vals=optimize(net,x.cuda(),y.cuda(),t.cuda(),opts,torch.amp.GradScaler("cuda",init_scale=128))
    assert not torch.equal(before,net.inference.head[-1].weight)
    if flags:assert not torch.equal(d,net.domain[0].weight)
    assert ("coefficient" in vals)==bool(flags)
    assert ("mmd2" in vals)==bool(flags and flags[0])
    assert ("uncertainty" in vals)==bool(flags and flags[1])
    assert all(torch.isfinite(v) for v in vals.values())
    if method=="full":
        torch.save(net.state_dict(),tmp_path/"net.pt")
        other=ResearchModel(c,False)
        other.load_state_dict(torch.load(tmp_path/"net.pt",map_location="cpu",weights_only=True))
        assert other.controller.value==net.controller.value.cpu()
        assert counts(other.inference)["total"]==4013953

def test_sign():
    z=torch.tensor([1.,-1.],requires_grad=True)
    d=torch.tensor(2.,requires_grad=True)
    w=torch.ones(1)
    a=domain_loss(z*d,1,w)
    b=domain_loss(Reverse.apply(z,.3)*d,1,w)
    f,g=torch.autograd.grad(a,[z,d])
    rev,normal=torch.autograd.grad(b,[z,d])
    torch.testing.assert_close(rev,-.3*f)
    torch.testing.assert_close(normal,g)
    assert registry()["runs"]["full_42"]["config"]["seed"]==42
