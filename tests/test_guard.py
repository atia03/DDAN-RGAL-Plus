import pytest, json, torch
from tools.research_guard import progress,gpu,thermal
from experiments.protocol import plan,digest,BASE,require_frozen
from training.engine import checkpoint

def test_thermal():
    text="GPU Current Temp : 82 C\nGPU Slowdown Temp : 95 C\nSW Thermal Slowdown : Active\nSW Thermal Slowdown : 140 us\nHW Thermal Slowdown : Not Active"
    item=gpu(text)
    assert item["SW"] and item["HW"] is False and item["SW_us"]==140
    samples=[dict(item,time=i*12,SW_us=i*20) for i in range(25)]
    result=thermal(samples)
    assert result["SW_delta_us"]==480 and not result["sustained_at_slowdown"]
    assert thermal([dict(time=0)])["mean_C"] is None

def test_queue():
    s=dict(tasks={"frozen":digest(BASE)},protocol=digest(BASE),runs={n:dict(config=c,hash=digest(c),status="trained",best=1,epoch=16,seconds=160) for n,c in plan()})
    assert len(s["runs"])==67
    require_frozen(s)
    s["runs"]["full_42"]["status"]="running"
    with pytest.raises(RuntimeError):require_frozen(s)
    d=progress(s,False,{})
    assert d["groups"]["interrupted"]==["full_42"]
    assert d["early_stopping"]["full_101"]["reason"]=="patience"
    assert len(d["training"])==4 and d["training"]["ResNet50"]["remaining_hours"]==0
    assert d["downstream_remaining_hours"] is None

def test_resume_cpu(tmp_path):
    from src.adaptation.gap_controller import Controller
    from src.optimization.schedule import schedule
    from experiments.protocol import CONFIG
    from training.engine import capture_rng,restore_rng
    p=torch.nn.Parameter(torch.tensor([1.0]))
    opt=torch.optim.AdamW([dict(params=[p],base=CONFIG["lr"])])
    scaler=torch.amp.GradScaler("cpu",init_scale=128)
    controller=Controller(CONFIG)
    def step(o,param,scale):
        o.zero_grad()
        scale.scale((param*torch.rand(1)).sum()).backward()
        scale.step(o)
        scale.update()
    step(opt,p,scaler)
    controller.value.fill_(.37)
    path=tmp_path/"test.pt"
    checkpoint(path,dict(p=p.detach(),opts=opt.state_dict(),scale=scaler.state_dict(),controller=controller.state_dict(),
        rng=capture_rng([]),scheduler=dict(next_epoch=2)))
    schedule([opt],CONFIG,2)
    step(opt,p,scaler)
    d=torch.load(path,weights_only=True,map_location="cpu")
    q=torch.nn.Parameter(d["p"])
    clone=torch.optim.AdamW([q])
    clone.load_state_dict(d["opts"])
    amp=torch.amp.GradScaler("cpu")
    amp.load_state_dict(d["scale"])
    ctrl=Controller(CONFIG)
    ctrl.load_state_dict(d["controller"])
    restore_rng(d["rng"],[])
    schedule([clone],CONFIG,d["scheduler"]["next_epoch"])
    step(clone,q,amp)
    assert torch.equal(p,q) and torch.equal(controller.value,ctrl.value)
    assert scaler.state_dict()==amp.state_dict()
    assert clone.param_groups[0]["lr"]==opt.param_groups[0]["lr"]
    for key,value in opt.state[p].items():assert torch.equal(value,clone.state[q][key])

