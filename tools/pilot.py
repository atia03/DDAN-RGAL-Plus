import torch,gc,time
from experiments.protocol import CONFIG,save,OUT,seed_all
from src.models.research import ResearchModel,counts
from src.optimization.schedule import setup
from src.losses.alignment import optimize
from training.streams import stream

def profile(method="full",sizes=(8,16,32,64)):
    seed_all(42)
    c=dict(CONFIG,method=method,seed=42)
    out=[]
    def attempt(n):
        model=ResearchModel(c).cuda().train()
        opts=setup(model)
        scaler=torch.amp.GradScaler("cuda",init_scale=1024)
        x,y=next(iter(stream("source_train",n,c,0)))
        t=next(iter(stream("target_adaptation",n,c,0))) if model.domain else None
        x,y=x.cuda(),y.cuda()
        t=t.cuda() if t is not None else None
        for i in range(3):
            torch.cuda.synchronize()
            start=time.perf_counter()
            info=optimize(model,x,y,t,opts,scaler)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
        free,total=torch.cuda.mem_get_info()
        reserved=torch.cuda.max_memory_reserved()
        return dict(batch=n,allocated=torch.cuda.max_memory_allocated(),reserved=reserved,free=free,stable=free>=768*1024**2 and reserved<total*.9,step_seconds=elapsed,training=counts(model),inference=counts(model.inference),diagnostics={k:v.item() for k,v in info.items()})
    for n in sizes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:row=attempt(n)
        except torch.cuda.OutOfMemoryError:row=dict(batch=n,stable=False,error="CUDA OOM",allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
        print(method,row,flush=True)
        out.append(row)
        save(OUT/f"profile_{method}.json",out)
    gc.collect()
    torch.cuda.empty_cache()
    return max(r["batch"] for r in out if r["stable"])
