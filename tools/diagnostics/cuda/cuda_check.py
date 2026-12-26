import torch


def check():
    assert torch.cuda.is_available()
    torch.cuda.empty_cache()
    warmup = torch.ones(128, 128, device="cuda")
    torch.mm(warmup, warmup.T)
    del warmup
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    x = torch.randn(128, 128, device="cuda")
    y = x @ x.T
    torch.testing.assert_close(y.cpu(), x.cpu() @ x.cpu().T, atol=1e-4, rtol=1e-4)
    assert torch.cuda.memory_allocated() > initial
    del x, y
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    assert torch.cuda.memory_allocated() == initial
    free, total = torch.cuda.mem_get_info()
    return dict(
        name=torch.cuda.get_device_name(),
        free_bytes=free,
        total_bytes=total,
        capability=torch.cuda.get_device_capability(),
        runtime=torch.version.cuda,
        available=torch.cuda.is_available(),
    )


def amp():
    layer = torch.nn.Linear(16, 4).cuda()
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    with torch.autocast("cuda", dtype=torch.float16):
        out = layer(torch.randn(8, 16, device="cuda"))
        loss = out.float().square().mean()
    scaler.scale(loss).backward()
    assert out.dtype == torch.float16 and scaler.is_enabled()
    assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0
    return str(out.dtype)


if __name__ == "__main__":
    print(check(), amp())
