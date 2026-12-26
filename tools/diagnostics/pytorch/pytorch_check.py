import torch
from torchvision import models


def network():
    layer = torch.nn.Linear(8, 2).cuda()
    layer(torch.ones(4, 8, device="cuda")).sum().backward()
    assert torch.all(layer.weight.grad == 4)
    return "CUDA forward and backward"


def dropout():
    layer = torch.nn.Dropout(0.5)
    x = torch.ones(256)
    assert torch.stack([layer(x) for _ in range(8)]).var(0).mean() > 0
    assert torch.equal(layer.eval()(x), x)
    return "stochastic and evaluation modes verified"


def seed():
    def draw():
        torch.manual_seed(42)
        return torch.rand(8), torch.rand(8, device="cuda")

    assert all(torch.equal(a, b) for a, b in zip(draw(), draw()))
    return "CPU and CUDA"


def initialize(name):
    model = getattr(models, name)(weights=None)
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    print(
        network(),
        dropout(),
        seed(),
        initialize("efficientnet_b0"),
        initialize("resnet50"),
    )
