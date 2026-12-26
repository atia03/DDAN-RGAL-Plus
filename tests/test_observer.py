import random
import numpy as np
import torch
from types import SimpleNamespace
from training.engine import checkpoint,capture_rng,restore_rng
from tools.watch_queue import summary

def test_states(tmp_path):
    loader=SimpleNamespace(generator=torch.Generator().manual_seed(171))
    def draw():
        return random.random(),np.random.random(),torch.rand(1).item(),torch.rand(1,generator=loader.generator).item()
    path=tmp_path/"sample.pt"
    checkpoint(path,capture_rng([loader,None]))
    expected=draw()
    restore_rng(torch.load(path,weights_only=True),[loader,None])
    assert draw()==expected
    assert not path.with_suffix(".partial").exists()

def test_estimate():
    state={"runs":{s:dict(status=s,epoch=e,seconds=e*10,config=dict(epochs=100))
                   for s,e in zip(["trained","pending","running","failed"],[25,0,4,2])}}
    d=summary(state)
    assert d["mean_seconds"]==10 and d["remaining_epoch_budget"]==294
    assert all(len(names)==1 for names in d["groups"].values())

