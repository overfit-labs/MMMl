import argparse

import pytest
import torch

from mmml.model import make_config
from mmml.tokenizer import MathTokenizer
from mmml.train import build_model, make_optimizer, set_lr

V = MathTokenizer().vocab_size


def test_build_model_bf16_keeps_rope_fp32():
    m = build_model(make_config("nano", V), "cpu", torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in m.parameters())
    assert m.rope_cos.dtype == torch.float32


@pytest.mark.parametrize("optim,dtype", [("adamw", "float32"), ("adamw8bit", "bfloat16")])
def test_optimizer_learns(optim, dtype):
    if optim == "adamw8bit":
        pytest.importorskip("torchao")
    torch.manual_seed(0)
    m = build_model(make_config("nano", V), "cpu", getattr(torch, dtype))
    m.gradient_checkpointing = True
    m.train()
    args = argparse.Namespace(optim=optim, param_dtype=dtype, lr=3e-3, weight_decay=0.1)
    opt = make_optimizer(m, args, fused=False)
    set_lr(opt, 3e-3)
    x = torch.randint(3, V, (8, 24))
    losses = []
    for _ in range(15):
        _, loss = m(x, x)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.8
