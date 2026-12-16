"""Оценка видеопамяти для обучения MMMl.

    python -m mmml.memory --preset 1.5b --param-dtype bfloat16 --optim adamw8bit --batch-size 32

Веса, градиенты и состояние оптимизатора считаются точно. Активации — приблизительно
(bf16, SDPA/flash-attention), с запасом по длине последовательности. Реальный пик
train.py печатает в логе («VRAM пик»).
"""

from __future__ import annotations

import argparse

from .model import ModelConfig, make_config
from .tokenizer import MathTokenizer

GiB = 2 ** 30
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
# torchao AdamW8bit: m и v по 1 байту + fp32-масштаб на блок из 256 значений
ADAMW8BIT_BYTES = 2 * (1 + 4 / 256)
CUDA_OVERHEAD = 0.75 * GiB     # контекст CUDA, cuBLAS workspace, фрагментация


def param_count(cfg: ModelConfig) -> int:
    hd = cfg.head_dim
    attn = cfg.dim * cfg.n_heads * hd * 2 + cfg.dim * cfg.n_kv_heads * hd * 2
    mlp = 3 * cfg.dim * cfg.ffn_dim
    per_layer = attn + mlp + 2 * cfg.dim
    return cfg.n_layers * per_layer + 2 * cfg.vocab_size * cfg.dim + cfg.dim


def estimate(cfg: ModelConfig, param_dtype: str = "bfloat16", optim: str = "adamw8bit",
             batch_size: int = 32, seq_len: int = 192, grad_ckpt: bool = True) -> dict[str, float]:
    """Оценка в байтах по составляющим."""
    n = param_count(cfg)
    pb = DTYPE_BYTES[param_dtype]
    tokens = batch_size * seq_len
    # активации одного блока, которые нужны для backward (bf16):
    # внимание ≈ norm, q, k, v, выход SDPA, вход o_proj; MLP ≈ norm, gate, up, silu, gate*up;
    # плюс fp32-копии внутри RMSNorm
    per_block = tokens * 2 * (10 * cfg.dim + 4 * cfg.ffn_dim)
    if grad_ckpt:
        # сохраняются только входы блоков + один блок пересчитывается (активации и их градиенты)
        acts = cfg.n_layers * tokens * cfg.dim * 2 + 2 * per_block
    else:
        acts = cfg.n_layers * per_block
    acts += tokens * cfg.vocab_size * 4 * 3          # логиты в fp32 для cross-entropy
    opt = n * ADAMW8BIT_BYTES if optim == "adamw8bit" else n * 2 * pb
    parts = {
        "weights": n * pb,
        "grads": n * pb,
        "optimizer": opt,
        "activations": acts,
        "cuda_overhead": CUDA_OVERHEAD,
    }
    parts["total"] = sum(parts.values())
    return parts


def format_estimate(parts: dict[str, float]) -> str:
    names = {"weights": "веса", "grads": "градиенты", "optimizer": "оптимизатор",
             "activations": "активации (≈)", "cuda_overhead": "CUDA/фрагментация (≈)", "total": "итого"}
    return "\n".join(f"  {names[k]:<24} {v / GiB:6.2f} ГиБ" for k, v in parts.items())


def main():
    ap = argparse.ArgumentParser(description="Оценка видеопамяти для обучения MMMl")
    ap.add_argument("--preset", default="1.5b")
    ap.add_argument("--param-dtype", default="bfloat16", choices=list(DTYPE_BYTES))
    ap.add_argument("--optim", default="adamw8bit", choices=["adamw", "adamw8bit"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=192)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    args = ap.parse_args()
    cfg = make_config(args.preset, MathTokenizer().vocab_size)
    parts = estimate(cfg, args.param_dtype, args.optim, args.batch_size, args.seq_len, not args.no_grad_ckpt)
    print(f"{args.preset}: {param_count(cfg):,} параметров, {args.param_dtype}, {args.optim}, "
          f"batch {args.batch_size}×{args.seq_len}, checkpointing {'выкл' if args.no_grad_ckpt else 'вкл'}")
    print(format_estimate(parts))


if __name__ == "__main__":
    main()
