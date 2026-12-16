"""Обучение MMMl на синтетических задачах (данные генерируются на лету).

CPU, маленькая модель (контейнер):
    python -m mmml.train --preset tiny --steps 8000 --batch-size 128 --out runs/tiny

GPU с 16 ГБ, модель ~1.5B (bf16-веса + 8-битный AdamW, нужен `pip install torchao`):
    bash scripts/train_1.5b_16gb.sh

GPU, целевая модель ~2B (одна карта 80 ГБ или несколько через torchrun):
    torchrun --nproc_per_node 8 -m mmml.train --preset 2b --steps 20000 \\
        --batch-size 32 --grad-accum 4 --lr 1.5e-4 --grad-ckpt --compile --out runs/2b

Каталог --out:
    step_XXXXXX/, final/  — модели в safetensors (см. checkpoint.py)
    train_state.pt        — состояние оптимизатора для --resume
    log.jsonl             — метрики
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from .checkpoint import load_model, save_model
from .data import ProblemGenerator
from .evaluate import eval_set, evaluate, format_report
from .memory import estimate, format_estimate
from .model import MMMl, make_config, rope_cache
from .tokenizer import MathTokenizer


class BatchStream:
    """Бесконечный поток батчей. Примеры группируются по длине (bucketing),
    чтобы почти не тратить вычисления на паддинг."""

    def __init__(self, gen: ProblemGenerator, tok: MathTokenizer, batch_size: int, pool: int = 32):
        self.gen, self.tok, self.bs, self.pool = gen, tok, batch_size, pool
        self.queue: list[list[tuple[list[int], list[int]]]] = []

    def _encode(self):
        ex = self.gen.sample()
        p = self.tok.encode(ex.prompt, bos=True)
        t = self.tok.encode(ex.target)
        ids = p + t
        # предсказываем только размышление и ответ, условие не штрафуем
        return ids[:-1], [-100] * (len(p) - 1) + t

    def _refill(self):
        items = sorted((self._encode() for _ in range(self.bs * self.pool)), key=lambda it: len(it[0]))
        batches = [items[i:i + self.bs] for i in range(0, len(items), self.bs)]
        self.gen.rng.shuffle(batches)
        self.queue = batches

    def next(self, device) -> tuple[torch.Tensor, torch.Tensor, int]:
        if not self.queue:
            self._refill()
        batch = self.queue.pop()
        T = max(len(x) for x, _ in batch)
        X = torch.full((len(batch), T), self.tok.pad_id, dtype=torch.long)
        Y = torch.full((len(batch), T), -100, dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            X[i, :len(x)] = torch.tensor(x)
            Y[i, :len(y)] = torch.tensor(y)
        n_tokens = sum(len(x) for x, _ in batch)
        return X.to(device, non_blocking=True), Y.to(device, non_blocking=True), n_tokens


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


PARAM_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def build_model(cfg, device: str, dtype: torch.dtype) -> MMMl:
    """Создаёт модель сразу на устройстве и в нужном типе (1.5B в fp32 на CPU — лишние 6 ГБ ОЗУ)."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = MMMl(cfg)
    finally:
        torch.set_default_dtype(prev)
    model.rope_cos, model.rope_sin = rope_cache(cfg, device=device)   # RoPE всегда в fp32
    return model


def make_optimizer(model: torch.nn.Module, args, fused: bool):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if args.optim == "adamw8bit":
        try:
            from torchao.optim import AdamW8bit
        except ImportError as e:
            raise SystemExit("для --optim adamw8bit нужен torchao: pip install torchao") from e
        # bf16-веса + стохастическое округление: обновления не теряются при округлении до bf16
        return AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                         bf16_stochastic_round=args.param_dtype == "bfloat16")
    return torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def set_lr(optimizer, lr: float):
    for g in optimizer.param_groups:
        if torch.is_tensor(g["lr"]):      # torchao хранит lr тензором
            g["lr"].fill_(lr)
        else:
            g["lr"] = lr


def main():
    ap = argparse.ArgumentParser(description="Обучение MMMl")
    ap.add_argument("--preset", default="tiny")
    ap.add_argument("--init", default=None, help="начать с весов из каталога модели")
    ap.add_argument("--out", default="runs/tiny")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=128, help="на одно устройство")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=None, help="по умолчанию lr/20")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=40, help="задач каждого типа при оценке")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="потоки CPU (0 = все)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (экономит память)")
    ap.add_argument("--resume", action="store_true", help="продолжить из --out/train_state.pt")
    ap.add_argument("--save-dtype", default=None, choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--param-dtype", default="float32", choices=list(PARAM_DTYPES),
                    help="тип весов при обучении; bfloat16 вдвое экономит память (вместе с --optim adamw8bit)")
    ap.add_argument("--optim", default="adamw", choices=["adamw", "adamw8bit"],
                    help="adamw8bit (torchao): состояние оптимизатора 2 байта на параметр вместо 8")
    ap.add_argument("--eval-batch-size", type=int, default=128,
                    help="батч генерации при оценке (KV-кэш большой модели занимает память)")
    args = ap.parse_args()
    if args.min_lr is None:
        args.min_lr = args.lr / 20
    if args.param_dtype == "bfloat16" and args.optim == "adamw":
        print("внимание: bf16-веса с обычным AdamW теряют мелкие обновления; лучше --optim adamw8bit")
    # меньше фрагментации видеопамяти; должно быть задано до первого выделения памяти на GPU
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # --- распределённость ----------------------------------------------------
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    else:
        rank, world, local_rank = 0, 1, 0
    master = rank == 0

    if args.device == "auto":
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.threads:
        torch.set_num_threads(args.threads)
    is_cuda = device.startswith("cuda")
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if is_cuda else nullcontext()
    param_dtype = PARAM_DTYPES[args.param_dtype]
    save_dtype = args.save_dtype or ("bfloat16" if is_cuda or args.param_dtype == "bfloat16" else "float32")

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    out = Path(args.out)
    if master:
        out.mkdir(parents=True, exist_ok=True)

    # --- модель ----------------------------------------------------------------
    tok = MathTokenizer()
    if args.init:
        model, tok = load_model(args.init, device=device, dtype=param_dtype)
        model.train()
    else:
        model = build_model(make_config(args.preset, tok.vocab_size), device, param_dtype)
    model.gradient_checkpointing = args.grad_ckpt
    raw_model = model
    if master:
        print(f"MMMl: пресет {args.preset}, {raw_model.num_params():,} параметров, устройство {device}, "
              f"устройств {world}, веса {args.param_dtype}, оптимизатор {args.optim}")
        if is_cuda:
            est = estimate(raw_model.cfg, args.param_dtype, args.optim, args.batch_size, grad_ckpt=args.grad_ckpt)
            total = torch.cuda.get_device_properties(device).total_memory
            print(f"оценка видеопамяти (батч {args.batch_size}), у карты {total / 2**30:.1f} ГиБ:")
            print(format_estimate(est))

    optimizer = make_optimizer(raw_model, args, fused=is_cuda)
    start_step = 0
    gen = ProblemGenerator(seed=args.seed * 1000 + rank)
    state_path = out / "train_state.pt"
    if args.resume and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        # данные синтетические: после возобновления просто берём новое зерно
        gen = ProblemGenerator(seed=(args.seed * 1000 + rank) * 1_000_003 + start_step)
        if master:
            print(f"продолжаю с шага {start_step}")

    if args.compile:
        model = torch.compile(model)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if is_cuda else None)

    stream = BatchStream(gen, tok, args.batch_size)
    examples = eval_set(args.eval_n) if master else []
    log_f = open(out / "log.jsonl", "a", encoding="utf-8") if master else None

    def log(rec: dict):
        if log_f:
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()

    def checkpoint(step: int, name: str):
        if not master:
            return
        save_model(raw_model, tok, out / name, dtype=save_dtype,
                   extra={"preset": args.preset, "step": step})
        torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                    "step": step, "args": vars(args)}, state_path)
        print(f"  сохранено: {out / name}")

    # --- цикл -----------------------------------------------------------------
    model.train()
    t0, tokens_seen = time.time(), 0
    for step in range(start_step, args.steps):
        lr = lr_at(step, args)
        set_lr(optimizer, lr)
        loss_acc = 0.0
        for micro in range(args.grad_accum):
            X, Y, n_tok = stream.next(device)
            tokens_seen += n_tok
            sync = (not ddp) or micro == args.grad_accum - 1
            ctx = nullcontext() if sync else model.no_sync()
            with ctx, amp:
                _, loss = model(X, Y)
                loss = loss / args.grad_accum
            loss.backward()
            loss_acc += loss.item()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if master and (step % args.log_every == 0 or step == args.steps - 1):
            dt = time.time() - t0
            tps = tokens_seen * world / max(dt, 1e-9)
            rec = {"step": step, "loss": loss_acc, "lr": lr, "tok_per_s": tps}
            mem = ""
            if is_cuda:
                rec["vram_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                mem = f" | VRAM пик {rec['vram_peak_gib']:.1f} ГиБ"
            print(f"шаг {step:>6} | loss {loss_acc:.4f} | lr {lr:.2e} | {tps:,.0f} ток/с{mem}", flush=True)
            log(rec)
            t0, tokens_seen = time.time(), 0

        last = step == args.steps - 1
        if master and args.eval_every and ((step + 1) % args.eval_every == 0 or last):
            with amp:
                report = evaluate(raw_model, tok, examples, batch_size=args.eval_batch_size)
            print(format_report(report), flush=True)
            log({"step": step + 1, "eval": report})
        if (step + 1) % args.save_every == 0 and not last:
            checkpoint(step + 1, f"step_{step + 1:06d}")
        if ddp:
            dist.barrier()

    checkpoint(args.steps, "final")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
