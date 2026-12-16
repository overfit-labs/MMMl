"""Оценка точности MMMl на случайных задачах.

    python -m mmml.evaluate --model runs/tiny/final --n 200
    python -m mmml.evaluate --gguf models/mmml-tiny-f16.gguf --n 200
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import torch

from .data import DEFAULT_TASK_WEIGHTS, Example, ProblemGenerator
from .model import MMMl
from .tokenizer import EOS, MathTokenizer


@torch.no_grad()
def run_batch(model: MMMl, tok: MathTokenizer, prompts: list[str], max_new_tokens: int = 220,
              batch_size: int = 128) -> list[str]:
    """Генерирует продолжения для списка условий. Условия группируются по длине,
    поэтому паддинг не нужен. Возвращает текст после условия (до ∎ включительно)."""
    device = next(model.parameters()).device
    encoded = [tok.encode(p, bos=True) for p in prompts]
    by_len: dict[int, list[int]] = defaultdict(list)
    for i, ids in enumerate(encoded):
        by_len[len(ids)].append(i)
    results: list[str] = [""] * len(prompts)
    for idxs in by_len.values():
        for s in range(0, len(idxs), batch_size):
            chunk = idxs[s:s + batch_size]
            x = torch.tensor([encoded[i] for i in chunk], device=device)
            out = model.generate(x, max_new_tokens, tok.eos_id).tolist()
            for i, row in zip(chunk, out):
                if tok.eos_id in row:
                    row = row[:row.index(tok.eos_id) + 1]
                results[i] = tok.decode(row)
    return results


def split_output(text: str) -> tuple[str | None, str | None]:
    """«⟨…⟩\\nусловие=ответ∎» → (thinking, answer_line)."""
    if not text.endswith(EOS) or "⟩\n" not in text or not text.startswith("⟨"):
        return None, None
    thinking, answer_line = text[1:-1].split("⟩\n", 1)
    return thinking, answer_line


def score(examples: list[Example], outputs: list[str]) -> dict:
    stats = defaultdict(lambda: {"n": 0, "answer": 0, "trace": 0})
    for ex, out in zip(examples, outputs):
        st = stats[ex.task]
        st["n"] += 1
        _, answer_line = split_output(out)
        st["answer"] += answer_line == f"{ex.condition}={ex.answer}"
        st["trace"] += out == ex.target
    total = {k: sum(s[k] for s in stats.values()) for k in ("n", "answer", "trace")}
    report = {t: {"answer_acc": s["answer"] / s["n"], "trace_acc": s["trace"] / s["n"], "n": s["n"]}
              for t, s in sorted(stats.items())}
    report["all"] = {"answer_acc": total["answer"] / max(total["n"], 1),
                     "trace_acc": total["trace"] / max(total["n"], 1), "n": total["n"]}
    return report


def eval_set(n_per_task: int, seed: int = 12345) -> list[Example]:
    gen = ProblemGenerator(seed=seed)
    return [gen.make(t) for t in DEFAULT_TASK_WEIGHTS for _ in range(n_per_task)]


def evaluate(model: MMMl, tok: MathTokenizer, examples: list[Example], batch_size: int = 128,
             return_outputs: bool = False):
    was_training = model.training
    model.eval()
    outputs = run_batch(model, tok, [e.prompt for e in examples], batch_size=batch_size)
    if was_training:
        model.train()
    report = score(examples, outputs)
    return (report, outputs) if return_outputs else report


def format_report(report: dict) -> str:
    lines = [f"{'задача':<8} {'ответ':>7} {'трасса':>7} {'n':>6}"]
    for task, r in report.items():
        lines.append(f"{task:<8} {r['answer_acc']:>7.1%} {r['trace_acc']:>7.1%} {r['n']:>6}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Оценка точности MMMl")
    ap.add_argument("--model", help="каталог модели (safetensors)")
    ap.add_argument("--gguf", help="оценить GGUF-файл через llama.cpp")
    ap.add_argument("--n", type=int, default=200, help="задач каждого типа")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--show-errors", type=int, default=5)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()

    if not args.model and not args.gguf:
        ap.error("укажите --model или --gguf")
    examples = eval_set(args.n, args.seed)
    if args.gguf:
        from .calc import GGUFBackend
        backend = GGUFBackend(args.gguf)
        outputs = [backend(e.prompt) for e in examples]
        report = score(examples, outputs)
    else:
        from .checkpoint import load_model, pick_device
        device, dtype = pick_device(args.device)
        model, tok = load_model(args.model, device=device, dtype=dtype)
        report, outputs = evaluate(model, tok, examples, args.batch_size, return_outputs=True)
    print(format_report(report))
    errors = [(e, o) for e, o in zip(examples, outputs) if o != e.target]
    for e, o in errors[:args.show_errors]:
        print(f"\n✗ {e.prompt}\n  ожидалось: {e.target!r}\n  получено:  {o!r}")


if __name__ == "__main__":
    main()
