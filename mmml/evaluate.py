"""Оценка точности MMMl на случайных задачах.

    python -m mmml.evaluate --model models/mmml-tiny --n 40
    python -m mmml.evaluate --model models/mmml-tiny --n 40 --no-think      # режим без размышления
    python -m mmml.evaluate --gguf models/mmml-tiny-q8_0.gguf --n 40

Ответ засчитывается, если модель повторила условие и её результат эквивалентен эталону
(SymPy: равенство выражений, первообразные с точностью до C, множество корней, решение
системы). «Трасса» — размышление совпало с эталонным посимвольно.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import torch

from .data import Example
from .model import MMMl
from .notation import equivalent
from .tasks import GROUPS, MIXES, TaskSampler
from .tokenizer import EOS, THEREFORE, THINK_CLOSE, THINK_OPEN, MathTokenizer


@torch.no_grad()
def run_batch(model: MMMl, tok: MathTokenizer, prompts: list[str], max_new_tokens: int = 700,
              batch_size: int = 128, think: bool = True) -> list[str]:
    """Генерирует продолжения для списка условий. Условия группируются по длине,
    поэтому паддинг не нужен. Возвращает текст после условия (до ∎ включительно);
    без размышления — после «⟨⟩\\n»."""
    device = next(model.parameters()).device
    extra = [] if think else [tok.think_open_id, tok.think_close_id, tok.stoi["\n"]]
    encoded = [tok.encode(p, bos=True) + extra for p in prompts]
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


def split_output(text: str, think: bool = True) -> tuple[str | None, str | None]:
    """«⟨…⟩\\nусловие=ответ∎» → (размышление, строка ответа)."""
    if not text.endswith(EOS):
        return None, None
    body = text[:-1]
    if not think:
        return "", body
    if not body.startswith(THINK_OPEN) or THINK_CLOSE + "\n" not in body:
        return None, None
    thinking, answer_line = body[1:].split(THINK_CLOSE + "\n", 1)
    return thinking, answer_line


def answer_correct(ex: Example, answer_line: str | None) -> bool:
    if answer_line is None:
        return False
    head = ex.condition + (THEREFORE if ex.kind == "eq" else "=")
    if not answer_line.startswith(head):
        return False
    return equivalent(answer_line[len(head):], ex.answer, ex.check)


def score(examples: list[Example], outputs: list[str], think: bool = True) -> dict:
    stats = defaultdict(lambda: {"n": 0, "answer": 0, "trace": 0})
    for ex, out in zip(examples, outputs):
        st = stats[ex.task]
        st["n"] += 1
        _, answer_line = split_output(out, think)
        st["answer"] += answer_correct(ex, answer_line)
        st["trace"] += out == (ex.target if think else ex.target_no_think)
    report = {t: {"answer_acc": s["answer"] / s["n"], "trace_acc": s["trace"] / s["n"], "n": s["n"]}
              for t, s in stats.items()}
    for group, tasks in GROUPS.items():
        present = [t for t in tasks if t in stats]
        if present:
            n = sum(stats[t]["n"] for t in present)
            report[f"[{group}]"] = {k + "_acc": sum(stats[t][k] for t in present) / n for k in ("answer", "trace")}
            report[f"[{group}]"]["n"] = n
    n = sum(s["n"] for s in stats.values())
    report["всего"] = {"answer_acc": sum(s["answer"] for s in stats.values()) / max(n, 1),
                       "trace_acc": sum(s["trace"] for s in stats.values()) / max(n, 1), "n": n}
    return report


def eval_set(n_per_task: int, seed: int = 12345, mix: str = "full") -> list[Example]:
    sampler = TaskSampler(seed=seed, mix=mix)
    return [sampler.make(t) for t in sampler.tasks for _ in range(n_per_task)]


def evaluate(model: MMMl, tok: MathTokenizer, examples: list[Example], batch_size: int = 128,
             return_outputs: bool = False, think: bool = True):
    was_training = model.training
    model.eval()
    outputs = run_batch(model, tok, [e.prompt for e in examples], batch_size=batch_size, think=think)
    if was_training:
        model.train()
    report = score(examples, outputs, think)
    return (report, outputs) if return_outputs else report


def format_report(report: dict) -> str:
    if report and all(isinstance(v, dict) and "всего" in v for v in report.values()):   # несколько режимов
        return "\n".join(f"— {mode}\n{format_report(r)}" for mode, r in report.items())
    lines = [f"{'задача':<16} {'ответ':>7} {'трасса':>7} {'n':>6}"]
    for task, r in report.items():
        lines.append(f"{task:<16} {r['answer_acc']:>7.1%} {r['trace_acc']:>7.1%} {r['n']:>6}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Оценка точности MMMl")
    ap.add_argument("--model", help="каталог модели (safetensors)")
    ap.add_argument("--gguf", help="оценить GGUF-файл через llama.cpp")
    ap.add_argument("--n", type=int, default=40, help="задач каждого типа")
    ap.add_argument("--mix", default="full", choices=list(MIXES))
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--no-think", action="store_true", help="режим без размышления")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--show-errors", type=int, default=5)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()
    if not args.model and not args.gguf:
        ap.error("укажите --model или --gguf")
    think = not args.no_think
    examples = eval_set(args.n, args.seed, args.mix)
    if args.gguf:
        from .calc import GGUFBackend
        backend = GGUFBackend(args.gguf)
        outputs = [backend(e.prompt, think=think) for e in examples]
        report = score(examples, outputs, think)
    else:
        from .checkpoint import load_model, pick_device
        device, dtype = pick_device(args.device)
        model, tok = load_model(args.model, device=device, dtype=dtype)
        report, outputs = evaluate(model, tok, examples, args.batch_size, return_outputs=True, think=think)
    print(format_report(report))
    errors = [(e, o) for e, o in zip(examples, outputs) if not answer_correct(e, split_output(o, think)[1])]
    for e, o in errors[:args.show_errors]:
        print(f"\n✗ {e.prompt}\n  ожидалось: {(e.target if think else e.target_no_think)!r}\n  получено:  {o!r}")


if __name__ == "__main__":
    main()
