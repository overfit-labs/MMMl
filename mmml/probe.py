"""Точечная проверка граничных случаев, которые редко попадают в случайную выборку.

    python -m mmml.probe --model models/mmml-tiny
"""

from __future__ import annotations

import argparse
import random

from .data import reference
from .evaluate import run_batch, score


def cases(seed: int = 5) -> dict[str, list[str]]:
    r = random.Random(seed)

    def close_pair(shared: int):
        a = r.randint(100, 999)
        s = str(a)
        tail = 3 - shared
        b = int(s[:shared] + str(r.randint(0, 10 ** tail - 1)).rjust(tail, "0"))
        return a, b

    def lt(pairs):
        return [f"{min(a, b)}-{max(a, b)}" for a, b in pairs if a != b]

    def gt(pairs):
        return [f"{max(a, b)}-{min(a, b)}" for a, b in pairs if a != b]

    return {
        "a<b, общие 2 разряда (481-487)": lt(close_pair(2) for _ in range(300)),
        "a<b, общая сотня (412-487)": lt(close_pair(1) for _ in range(300)),
        "a>b, общая сотня (487-412)": gt(close_pair(1) for _ in range(300)),
        "a-a": [f"{n}-{n}" for n in r.sample(range(1000), 200)],
        "круглые числа (300+700, 500-200)": [f"{r.randint(1, 9) * 10 ** r.randint(0, 2)}{r.choice('+-')}"
                                             f"{r.randint(1, 9) * 10 ** r.randint(0, 2)}" for _ in range(200)],
        "×0, ×1, ×10": [f"{r.randint(0, 999)}*{r.choice([0, 1, 10])}" for _ in range(200)],
        "переносы через все разряды (999+1)": [f"{r.randint(990, 999)}+{r.randint(1, 10)}" for _ in range(100)],
        "пробелы во входе": [f"{r.randint(0, 999)} {r.choice('+-*')} {r.randint(0, 99)}" for _ in range(200)],
    }


def main():
    ap = argparse.ArgumentParser(description="Граничные случаи MMMl")
    ap.add_argument("--model", default="models/mmml-tiny")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()
    from .checkpoint import load_model, pick_device
    device, dtype = pick_device(args.device)
    model, tok = load_model(args.model, device=device, dtype=dtype)
    for name, exprs in cases().items():
        exs = [reference(e) for e in exprs]
        outs = run_batch(model, tok, [e.prompt for e in exs])
        res = score(exs, outs)["all"]
        print(f"{name:<40} {res['answer_acc']:>7.1%}  (n={res['n']})")


if __name__ == "__main__":
    main()
