"""MMMl как (чуть-чуть дорогой) калькулятор.

    python -m mmml.calc "47+38"
    python -m mmml.calc "x^2-5x+6=0" --steps --check
    python -m mmml.calc "(x^3*sin(x))'" --no-think          # сразу ответ, без размышления
    python -m mmml.calc --gguf models/mmml-tiny-q8_0.gguf "347*26"
    python -m mmml.calc            # интерактивный режим

По умолчанию печатает размышление ⟨…⟩ и ответ «условие=ответ» (уравнения — «условие∴решение»).
"""

from __future__ import annotations

import argparse
import sys

from .data import reference
from .tokenizer import EOS, THINK_CLOSE, THINK_OPEN, MathTokenizer
from .verify import verify_line


class TorchBackend:
    def __init__(self, model_dir: str, device: str = "auto"):
        from .checkpoint import load_model, pick_device
        self.device, dtype = pick_device(device)
        self.model, self.tok = load_model(model_dir, device=self.device, dtype=dtype)

    def __call__(self, expr: str, temperature: float = 0.0, max_new_tokens: int = 700, think: bool = True) -> str:
        import torch
        ids = self.tok.encode(expr, bos=True)
        if not think:
            ids += [self.tok.think_open_id, self.tok.think_close_id, self.tok.stoi["\n"]]
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(x, max_new_tokens, self.tok.eos_id, temperature=temperature)[0].tolist()
        if self.tok.eos_id in out:
            out = out[:out.index(self.tok.eos_id) + 1]
        return self.tok.decode(out)


class GGUFBackend:
    def __init__(self, path: str):
        from llama_cpp import Llama
        self.llm = Llama(model_path=path, n_ctx=1024, verbose=False)
        self.tok = MathTokenizer()

    def __call__(self, expr: str, temperature: float = 0.0, max_new_tokens: int = 700, think: bool = True) -> str:
        self.tok.encode(expr)   # проверка: только символы словаря
        prompt = MathTokenizer.normalize(expr) + ("" if think else "<think></think>\n")
        tokens = self.llm.tokenize(prompt.encode(), add_bos=True, special=True)
        res = self.llm.create_completion(tokens, max_tokens=max_new_tokens, temperature=temperature,
                                         top_k=0 if temperature > 0 else 1, top_p=1.0)
        text = res["choices"][0]["text"].replace("<think>", THINK_OPEN).replace("</think>", THINK_CLOSE)
        return text + (EOS if res["choices"][0]["finish_reason"] == "stop" else "")


def render(expr: str, output: str, show_thinking: bool, steps: bool, check: bool) -> str:
    lines = []
    body = output[:-1] if output.endswith(EOS) else output
    if body.startswith(THINK_OPEN) and THINK_CLOSE + "\n" in body:
        thinking, answer = body[1:].split(THINK_CLOSE + "\n", 1)
    elif body.startswith(THINK_OPEN):
        thinking, answer = body[1:], "(модель не закончила ответ)"
    else:
        thinking, answer = None, body          # режим без размышления
    if show_thinking and thinking is not None:
        if steps:
            lines += ["⟨"] + [f"  {s}" for s in thinking.split(";")] + ["⟩"]
        else:
            lines.append(f"⟨{thinking}⟩")
    lines.append(answer)
    if check:
        ref = reference(MathTokenizer.normalize(expr))
        if ref is not None:
            ok = answer == ref.answer_line
            lines.append("✓ верно" if ok else f"✗ неверно, правильно: {ref.answer_line}")
        else:
            ok = verify_line(answer)
            lines.append({True: "✓ верно (проверено SymPy)", False: "✗ неверно (проверено SymPy)",
                          None: "(проверить не удалось)"}[ok])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="MMMl — математическая модель с размышлением")
    ap.add_argument("expr", nargs="*", help="выражение, например 47+38 или -2(a-4)")
    ap.add_argument("--model", default="models/mmml-tiny", help="каталог модели (safetensors)")
    ap.add_argument("--gguf", help="запустить GGUF через llama.cpp вместо PyTorch")
    ap.add_argument("--hide-thinking", action="store_true", help="печатать только ответ")
    ap.add_argument("--steps", action="store_true", help="размышление по шагу в строке")
    ap.add_argument("--check", action="store_true", help="сверить ответ с эталонным решателем")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda (для PyTorch)")
    ap.add_argument("--no-think", action="store_true", help="без размышления: сразу ответ")
    # «-(x-3)» и «-2(a-4)» argparse принял бы за флаги — забираем их как выражение
    args, unknown = ap.parse_known_args()
    bad = [u for u in unknown if u.startswith("--")]
    if bad:
        ap.error(f"неизвестные аргументы: {' '.join(bad)}")
    args.expr = args.expr + unknown

    backend = GGUFBackend(args.gguf) if args.gguf else TorchBackend(args.model, args.device)

    def solve(expr: str):
        expr = expr.strip().rstrip("=?").strip()      # «2+2=» и «2+2?» тоже понимаем
        try:
            out = backend(expr, args.temperature, think=not args.no_think)
        except ValueError as e:
            print(f"ошибка: {e}")
            return
        print(render(expr, out, not args.hide_thinking, args.steps, args.check))

    if args.expr:
        solve(" ".join(args.expr))
        return
    print("MMMl. Введите выражение (пустая строка — выход).")
    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("› "), ""):
        if not line.strip():
            break
        solve(line)


if __name__ == "__main__":
    main()
