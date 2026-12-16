"""MMMl как (чуть-чуть дорогой) калькулятор.

    python -m mmml.calc "47+38"
    python -m mmml.calc "(5a-2)-(a+4)" --steps
    python -m mmml.calc --gguf models/mmml-tiny-f16.gguf "347*26"
    python -m mmml.calc            # интерактивный режим

По умолчанию печатает размышление ⟨…⟩ и ответ «условие=ответ».
"""

from __future__ import annotations

import argparse
import sys

from .data import reference
from .tokenizer import EOS, MathTokenizer


class TorchBackend:
    def __init__(self, model_dir: str, device: str = "auto"):
        from .checkpoint import load_model, pick_device
        self.device, dtype = pick_device(device)
        self.model, self.tok = load_model(model_dir, device=self.device, dtype=dtype)

    def __call__(self, expr: str, temperature: float = 0.0, max_new_tokens: int = 300) -> str:
        import torch
        ids = torch.tensor([self.tok.encode(expr, bos=True)], device=self.device)
        out = self.model.generate(ids, max_new_tokens, self.tok.eos_id, temperature=temperature)[0].tolist()
        if self.tok.eos_id in out:
            out = out[:out.index(self.tok.eos_id) + 1]
        return self.tok.decode(out)


class GGUFBackend:
    def __init__(self, path: str):
        from llama_cpp import Llama
        self.llm = Llama(model_path=path, n_ctx=512, verbose=False)
        self.tok = MathTokenizer()

    def __call__(self, expr: str, temperature: float = 0.0, max_new_tokens: int = 300) -> str:
        self.tok.encode(expr)   # проверка: только символы словаря
        expr = MathTokenizer.normalize(expr)
        res = self.llm.create_completion(expr, max_tokens=max_new_tokens, temperature=temperature,
                                         top_k=0 if temperature > 0 else 1, top_p=1.0)
        text = res["choices"][0]["text"]
        return text + (EOS if res["choices"][0]["finish_reason"] == "stop" else "")


def render(expr: str, output: str, show_thinking: bool, steps: bool, check: bool) -> str:
    lines = []
    body = output[:-1] if output.endswith(EOS) else output
    if "⟩\n" in body:
        thinking, answer = body.split("⟩\n", 1)
        thinking = thinking.lstrip("⟨")
    else:
        thinking, answer = body, "(модель не закончила ответ)"
    if show_thinking:
        if steps:
            lines.append("⟨")
            lines += [f"  {s}" for s in thinking.split(";")]
            lines.append("⟩")
        else:
            lines.append(f"⟨{thinking}⟩")
    lines.append(answer)
    if check:
        ref = reference(MathTokenizer.normalize(expr))
        if ref is None:
            lines.append("(проверка: такой тип выражения эталоном не поддерживается)")
        else:
            ok = answer == f"{ref.condition}={ref.answer}"
            lines.append("✓ верно" if ok else f"✗ неверно, правильно: {ref.condition}={ref.answer}")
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
            out = backend(expr, args.temperature)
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
