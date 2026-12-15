"""Посимвольный токенизатор MMMl: в словаре только математические символы.

Один символ = один токен. Служебные токены тоже математические:

    ∅  — заполнитель (padding)
    ⊢  — начало последовательности (BOS)
    ∎  — конец вывода (EOS, «что и требовалось доказать»)
    ⟨  — начало размышления (thinking)
    ⟩  — конец размышления

Порядок словаря фиксирован: id токена = его позиция в VOCAB.
Новые символы можно только дописывать в конец, иначе сломаются чекпоинты.
"""

from __future__ import annotations

import json
from pathlib import Path

PAD = "∅"
BOS = "⊢"
EOS = "∎"
THINK_OPEN = "⟨"
THINK_CLOSE = "⟩"
NEWLINE = "\n"
SPACE = " "

SPECIAL_TOKENS = (PAD, BOS, EOS)

VOCAB: tuple[str, ...] = (
    # служебные
    PAD, BOS, EOS, THINK_OPEN, THINK_CLOSE, NEWLINE, SPACE,
    # цифры
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    # операции и пунктуация выражений
    "+", "-", "*", "/", "^", "=", "(", ")", ";", ".",
    # переменные
    "a", "b", "c", "x", "y", "z",
    # зарезервировано под будущие задачи (сейчас не обучаются)
    "<", ">", "≤", "≥", "≠", "≈", "√", "π", "|", "!", "%", "[", "]",
)

# Привычные варианты записи, которые сводятся к символам словаря.
NORMALIZE = {
    "×": "*", "·": "*", "∙": "*", "⋅": "*",
    "−": "-", "–": "-", "—": "-",
    "÷": "/", ":": "/",
    "\t": " ",
}


class MathTokenizer:
    def __init__(self, vocab: tuple[str, ...] | list[str] = VOCAB):
        self.vocab = tuple(vocab)
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("в словаре есть повторяющиеся символы")
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        self.pad_id = self.stoi[PAD]
        self.bos_id = self.stoi[BOS]
        self.eos_id = self.stoi[EOS]
        self.think_open_id = self.stoi[THINK_OPEN]
        self.think_close_id = self.stoi[THINK_CLOSE]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def normalize(text: str) -> str:
        return "".join(NORMALIZE.get(ch, ch) for ch in text)

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        text = self.normalize(text)
        ids = [self.bos_id] if bos else []
        for pos, ch in enumerate(text):
            tid = self.stoi.get(ch)
            if tid is None:
                raise ValueError(
                    f"символ {ch!r} (позиция {pos}) не входит в словарь MMMl; "
                    f"допустимы: {''.join(s for s in self.vocab if s not in SPECIAL_TOKENS + (NEWLINE,))!r}"
                )
            ids.append(tid)
        if eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids, skip_special: bool = False) -> str:
        out = []
        for i in ids:
            s = self.vocab[int(i)]
            if skip_special and s in SPECIAL_TOKENS:
                continue
            out.append(s)
        return "".join(out)

    # --- сохранение -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "type": "mmml-char",
            "version": 1,
            "vocab": list(self.vocab),
            "special": {"pad": PAD, "bos": BOS, "eos": EOS,
                        "think_open": THINK_OPEN, "think_close": THINK_CLOSE},
            "normalize": NORMALIZE,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MathTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"])
