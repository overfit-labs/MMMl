"""Токенизатор MMMl: в словаре только математические символы.

Обычно один символ = один токен. Имена функций (sin, cos, tg, ctg, arcsin,
arccos, arctg, ln, log, lim) — тоже цельные неделимые токены, как знаки √ или ∫:
отдельных букв s, i, n в словаре нет. Разбиение — по самому длинному совпадению.

Служебные токены:

    □  — заполнитель (padding)
    ⊢  — начало последовательности (BOS)
    ∎  — конец вывода (EOS, «что и требовалось доказать»)
    ⁇  — неизвестный символ (только для llama.cpp; Python-токенизатор вместо него
         сообщает об ошибке)
    ⟨  — начало размышления (thinking), в GGUF отображается как <think>
    ⟩  — конец размышления, в GGUF — </think>

Порядок словаря фиксирован: id токена = его позиция в VOCAB. Новые символы только
дописываются в конец, иначе сломаются чекпоинты. Роли служебных токенов хранятся
в tokenizer.json, поэтому модели со старым словарём (v1) загружаются как раньше.
"""

from __future__ import annotations

import json
from pathlib import Path

PAD = "□"
BOS = "⊢"
EOS = "∎"
UNK = "⁇"
THINK_OPEN = "⟨"
THINK_CLOSE = "⟩"
NEWLINE = "\n"
SPACE = " "
THEREFORE = "∴"

FUNCTIONS = ("sin", "cos", "tg", "ctg", "arcsin", "arccos", "arctg", "ln", "log", "lim")
VARIABLES = ("a", "b", "c", "x", "y", "z", "k", "t")

VOCAB_V1: tuple[str, ...] = (
    # служебные
    "∅", BOS, EOS, THINK_OPEN, THINK_CLOSE, NEWLINE, SPACE,
    # цифры
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    # операции и пунктуация выражений
    "+", "-", "*", "/", "^", "=", "(", ")", ";", ".",
    # переменные
    "a", "b", "c", "x", "y", "z",
    "<", ">", "≤", "≥", "≠", "≈", "√", "π", "|", "!", "%", "[", "]",
)

VOCAB: tuple[str, ...] = (PAD,) + VOCAB_V1[1:] + (
    # v2: служебные и логика ответа
    UNK, THEREFORE, "∅", "∈", "∪", "∞", "±", "→", "'", "_", "{", "}", ",",
    # множества, интеграл, определитель
    "ℤ", "ℝ", "∫", "Δ",
    # дифференциал, число e, константа интегрирования, параметры
    "d", "e", "C", "k", "t",
    # функции — цельные токены
    *FUNCTIONS,
)

SPECIAL_V2 = {"pad": PAD, "bos": BOS, "eos": EOS, "unk": UNK,
              "think_open": THINK_OPEN, "think_close": THINK_CLOSE}
SPECIAL_V1 = {"pad": "∅", "bos": BOS, "eos": EOS,
              "think_open": THINK_OPEN, "think_close": THINK_CLOSE}

# Привычные варианты записи, которые сводятся к символам словаря (до разбиения).
NORMALIZE = {
    "×": "*", "·": "*", "∙": "*", "⋅": "*",
    "−": "-", "–": "-", "—": "-",
    "÷": "/", ":": "/",
    "²": "^2", "³": "^3",
    "\t": " ",
}
NORMALIZE_WORDS = (("arctan", "arctg"), ("tan", "tg"), ("cot", "ctg"),
                   ("sqrt", "√"), ("**", "^"))


class MathTokenizer:
    def __init__(self, vocab: tuple[str, ...] | list[str] = VOCAB, special: dict | None = None):
        self.vocab = tuple(vocab)
        if len(set(self.vocab)) != len(self.vocab):
            raise ValueError("в словаре есть повторяющиеся символы")
        if special is None:
            special = SPECIAL_V2 if UNK in self.vocab else SPECIAL_V1
        self.special = dict(special)
        self.stoi = {s: i for i, s in enumerate(self.vocab)}
        self.pad_id = self.stoi[special["pad"]]
        self.bos_id = self.stoi[special["bos"]]
        self.eos_id = self.stoi[special["eos"]]
        self.unk_id = self.stoi[special["unk"]] if "unk" in special else None
        self.think_open_id = self.stoi[special["think_open"]]
        self.think_close_id = self.stoi[special["think_close"]]
        self.special_ids = {self.pad_id, self.bos_id, self.eos_id} | ({self.unk_id} - {None})
        self.max_len = max(len(s) for s in self.vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def normalize(text: str) -> str:
        for old, new in NORMALIZE_WORDS:
            text = text.replace(old, new)
        return "".join(NORMALIZE.get(ch, ch) for ch in text)

    def tokenize(self, text: str) -> list[int]:
        """Разбиение по самому длинному совпадению со словарём."""
        ids, pos = [], 0
        while pos < len(text):
            for n in range(min(self.max_len, len(text) - pos), 0, -1):
                tid = self.stoi.get(text[pos:pos + n])
                if tid is not None:
                    ids.append(tid)
                    pos += n
                    break
            else:
                allowed = " ".join(s for s in self.vocab if self.stoi[s] not in self.special_ids
                                   and s not in (NEWLINE, SPACE))
                raise ValueError(f"символ {text[pos]!r} (позиция {pos}) не входит в словарь MMMl; "
                                 f"допустимы: {allowed}")
        return ids

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = self.tokenize(self.normalize(text))
        return ([self.bos_id] if bos else []) + ids + ([self.eos_id] if eos else [])

    def decode(self, ids, skip_special: bool = False) -> str:
        out = []
        for i in ids:
            i = int(i)
            if skip_special and i in self.special_ids:
                continue
            out.append(self.vocab[i])
        return "".join(out)

    # --- сохранение -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "type": "mmml",
            "version": 2 if self.unk_id is not None else 1,
            "vocab": list(self.vocab),
            "special": self.special,
            "functions": [f for f in FUNCTIONS if f in self.stoi],
            "normalize": NORMALIZE,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MathTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"], data.get("special"))
