"""Синтетические задачи MMMl с эталонным размышлением (thinking).

Формат одного обучающего примера:

    ⊢47+38⟨7+8=15;4+3+1=8;85⟩
    47+38=85∎

    ⊢              — начало
    47+38          — условие (вход; может содержать пробелы: «47 + 38»)
    ⟨ ... ⟩        — размышление, шаги через «;»
    \\n47+38=85    — ответ: условие = результат
    ∎              — конец

Типы задач (лёгкий базовый уровень, без степеней):
    add    — сложение целых 0..999, столбиком по разрядам
    sub    — вычитание (результат может быть отрицательным), с займами
    mul    — умножение: до 3 цифр на 1–2 цифры, частичные произведения + сложение
    binom  — сложение/вычитание двучленов: (2x+3)-(x-1)
    scalar — число × двучлен: -2(a-4), 3*(x+2), (x+2)*5

Каждый численный шаг размышления — верное равенство: «12-8=4» (займ),
«4*6+4=28» (перенос), «0+3+1=4». Это проверяется тестами.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .tokenizer import BOS, EOS, THEREFORE, THINK_CLOSE, THINK_OPEN

VARS = "abcxyz"

DEFAULT_TASK_WEIGHTS = {
    "add": 0.20,
    "sub": 0.20,
    "mul": 0.26,
    "binom": 0.17,
    "scalar": 0.17,
}


@dataclass(frozen=True)
class Example:
    task: str
    prompt: str          # вход модели (как ввёл бы человек)
    condition: str       # каноническая запись условия (без пробелов)
    steps: tuple[str, ...]
    answer: str
    kind: str = "expr"   # expr: «условие=ответ»; eq: «условие∴решение» (уравнения, системы)
    check: str = "expr"  # как сравнивать ответ с эталоном (см. notation.equivalent)

    @property
    def thinking(self) -> str:
        return ";".join(self.steps)

    @property
    def answer_line(self) -> str:
        return f"{self.condition}{THEREFORE if self.kind == 'eq' else '='}{self.answer}"

    @property
    def target(self) -> str:
        """То, что модель должна сгенерировать после условия."""
        return f"{THINK_OPEN}{self.thinking}{THINK_CLOSE}\n{self.answer_line}{EOS}"

    @property
    def target_no_think(self) -> str:
        """Режим без размышления: ⟨⟩\n уже стоят в промпте, модель пишет только ответ."""
        return f"{self.answer_line}{EOS}"

    @property
    def text(self) -> str:
        return BOS + self.prompt + self.target


# ---------------------------------------------------------------------------
# Арифметика столбиком
# ---------------------------------------------------------------------------

def _digits_rev(n: int, width: int) -> list[int]:
    return [int(c) for c in reversed(str(n).rjust(width, "0"))]


def _add_columns(a: int, b: int) -> list[str]:
    """Поразрядное сложение справа налево: «x+y[+1]=s»."""
    w = max(len(str(a)), len(str(b)))
    steps, carry = [], 0
    for x, y in zip(_digits_rev(a, w), _digits_rev(b, w)):
        s = x + y + carry
        steps.append(f"{x}+{y}{'+1' if carry else ''}={s}")
        carry = s // 10
    return steps


def _sub_columns(a: int, b: int) -> list[str]:
    """Поразрядное вычитание a-b (a ≥ b): займ записывается как «1x-y», долг как «-1»."""
    assert a >= b >= 0
    w = len(str(a))
    steps, borrow = [], 0
    for x, y in zip(_digits_rev(a, w), _digits_rev(b, w)):
        d = x - y - borrow
        expr = f"{x}-{y}"
        if d < 0:
            d += 10
            expr = f"1{expr}"
        if borrow:
            expr += "-1"
        steps.append(f"{expr}={d}")
        borrow = 1 if x - y - borrow < 0 else 0
    return steps


def add_trace(a: int, b: int) -> tuple[list[str], str]:
    result = str(a + b)
    return _add_columns(a, b) + [result], result


def sub_trace(a: int, b: int) -> tuple[list[str], str]:
    result = str(a - b)
    if a >= b:
        steps = _sub_columns(a, b)
    else:
        steps = [f"-({b}-{a})"] + _sub_columns(b, a)
    return steps + [result], result


def mul_trace(a: int, b: int) -> tuple[list[str], str]:
    steps: list[str] = []
    if len(str(b)) > len(str(a)):
        big, small = b, a
        steps.append(f"{big}*{small}")     # переставляем множители
    else:
        big, small = a, b
    small_digits = _digits_rev(small, len(str(small)))
    partials = []
    for j, d in enumerate(small_digits):
        carry = 0
        for x in _digits_rev(big, len(str(big))):
            v = x * d + carry
            steps.append(f"{x}*{d}{f'+{carry}' if carry else ''}={v}")
            carry = v // 10
        p = big * d * 10 ** j
        if len(small_digits) > 1:
            steps.append(f"{big}*{d}{'0' * j}={p}")
        partials.append(p)
    if len(partials) > 1:
        assert len(partials) == 2, "множитель не длиннее двух цифр"
        steps.append(f"{partials[0]}+{partials[1]}")
        steps += _add_columns(partials[0], partials[1])
    result = str(a * b)
    return steps + [result], result


# ---------------------------------------------------------------------------
# Двучлены
# ---------------------------------------------------------------------------

Term = tuple[int, "str | None"]   # (коэффициент, переменная или None для числа)


def fmt_term(coef: int, var: str | None, first: bool) -> str:
    if var is None:
        s = str(abs(coef))
    else:
        s = var if abs(coef) == 1 else f"{abs(coef)}{var}"
    if coef < 0:
        return "-" + s
    return s if first else "+" + s


def fmt_terms(terms: list[Term]) -> str:
    if not terms:
        return "0"
    return "".join(fmt_term(c, v, i == 0) for i, (c, v) in enumerate(terms))


def _paren_if_negative(coef: int, var: str | None) -> str:
    s = fmt_term(coef, var, first=True)
    return f"({s})" if coef < 0 else s


def collect_like_terms(terms: list[Term]) -> tuple[list[str], list[Term]]:
    """Приведение подобных: шаги «2x+x=3x», «3-1=2». Сначала переменные
    (в порядке появления), потом свободный член."""
    groups: dict[str | None, list[int]] = {}
    for c, v in terms:
        groups.setdefault(v, []).append(c)
    keys = [k for k in groups if k is not None] + ([None] if None in groups else [])
    steps, result = [], []
    for k in keys:
        cs = groups[k]
        total = sum(cs)
        if len(cs) > 1:
            lhs = fmt_terms([(c, k) for c in cs])
            rhs = fmt_terms([(total, k)]) if total else "0"
            steps.append(f"{lhs}={rhs}")
        if total:
            result.append((total, k))
    return steps, result


def binom_trace(b1: list[Term], op: str, b2: list[Term]) -> tuple[str, list[str], str]:
    condition = f"({fmt_terms(b1)}){op}({fmt_terms(b2)})"
    opened = b1 + (b2 if op == "+" else [(-c, v) for c, v in b2])
    collect_steps, result = collect_like_terms(opened)
    answer = fmt_terms(result)
    return condition, [fmt_terms(opened)] + collect_steps + [answer], answer


def scalar_trace(k: int, b: list[Term], form: str) -> tuple[str, list[str], str]:
    """form: 'k(B)' | 'k*(B)' | '(B)*k'. При k=-1 всегда «-(B)»."""
    inner = fmt_terms(b)
    if k == -1:
        condition = f"-({inner})"
    elif form == "k(B)":
        condition = f"{k}({inner})"
    elif form == "k*(B)":
        condition = f"{k}*({inner})"
    else:
        condition = f"({inner})*{k if k > 0 else f'({k})'}"
    steps, products = [], []
    for c, v in b:
        p = (k * c, v)
        steps.append(f"{k}*{_paren_if_negative(c, v)}={fmt_term(*p, first=True)}")
        products.append(p)
    answer = fmt_terms(products)
    return condition, steps + [answer], answer


# ---------------------------------------------------------------------------
# Генератор
# ---------------------------------------------------------------------------

def add_spaces(expr: str) -> str:
    """«(2x+3)-(x-1)» → «(2x + 3) - (x - 1)». Унарный минус не трогаем."""
    out, prev = [], ""
    for ch in expr:
        if ch in "+-*" and prev and (prev.isalnum() or prev == ")"):
            out.append(f" {ch} ")
        else:
            out.append(ch)
        prev = ch
    return "".join(out)


class ProblemGenerator:
    def __init__(self, seed: int | None = None, task_weights: dict[str, float] | None = None,
                 space_prob: float = 0.3):
        self.rng = random.Random(seed)
        self.weights = dict(task_weights or DEFAULT_TASK_WEIGHTS)
        self.space_prob = space_prob
        self._tasks = list(self.weights)
        self._w = [self.weights[t] for t in self._tasks]

    # --- примитивы -------------------------------------------------------
    def _num(self, max_digits: int) -> int:
        nd = self.rng.randint(1, max_digits)
        lo = 0 if nd == 1 else 10 ** (nd - 1)
        return self.rng.randint(lo, 10 ** nd - 1)

    def _coef(self, lo: int = 1, hi: int = 9, pos_prob: float = 0.5) -> int:
        c = self.rng.randint(lo, hi)
        return c if self.rng.random() < pos_prob else -c

    def _binomial(self, v1: str, v2: str | None) -> list[Term]:
        """Двучлен: (k·v1 ± const) или (k·v1 ± m·v2)."""
        t1 = (self._coef(pos_prob=0.8), v1)
        t2 = (self._coef(1, 20 if v2 is None else 9), v2)
        return [t1, t2] if self.rng.random() < 0.85 else [t2, t1]

    # --- задачи ----------------------------------------------------------
    def make(self, task: str) -> Example:
        r = self.rng
        if task == "add":
            a, b = self._num(3), self._num(3)
            cond = f"{a}+{b}"
            steps, ans = add_trace(a, b)
        elif task == "sub":
            a, b = self._num(3), self._num(3)
            u = r.random()
            if u < 0.08:                                  # a-a
                b = a
            elif u < 0.30 and a >= 10:                    # близкие числа: 481-487, 412-487
                s = str(a)
                keep = r.randint(1, len(s) - 1)
                tail = len(s) - keep
                b = int(s[:keep] + str(r.randint(0, 10 ** tail - 1)).rjust(tail, "0"))
                if r.random() < 0.5:
                    a, b = b, a
            cond = f"{a}-{b}"
            steps, ans = sub_trace(a, b)
        elif task == "mul":
            a, b = self._num(3), self._num(2)
            if r.random() < 0.5:
                a, b = b, a
            cond = f"{a}*{b}"
            steps, ans = mul_trace(a, b)
        elif task == "binom":
            v1, v2 = r.sample(VARS, 2)
            mode = r.random()
            if mode < 0.6:          # (2x+3)±(x-1)
                b1, b2 = self._binomial(v1, None), self._binomial(v1, None)
            elif mode < 0.8:        # (2x+3y)±(x-y)
                b1, b2 = self._binomial(v1, v2), self._binomial(v1, v2)
            else:                   # (2x+3)±(y-1)
                b1, b2 = self._binomial(v1, None), self._binomial(v2, None)
            cond, steps, ans = binom_trace(b1, r.choice("+-"), b2)
        elif task == "scalar":
            v1, v2 = r.sample(VARS, 2)
            b = self._binomial(v1, v2 if r.random() < 0.2 else None)
            k = r.choice([c for c in range(-9, 10) if c not in (0, 1)])
            form = r.choices(["k(B)", "k*(B)", "(B)*k"], [0.5, 0.3, 0.2])[0]
            cond, steps, ans = scalar_trace(k, b, form)
        else:
            raise ValueError(f"неизвестный тип задачи: {task}")
        prompt = add_spaces(cond) if r.random() < self.space_prob else cond
        return Example(task, prompt, cond, tuple(steps), ans)

    def sample(self) -> Example:
        return self.make(self.rng.choices(self._tasks, self._w)[0])


# ---------------------------------------------------------------------------
# Разбор пользовательского ввода → эталонное решение (для проверки ответа модели)
# ---------------------------------------------------------------------------

_TERM_RE = re.compile(r"([+-]?)(\d*)([a-z]?)")


def parse_linear(s: str) -> list[Term] | None:
    terms: list[Term] = []
    pos = 0
    while pos < len(s):
        m = _TERM_RE.match(s, pos)
        if not m or m.end() == pos or (not m.group(2) and not m.group(3)):
            return None
        if terms and not m.group(1):
            return None
        sign = -1 if m.group(1) == "-" else 1
        var = m.group(3) or None
        if var is not None and var not in VARS:
            return None
        coef = int(m.group(2)) if m.group(2) else 1
        if coef == 0:
            return None
        terms.append((sign * coef, var))
        pos = m.end()
    return terms or None


def reference(expr: str) -> Example | None:
    """Эталонное решение для выражения из поддерживаемых классов, иначе None."""
    s = expr.replace(" ", "")
    if m := re.fullmatch(r"(\d+)([+\-*])(\d+)", s):
        a, op, b = int(m[1]), m[2], int(m[3])
        if op == "+":
            steps, ans = add_trace(a, b)
        elif op == "-":
            steps, ans = sub_trace(a, b)
        else:
            if min(len(m[1]), len(m[3])) > 2:
                return None
            steps, ans = mul_trace(a, b)
        task = {"+": "add", "-": "sub", "*": "mul"}[op]
        return Example(task, expr, f"{a}{op}{b}", tuple(steps), ans)
    if m := re.fullmatch(r"\(([^()]+)\)([+-])\(([^()]+)\)", s):
        b1, b2 = parse_linear(m[1]), parse_linear(m[3])
        if b1 and b2:
            cond, steps, ans = binom_trace(b1, m[2], b2)
            if cond == s:
                return Example("binom", expr, cond, tuple(steps), ans)
        return None
    for pattern, form in ((r"(-?\d+)\(([^()]+)\)", "k(B)"), (r"(-?\d+)\*\(([^()]+)\)", "k*(B)"),
                          (r"\(([^()]+)\)\*\(?(-?\d+)\)?", "(B)*k"), (r"(-)\(([^()]+)\)", "-(B)")):
        if m := re.fullmatch(pattern, s):
            if form == "(B)*k":
                inner, k = m[1], int(m[2])
            elif form == "-(B)":
                inner, k = m[2], -1
            else:
                k, inner = int(m[1]), m[2]
            b = parse_linear(inner)
            if b and k not in (0, 1):
                cond, steps, ans = scalar_trace(k, b, form)
                if cond == s:
                    return Example("scalar", expr, cond, tuple(steps), ans)
            return None
    return None
