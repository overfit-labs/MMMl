"""Запись MMMl ↔ SymPy.

* `fmt(expr)` — каноническая печать выражения SymPy в записи MMMl:
  коэффициент пишется слитно («3x^2», «2sin(x)», «3(x+1)»), остальные множители —
  через «*» («x*sin(x)»), скобки перед скобкой опускаются («(x-3)(x+3)»),
  степень «^», корень «√», дроби «3x/2», «1/(x+1)», функции sin cos tg ctg arcsin
  arccos arctg ln, модуль «|x|», числа π и e.
* `parse(s)` — разбор записи MMMl обратно в SymPy (для проверки ответов модели).
* `equivalent(...)` — сравнение ответа с эталоном: выражения, первообразные (с точностью
  до константы), корни уравнений, решения систем.
"""

from __future__ import annotations

import random

import sympy as sp

from .tokenizer import MathTokenizer

FUNC_NAMES = {sp.sin: "sin", sp.cos: "cos", sp.tan: "tg", sp.cot: "ctg", sp.asin: "arcsin",
              sp.acos: "arccos", sp.atan: "arctg", sp.log: "ln"}

X, Y, Z, T, K = sp.symbols("x y z t k")
A_, B_, C_ = sp.symbols("a b c")
SYMBOLS = {s.name: s for s in (X, Y, Z, T, K, A_, B_, C_)}


# ---------------------------------------------------------------------------
# печать
# ---------------------------------------------------------------------------

def _atomic(e) -> bool:
    """Можно ли писать без скобок как основание степени / аргумент корня."""
    return (e.is_Symbol or (e.is_Integer and e >= 0) or e in (sp.pi, sp.E)
            or isinstance(e, tuple(FUNC_NAMES)) or isinstance(e, sp.Abs))


def fmt(e) -> str:
    e = sp.sympify(e)
    if e is sp.pi:
        return "π"
    if e is sp.E:
        return "e"
    if e is sp.oo:
        return "∞"
    if e is sp.S.NegativeInfinity:
        return "-∞"
    if e.is_Integer:
        return str(int(e))
    if e.is_Rational:
        return f"{e.p}/{e.q}"
    if e.is_Symbol:
        return e.name
    if isinstance(e, sp.Add):
        terms = e.as_ordered_terms()
        out = fmt(terms[0])
        for t in terms[1:]:
            out += "-" + fmt(-t) if t.could_extract_minus_sign() else "+" + fmt(t)
        return out
    if isinstance(e, sp.Mul):
        return _fmt_mul(e)
    if isinstance(e, sp.Pow):
        return _fmt_pow(e)
    if isinstance(e, sp.exp):
        return "e^" + _exp_str(e.args[0])
    if isinstance(e, sp.Abs):
        return "|" + fmt(e.args[0]) + "|"
    for f, name in FUNC_NAMES.items():
        if isinstance(e, f):
            return f"{name}({fmt(e.args[0])})"
    raise ValueError(f"не умею печатать {e!r}")


def _exp_str(ex) -> str:
    if (ex.is_Integer and ex >= 0) or ex.is_Symbol:
        return fmt(ex)
    return "(" + fmt(ex) + ")"


def _frac(num, den) -> str:
    n = fmt(num)
    if isinstance(num, sp.Add):
        n = f"({n})"
    d = fmt(den)
    if isinstance(den, (sp.Add, sp.Mul)) or (den.is_Rational and not den.is_Integer):
        d = f"({d})"
    return f"{n}/{d}"


def _fmt_mul(e) -> str:
    if e.could_extract_minus_sign():
        inner = -e
        s = fmt(inner)
        return "-" + (f"({s})" if isinstance(inner, sp.Add) else s)
    num, den = sp.fraction(e)
    if den != 1:
        return _frac(num, den)
    c, rest = e.as_coeff_Mul()
    out, prev_coef = "", False
    if c != 1:
        out, prev_coef = fmt(c), True
    for f in rest.as_ordered_factors():
        s = fmt(f)
        if isinstance(f, sp.Add):
            s = f"({s})"
        if not out:
            out = s
        elif s.startswith("(") or (prev_coef and not (s[0].isdigit() or s[0] == "-")):
            out += s
        else:
            out += "*" + s
        prev_coef = False
    return out


def _fmt_pow(e) -> str:
    b, ex = e.as_base_exp()
    if ex.is_negative:
        return _frac(sp.Integer(1), b ** (-ex))
    if ex == sp.Rational(1, 2):
        return "√" + (fmt(b) if (b.is_Symbol or (b.is_Integer and b > 0)) else f"({fmt(b)})")
    if b is sp.E:
        return "e^" + _exp_str(ex)
    bs = fmt(b) if _atomic(b) else f"({fmt(b)})"
    return f"{bs}^{_exp_str(ex)}"


# ---------------------------------------------------------------------------
# разбор
# ---------------------------------------------------------------------------

_TOK = MathTokenizer()
_PY_NAMES = {"π": "pi", "∞": "oo", "tg": "tan", "ctg": "cot", "arcsin": "asin", "arccos": "acos",
             "arctg": "atan", "ln": "log", "^": "**", "e": "E", "√": "sqrt"}


def _group_end(toks: list[str], i: int) -> int:
    """toks[i] == '(' → индекс парной ')'."""
    depth = 0
    for j in range(i, len(toks)):
        depth += toks[j] == "("
        depth -= toks[j] == ")"
        if depth == 0:
            return j
    raise ValueError("незакрытая скобка")


def _to_python(toks: list[str]) -> str:
    out, i, abs_open = [], 0, False
    while i < len(toks):
        t = toks[i]
        if t == "log" and i + 1 < len(toks) and toks[i + 1] == "_":
            # log_b(arg) → log((arg), (b))
            j = i + 2
            if toks[j] == "(":
                k = _group_end(toks, j)
                base, j = toks[j + 1:k], k + 1
            else:
                base = []
                while toks[j] != "(":
                    base.append(toks[j])
                    j += 1
            k = _group_end(toks, j)
            out.append(f"log(({_to_python(toks[j + 1:k])}), ({_to_python(base)}))")
            i = k + 1
            continue
        if t == "√" and i + 1 < len(toks) and toks[i + 1] != "(":
            # √12, √x → sqrt(12); число может состоять из нескольких цифр
            j = i + 1
            while j < len(toks) and toks[j].isdigit():
                j += 1
            j = max(j, i + 2)
            out.append(f"sqrt({''.join(toks[i + 1:j])})")
            i = j
            continue
        if t == "|":
            out.append(")" if abs_open else "Abs(")
            abs_open = not abs_open
        else:
            out.append(_PY_NAMES.get(t, t))
        i += 1
    # пробелы между токенами: «2 x» и «x (x+1)» SymPy понимает как умножение
    s = ""
    for a in out:
        digits = s and (s[-1].isdigit() or s[-1] == ".") and (a[0].isdigit() or a[0] == ".")
        if s and not digits and (s[-1].isalnum() or s[-1] in ")") and (a[0].isalnum() or a[0] in "("):
            s += " "
        s += a
    return s


def parse(s: str, evaluate: bool = True):
    from sympy.parsing.sympy_parser import (implicit_multiplication_application, parse_expr,
                                            standard_transformations)
    toks = [_TOK.vocab[i] for i in _TOK.tokenize(MathTokenizer.normalize(s.replace(" ", "")))]
    code = _to_python(toks)
    local = {**SYMBOLS, "E": sp.E, "pi": sp.pi, "oo": sp.oo, "C": sp.Symbol("C"), "Abs": sp.Abs,
             "sqrt": sp.sqrt, "log": sp.log, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot,
             "asin": sp.asin, "acos": sp.acos, "atan": sp.atan}
    return parse_expr(code, local_dict=local, global_dict={"Integer": sp.Integer, "Float": sp.Float, "Mul": sp.Mul, "Add": sp.Add, "Pow": sp.Pow,
                                                            "Rational": sp.Rational, "Symbol": sp.Symbol},
                      transformations=standard_transformations + (implicit_multiplication_application,),
                      evaluate=evaluate)


# ---------------------------------------------------------------------------
# сравнение ответов
# ---------------------------------------------------------------------------

def _numeric_equal(a, b, symbols, trials: int = 6, seed: int = 0) -> bool:
    rng = random.Random(seed)
    ok = 0
    for _ in range(trials * 3):
        point = {s: sp.Rational(rng.randint(-40, 40), rng.randint(5, 13)) for s in symbols}
        try:
            va, vb = complex(sp.N(a.subs(point))), complex(sp.N(b.subs(point)))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if any(map(lambda v: v != v or abs(v) == float("inf"), (va, vb))):
            continue
        if abs(va - vb) > 1e-7 * max(1.0, abs(va), abs(vb)):
            return False
        ok += 1
        if ok >= trials:
            return True
    return ok > 0


def same_expr(a, b) -> bool:
    a, b = sp.sympify(a), sp.sympify(b)
    syms = sorted(a.free_symbols | b.free_symbols, key=lambda s: s.name)
    if not syms:
        return abs(complex(sp.N(a - b))) < 1e-9
    return _numeric_equal(a, b, syms)


def parse_solutions(s: str) -> dict | None:
    """«x=2;x=3» → {'x': [2, 3]}, «x∈∅» → {'x': []}, «x∈ℝ» → {'x': 'R'}."""
    out: dict = {}
    for part in s.split(";"):
        if "∈" in part:
            var, rest = part.split("∈", 1)
            out[var] = [] if rest == "∅" else ("R" if rest == "ℝ" else None)
            if out[var] is None:
                return None
        elif "=" in part:
            var, val = part.split("=", 1)
            out.setdefault(var, []).append(parse(val))
        else:
            return None
    return out


def equivalent(answer: str, reference: str, check: str, variable: str = "x") -> bool:
    """Ответ модели эквивалентен эталону?

    check: exact — совпадение строк; expr — равенство выражений; antiderivative — первообразные
    (равны производные); roots — множество корней; system — решения системы."""
    if answer == reference:
        return True
    if check == "exact":
        return False
    try:
        if check == "factor":
            return is_factored(answer) and same_expr(parse(answer), parse(reference))
        if check == "expr":
            return same_expr(parse(answer), parse(reference))
        if check == "antiderivative":
            v = SYMBOLS[variable]
            noabs = lambda e: e.replace(sp.Abs, lambda t: t)      # (ln|x|)' = 1/x
            return same_expr(sp.diff(noabs(parse(answer)), v), sp.diff(noabs(parse(reference)), v))
        if check in ("roots", "system"):
            a, r = parse_solutions(answer), parse_solutions(reference)
            if a is None or r is None or set(a) != set(r):
                return False
            for var in r:
                ra, rr = a[var], r[var]
                if isinstance(rr, str) or isinstance(ra, str):
                    if ra != rr:
                        return False
                    continue
                if len(ra) != len(rr):
                    return False
                rest = list(ra)
                for v in rr:
                    hit = next((u for u in rest if same_expr(u, v)), None)
                    if hit is None:
                        return False
                    rest.remove(hit)
            return True
    except Exception:
        return False
    return False




def is_factored(answer: str) -> bool:
    """Ответ записан произведением (для задач на разложение на множители)."""
    try:
        e = parse(answer, evaluate=False)          # иначе SymPy раскроет 5(x+1) в 5x+5
    except Exception:
        return False
    return isinstance(e, (sp.Mul, sp.Pow)) or (e.could_extract_minus_sign() and isinstance(-e, (sp.Mul, sp.Pow)))
