"""Преобразования выражений с пошаговым решением (ответ «условие=результат»).

    powers    — свойства степеней: x^3*x^5, (2x^3)^2, 12x^7/(4x^3), 2^(-3), 3^4
    expand    — раскрытие скобок: (2x+3)(x-4), (x-5)^2, (x+2)^3, (x-3)(x+3), (x+2)(x^2-3x+1)
    polyops   — сложение и вычитание многочленов
    factor    — разложение на множители: общий множитель, разность квадратов,
                полный квадрат, трёхчлен через корни
    fractions — алгебраические дроби: сокращение, сумма и разность
"""

from __future__ import annotations

import math
import random

import sympy as sp

from .data import Example
from .equations import _nz, solve_quadratic_steps
from .notation import fmt

x = sp.Symbol("x")


def _par(e) -> str:
    """Множитель в произведении: отрицательные и суммы — в скобках."""
    s = fmt(e)
    return f"({s})" if (s.startswith("-") or isinstance(e, sp.Add)) else s


def _join(terms) -> str:
    """Сумма без приведения подобных: «2x^2-8x+3x-12»."""
    out = ""
    for i, t in enumerate(terms):
        t = sp.sympify(t)
        if i == 0:
            out = fmt(t)
        elif t.could_extract_minus_sign():
            out += "-" + fmt(-t)
        else:
            out += "+" + fmt(t)
    return out


def _poly(coefs: list[int], v=x):
    """[a, b, c] → a*v^2 + b*v + c."""
    n = len(coefs) - 1
    return sum(c * v ** (n - i) for i, c in enumerate(coefs))


def _terms(p) -> list:
    return sp.expand(p).as_ordered_terms()


# ---------------------------------------------------------------------------
# степени
# ---------------------------------------------------------------------------

def powers(rng: random.Random) -> Example:
    v = sp.Symbol(rng.choice("xxxyabt"))
    vs = v.name
    mode = rng.random()
    if mode < 0.2:                                   # численная степень
        b = rng.choice([2, 2, 3, 3, 4, 5, 6, 7, 10, -2, -3])
        n = rng.randint(2, 6 if abs(b) <= 3 else 4)
        cond = f"{_par(b)}^{n}"
        steps, acc = [], b
        for _ in range(n - 1):
            steps.append(f"{_par(acc)}*{_par(b)}={acc * b}")
            acc *= b
        ans = str(acc)
    elif mode < 0.3:                                 # отрицательная / нулевая степень
        b = rng.choice([2, 3, 4, 5, 10])
        n = rng.choice([0, -1, -2, -3])
        cond = f"{b}^({n})" if n else f"{b}^0"
        if n == 0:
            steps, ans = [f"{b}^0=1"], "1"
        else:
            val = sp.Integer(b) ** (-n)
            steps = [f"{b}^({n})=1/{b}^{-n}", f"{b}^{-n}={val}"]
            ans = f"1/{val}"
    elif mode < 0.5:                                 # произведение одночленов
        a1, a2 = rng.choice([1, 1, 2, 3, -2, 5]), rng.choice([1, 1, 3, 4, -1, 2])
        m, n = rng.randint(1, 7), rng.randint(1, 7)
        t1, t2 = a1 * v ** m, a2 * v ** n
        cond = f"{fmt(t1)}*{_par(t2)}"
        steps = [f"{_par(a1)}*{_par(a2)}*{vs}^({m}+{n})"]
        res = sp.expand(t1 * t2)
        ans = fmt(res)
        steps.append(ans)
    elif mode < 0.65:                                # частное одночленов
        a2 = rng.choice([1, 2, 3, 4])
        a1 = a2 * rng.choice([1, 2, 3, 5, -2])
        n = rng.randint(1, 5)
        m = n + rng.randint(1, 5)
        t1, t2 = a1 * v ** m, a2 * v ** n
        cond = f"{fmt(t1)}/{fmt(t2) if a2 == 1 and n == 1 else '(' + fmt(t2) + ')'}"
        steps = [f"{a1}/{a2}*{vs}^({m}-{n})" if a2 != 1 else f"{_par(a1)}*{vs}^({m}-{n})"]
        ans = fmt(sp.Rational(a1, a2) * v ** (m - n))
        steps.append(ans)
    else:                                            # степень произведения / степени
        a = rng.choice([1, 1, 2, 3, -2, -1])
        m, n = rng.randint(2, 5), rng.randint(2, 4)
        inner = a * v ** m
        cond = f"({fmt(inner)})^{n}"
        if a == 1:
            steps = [f"{vs}^({m}*{n})"]
        else:
            steps = [f"{_par(a)}^{n}*{vs}^({m}*{n})", f"{_par(a)}^{n}={a ** n}"]
        ans = fmt(sp.expand(inner ** n))
        steps.append(ans)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("powers", cond, cond, tuple(steps), ans)


# ---------------------------------------------------------------------------
# раскрытие скобок
# ---------------------------------------------------------------------------

def _linear(rng, v=x, a_choices=(1, 1, 1, 2, 3, -1, 4, 5)):
    return rng.choice(a_choices) * v + _nz(rng, -9, 9)


def expand(rng: random.Random) -> Example:
    v = sp.Symbol(rng.choice("xxxyab"))
    mode = rng.random()
    if mode < 0.35 or mode >= 0.9:                       # почленное умножение
        p1 = _linear(rng, v)
        p2 = _linear(rng, v) if mode < 0.35 else (v ** 2 + _nz(rng, -6, 6) * v + _nz(rng, -9, 9))
        t1, t2 = _terms(p1), _terms(p2)
        cond = f"({fmt(p1)})({fmt(p2)})"
        prods = [(a, b) for a in t1 for b in t2]
        steps = [_join_products(prods), _join([a * b for a, b in prods])]
        ans = fmt(sp.expand(p1 * p2))
    elif mode < 0.6:                                     # квадрат суммы / разности
        a, b = rng.choice([1, 1, 2, 3]) * v, sp.Integer(rng.randint(1, 9))
        sign = rng.choice([1, -1])
        p = a + sign * b
        cond = f"({fmt(p)})^2"
        sa = fmt(a) if a == v else f"({fmt(a)})"
        steps = [f"{sa}^2{'+' if sign > 0 else '-'}2*{fmt(a)}*{fmt(b)}+{fmt(b)}^2"]
        ans = fmt(sp.expand(p ** 2))
    elif mode < 0.75:                                    # разность квадратов
        a, b = rng.choice([1, 1, 2, 3]) * v, sp.Integer(rng.randint(1, 9))
        cond = f"({fmt(a - b)})({fmt(a + b)})" if rng.random() < 0.5 else f"({fmt(a + b)})({fmt(a - b)})"
        sa = fmt(a) if a == v else f"({fmt(a)})"
        steps = [f"{sa}^2-{fmt(b)}^2"]
        ans = fmt(sp.expand(a ** 2 - b ** 2))
    else:                                                # куб суммы / разности
        b = sp.Integer(rng.randint(1, 4)) * rng.choice([1, -1])
        p = v + b
        cond = f"({fmt(p)})^3"
        bb = _par(b)
        steps = [f"{v}^3+3*{v}^2*{bb}+3*{v}*{bb}^2+{bb}^3"]
        ans = fmt(sp.expand(p ** 3))
    if steps[-1] != ans:
        steps.append(ans)
    return Example("expand", cond, cond, tuple(steps), ans)


def _join_products(prods) -> str:
    out = ""
    for i, (a, b) in enumerate(prods):
        s = f"{fmt(a)}*{_par(b)}"
        if i == 0:
            out = s
        else:
            out += s if s.startswith("-") else "+" + s
    return out


# ---------------------------------------------------------------------------
# сложение и вычитание многочленов
# ---------------------------------------------------------------------------

def polyops(rng: random.Random) -> Example:
    v = sp.Symbol(rng.choice("xxxyab"))

    def rand_poly():
        deg = rng.randint(1, 3)
        coefs = [rng.choice([1, 2, 3, -1, -2, 4, 5])] + [rng.choice([0, _nz(rng, -9, 9)]) for _ in range(deg)]
        return _poly(coefs, v)

    p1, p2 = rand_poly(), rand_poly()
    op = rng.choice("+-")
    cond = f"({fmt(p1)}){op}({fmt(p2)})"
    t2 = _terms(p2) if op == "+" else [-t for t in _terms(p2)]
    opened = _terms(p1) + t2
    steps = [_join(opened)]
    # приведение подобных по степеням
    groups: dict = {}
    for t in opened:
        deg = sp.degree(t, v) if t.has(v) else 0
        groups.setdefault(deg, []).append(t)
    for deg in sorted(groups, reverse=True):
        ts = groups[deg]
        if len(ts) > 1:
            total = sum(ts)
            steps.append(f"{_join(ts)}={fmt(total)}")
    res = sp.expand(p1 + (p2 if op == "+" else -p2))
    ans = fmt(res)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("polyops", cond, cond, tuple(steps), ans)


# ---------------------------------------------------------------------------
# разложение на множители
# ---------------------------------------------------------------------------

def factor(rng: random.Random) -> Example:
    v = sp.Symbol(rng.choice("xxxyab"))
    vs = v.name
    mode = rng.random()
    steps: list[str] = []
    if mode < 0.25:                                      # общий множитель
        g = rng.choice([1, 2, 3, 4, 5]) * v ** rng.randint(0, 2)
        if g == 1:
            g = rng.choice([2, 3]) * v
        coefs = [rng.choice([1, 2, 3, 5, -1]), _nz(rng, -7, 7)] + ([] if rng.random() < 0.6 else [_nz(rng, -7, 7)])
        inner = _poly(coefs, v)
        if sp.Poly(inner, v).content() != 1:
            return factor(rng)
        expr = sp.expand(g * inner)
        cond = fmt(expr)
        steps.append(_common_factor_step(g, expr))
        ans = f"{fmt(g)}({fmt(inner)})"
    elif mode < 0.45:                                    # разность квадратов
        a, b = rng.choice([1, 1, 2, 3]) * v, sp.Integer(rng.randint(1, 9))
        expr = sp.expand(a ** 2 - b ** 2)
        cond = fmt(expr)
        sa = fmt(a) if a == v else f"({fmt(a)})"
        steps.append(f"{sa}^2-{fmt(b)}^2")
        ans = f"({fmt(a - b)})({fmt(a + b)})"
    elif mode < 0.6:                                     # полный квадрат
        a, b = rng.choice([1, 1, 2, 3]) * v, sp.Integer(rng.randint(1, 9)) * rng.choice([1, -1])
        expr = sp.expand((a + b) ** 2)
        cond = fmt(expr)
        sa = fmt(a) if a == v else f"({fmt(a)})"
        steps.append(f"{sa}^2{'+' if b > 0 else '-'}2*{fmt(a)}*{fmt(abs(b))}+{fmt(abs(b))}^2")
        ans = f"({fmt(a + b)})^2"
    else:                                                # трёхчлен через корни
        if rng.random() < 0.7:
            r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
            while r1 == r2:
                r2 = rng.randint(-9, 9)
            k = rng.choice([1, 1, 1, 2, -1])
            a, b, c = k, -k * (r1 + r2), k * r1 * r2
            facs = [v - r1, v - r2]
        else:                                            # (px-q)(x-r)
            p_, q_, r_ = rng.randint(2, 3), _nz(rng, -5, 5), rng.randint(-6, 6)
            while math.gcd(p_, abs(q_)) != 1:
                q_ = _nz(rng, -5, 5)
            k = 1
            a, b, c = p_, -(p_ * r_ + q_), q_ * r_
            facs = [p_ * v - q_, v - r_]
        if c == 0:
            return factor(rng)
        expr = _poly([a, b, c], v)
        cond = fmt(expr)
        roots = solve_quadratic_steps(a, b, c, vs, steps)
        roots = sorted(roots, key=float)
        steps.append(";".join(f"{vs}={fmt(r)}" for r in roots))
        steps.append(f"{fmt(a)}({vs}-{_par(roots[0])})({vs}-{_par(roots[1])})" if a not in (1, -1)
                     else f"{'-' if a == -1 else ''}({vs}-{_par(roots[0])})({vs}-{_par(roots[1])})")
        prod = sp.Mul(*facs) * k
        ans = fmt(sp.factor(prod))
    if steps and steps[-1] != ans:
        steps.append(ans)
    return Example("factor", cond, cond, tuple(steps), ans, check="factor")


def _common_factor_step(g, expr) -> str:
    """«6x^2+9x» → «3x*2x+3x*3»."""
    out = ""
    for i, t in enumerate(_terms(expr)):
        q = sp.simplify(t / g)
        s = f"{fmt(g)}*{_par(q)}"
        out += s if i == 0 else "+" + s
    return out


# ---------------------------------------------------------------------------
# алгебраические дроби
# ---------------------------------------------------------------------------

def fractions(rng: random.Random) -> Example:
    v = sp.Symbol(rng.choice("xxxab"))
    if rng.random() < 0.5:                               # сокращение
        a, b, c = rng.sample(range(-7, 8), 3)
        k = rng.choice([1, 1, 2, 3, -1])
        num = sp.expand(k * (v - a) * (v - b))
        den = sp.expand((v - a) * (v - c)) if rng.random() < 0.6 else v - a
        cond = f"({fmt(num)})/({fmt(den)})"
        fn, fd = sp.factor(num), sp.factor(den)
        steps = [f"{fmt(num)}={fmt(fn)}"]
        if isinstance(den, sp.Add) and sp.degree(den, v) > 1:
            steps.append(f"{fmt(den)}={fmt(fd)}")
        res = sp.cancel(num / den)
        steps.append(f"{_par(fn) if isinstance(fn, sp.Add) else fmt(fn)}/{_frac_den(fd)}={fmt(sp.factor(res))}")
        ans = fmt(sp.factor(res))
    else:                                                # сумма / разность
        a1, a2 = rng.randint(1, 5), rng.randint(1, 5)
        r1, r2 = rng.sample(range(-5, 6), 2)
        d1, d2 = v - r1, v - r2
        op = rng.choice("+-")
        f1, f2 = a1 / d1, a2 / d2
        cond = f"{a1}/({fmt(d1)}){op}{a2}/({fmt(d2)})" if r1 and r2 else \
            f"{a1}/{_frac_den(d1)}{op}{a2}/{_frac_den(d2)}"
        common = d1 * d2
        n1, n2 = sp.expand(a1 * d2), sp.expand(a2 * d1)
        steps = [f"{_par(n1) if isinstance(n1, sp.Add) else fmt(n1)}/({fmt(d1 * d2)}){op}"
                 f"{_par(n2) if isinstance(n2, sp.Add) else fmt(n2)}/({fmt(d1 * d2)})"]
        num = sp.expand(n1 + n2 if op == "+" else n1 - n2)
        steps.append(f"{_par(num) if isinstance(num, sp.Add) else fmt(num)}/({fmt(common)})")
        res = sp.factor(sp.together(f1 + f2 if op == "+" else f1 - f2))
        ans = fmt(res)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("fractions", cond, cond, tuple(steps), ans)


def _frac_den(d) -> str:
    s = fmt(d)
    return f"({s})" if isinstance(d, (sp.Add, sp.Mul)) else s


GENERATORS = {
    "powers": powers,
    "expand": expand,
    "polyops": polyops,
    "factor": factor,
    "fractions": fractions,
}
