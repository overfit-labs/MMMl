"""Уравнения и системы с пошаговым решением.

Ответ записывается как «условие∴решение»: корни через «;» по возрастанию
(«x=2;x=3»), нет корней — «x∈∅», любое число — «x∈ℝ». Числа точные: дроби
«7/2» и радикалы «(5-√13)/2».

    lin_eq    — линейные, в т.ч. со скобками: 3(x+2)+4=2(x-1)
    quad_eq   — квадратные: полные (через D), неполные, в виде произведения
    frac_eq   — дробно-рациональные с ОДЗ: (2x+1)/(x-3)=5, (x^2-x-6)/(x-3)=0
    abs_eq    — с модулем: |2x-3|=5
    sys2      — системы 2×2 (метод Крамера)
    sys3      — системы 3×3 (метод Крамера)
"""

from __future__ import annotations

import math
import random
from fractions import Fraction

import sympy as sp

from .data import Example, Term, fmt_term, fmt_terms
from .notation import fmt


def _num(v) -> str:
    """Число (int / Fraction / sympy) в записи MMMl."""
    if isinstance(v, Fraction):
        v = sp.Rational(v.numerator, v.denominator)
    return fmt(sp.sympify(v))


def _p(v) -> str:
    """Число в скобках, если оно отрицательное: «(-3)»."""
    s = _num(v)
    return f"({s})" if s.startswith("-") else s


def _nz(rng: random.Random, lo: int, hi: int) -> int:
    while True:
        v = rng.randint(lo, hi)
        if v:
            return v


def _roots_answer(var: str, roots: list) -> str:
    if not roots:
        return f"{var}∈∅"
    roots = sorted(set(roots), key=lambda r: float(sp.N(r)))
    return ";".join(f"{var}={_num(r)}" for r in roots)


# ---------------------------------------------------------------------------
# линейные
# ---------------------------------------------------------------------------

Item = tuple  # ("t", coef, var) — член; ("g", mult, [terms]) — mult·(скобка)


def _side_str(items: list[Item]) -> str:
    out = ""
    for i, it in enumerate(items):
        if it[0] == "t":
            out += fmt_term(it[1], it[2], first=(i == 0))
        else:
            _, m, terms = it
            inner = fmt_terms(terms)
            s = f"({inner})" if m == 1 else (f"-({inner})" if m == -1 else f"{m}({inner})")
            out += ("+" + s) if (i > 0 and m > 0) else s
    return out or "0"


def _expand(items: list[Item]) -> list[Term]:
    out: list[Term] = []
    for it in items:
        if it[0] == "t":
            out.append((it[1], it[2]))
        else:
            out.extend((it[1] * c, v) for c, v in it[2])
    return out


def solve_linear_steps(L: list[Term], R: list[Term], var: str, steps: list[str], last: str) -> list:
    """Шаги решения линейного уравнения L=R (уже без скобок). Возвращает корни
    ([] — нет корней, None — любое число)."""
    xs = [(c, v) for c, v in L if v] + [(-c, v) for c, v in R if v]
    cs = [(c, None) for c, v in R if not v and c] + [(-c, None) for c, v in L if not v and c]
    moved = f"{fmt_terms(xs) if xs else '0'}={fmt_terms(cs)}"
    if moved != last:
        steps.append(moved)
        last = moved
    k = sum(c for c, _ in xs)
    m = sum(c for c, _ in cs)
    combined = f"{fmt_terms([(k, var)]) if k else '0' + var}={m}"
    if combined != last:
        steps.append(combined)
    if k == 0:
        return None if m == 0 else []
    if k != 1:
        steps.append(f"{var}={m}/{_p(k)}")
        val = Fraction(m, k)
        if f"{var}={_num(val)}" != steps[-1]:
            steps.append(f"{var}={_num(val)}")
        return [val]
    return [Fraction(m)]


def lin_eq(rng: random.Random) -> Example:
    var = rng.choice("xxxxyzabt")
    form = rng.random()
    if form < 0.3:        # ax+b=c
        lhs = [("t", _nz(rng, -12, 12), var), ("t", _nz(rng, -20, 20), None)]
        rhs = [("t", rng.randint(-30, 30), None)]
    elif form < 0.6:      # ax+b=cx+d
        lhs = [("t", _nz(rng, -12, 12), var), ("t", _nz(rng, -20, 20), None)]
        rhs = [("t", _nz(rng, -12, 12), var), ("t", _nz(rng, -20, 20), None)]
        if rng.random() < 0.3:
            rhs.reverse()
    else:                 # со скобками
        def group():
            return ("g", _nz(rng, -6, 6), [(_nz(rng, -5, 5) if rng.random() < 0.4 else 1, var),
                                            (_nz(rng, -9, 9), None)])
        lhs = [group()] + ([("t", _nz(rng, -15, 15), None)] if rng.random() < 0.6 else [])
        rhs = [group()] if rng.random() < 0.5 else [("t", _nz(rng, -9, 9), var), ("t", rng.randint(-20, 20), None)]
    cond = f"{_side_str(lhs)}={_side_str(rhs)}"
    steps: list[str] = []
    L, R = _expand(lhs), _expand(rhs)
    last = cond
    if any(it[0] == "g" for it in lhs + rhs):
        last = f"{fmt_terms(L)}={fmt_terms(R)}"
        steps.append(last)
    roots = solve_linear_steps(L, R, var, steps, last)
    ans = f"{var}∈ℝ" if roots is None else _roots_answer(var, roots)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("lin_eq", cond, cond, tuple(steps), ans, kind="eq", check="roots")


# ---------------------------------------------------------------------------
# квадратные
# ---------------------------------------------------------------------------

def _poly_str(a: int, b: int, c: int, var: str) -> str:
    terms = [(a, f"{var}^2"), (b, var), (c, None)]
    return fmt_terms([(k, v) for k, v in terms if k]) or "0"


def _sqrt_parts(D: int) -> tuple[int, int]:
    """√D = m√n, n свободно от квадратов."""
    m, n = 1, D
    f = 2
    while f * f <= n:
        while n % (f * f) == 0:
            n //= f * f
            m *= f
        f += 1
    return m, n


def solve_quadratic_steps(a: int, b: int, c: int, var: str, steps: list[str]) -> list:
    """Шаги для ax^2+bx+c=0 (a≠0). Возвращает список корней (sympy)."""
    if a < 0:
        a, b, c = -a, -b, -c
        steps.append(f"{_poly_str(a, b, c, var)}=0")
    if c == 0 and b == 0:                        # ax^2=0
        steps.append(f"{var}=0")
        return [sp.Integer(0)]
    if c == 0:                                   # x(ax+b)=0
        steps.append(f"{var}({fmt_terms([(a, var), (b, None)] if b else [(a, var)])})=0")
        steps.append(f"{var}=0")
        if b == 0:
            return [sp.Integer(0)]
        steps.append(f"{fmt_terms([(a, var), (b, None)])}=0")
        r = sp.Rational(-b, a)
        steps.append(f"{var}={_num(r)}")
        return [sp.Integer(0), r]
    if b == 0:                                   # ax^2+c=0
        v = sp.Rational(-c, a)
        steps.append(f"{var}^2={_num(v)}")
        if v < 0:
            steps.append(f"{_num(v)}<0")
            return []
        r = sp.sqrt(v)
        steps.append(f"{var}=±{_num(r)}")
        return [-r, r]
    steps.append(f"a={a};b={b};c={c}")
    D = b * b - 4 * a * c
    four_ac = 4 * a * c
    steps.append(f"Δ=b^2-4ac={_p(b)}^2-4*{a}*{_p(c)}={b * b}{'-' if four_ac >= 0 else '+'}{abs(four_ac)}={D}")
    if D < 0:
        steps.append("Δ<0")
        return []
    if D == 0:
        r = sp.Rational(-b, 2 * a)
        steps.append(f"{var}=-b/(2a)={-b}/{2 * a}")
        if f"{var}={_num(r)}" != steps[-1]:
            steps.append(f"{var}={_num(r)}")
        return [r]
    m, n = _sqrt_parts(D)
    sq = sp.sqrt(D)
    steps.append(f"√Δ={_num(sq)}" if n > 1 else f"√Δ={m}")
    steps.append(f"{var}=(-b±√Δ)/(2a)=({-b}±{_num(sq)})/{2 * a}")
    if n == 1:
        r1, r2 = sp.Rational(-b - m, 2 * a), sp.Rational(-b + m, 2 * a)
        steps.append(f"{var}=({-b}-{m})/{2 * a}={_num(r1)}")
        steps.append(f"{var}=({-b}+{m})/{2 * a}={_num(r2)}")
        return [r1, r2]
    # иррациональные корни: (p±m√n)/q с сокращением
    p, q = -b, 2 * a
    g = math.gcd(math.gcd(abs(p), m), q)
    p, mm, q = p // g, m // g, q // g
    rad = f"√{n}" if mm == 1 else f"{mm}√{n}"
    if g > 1:
        steps.append(f"{var}={'' if q == 1 else '('}{p if p else ''}±{rad}{'' if q == 1 else f')/{q}'}")
    return [(-b - sq) / (2 * a), (-b + sq) / (2 * a)]


def _irr_root_str(p: int, mm: int, n: int, q: int, sign: str) -> str:
    rad = f"√{n}" if mm == 1 else f"{mm}√{n}"
    head = f"{p}{sign}{rad}" if p else (rad if sign == "+" else f"-{rad}")
    return head if q == 1 else f"({head})/{q}"


def _quad_answer(var: str, a: int, b: int, c: int, roots: list) -> str:
    """Корни по возрастанию; иррациональные — в виде (p±m√n)/q."""
    if not roots:
        return f"{var}∈∅"
    if all(r.is_rational for r in roots):
        return _roots_answer(var, roots)
    if b == 0:      # x=±√v
        r = sp.sqrt(sp.Rational(-c, a))
        return f"{var}=-{_num(r)};{var}={_num(r)}"
    if a < 0:
        a, b, c = -a, -b, -c
    D = b * b - 4 * a * c
    m, n = _sqrt_parts(D)
    p, q = -b, 2 * a
    g = math.gcd(math.gcd(abs(p), m), q)
    p, mm, q = p // g, m // g, q // g
    return f"{var}={_irr_root_str(p, mm, n, q, '-')};{var}={_irr_root_str(p, mm, n, q, '+')}"


def quad_eq(rng: random.Random) -> Example:
    var = rng.choice("xxxxxyzt")
    mode = rng.random()
    if mode < 0.45:            # целые корни
        r1, r2 = rng.randint(-12, 12), rng.randint(-12, 12)
        k = rng.choice([1, 1, 1, 1, 2, 3, -1, -2])
        a, b, c = k, -k * (r1 + r2), k * r1 * r2
    elif mode < 0.6:           # рациональные корни: (px-q)(rx-s)
        p_, q_ = rng.randint(2, 4), _nz(rng, -7, 7)
        r_, s_ = rng.randint(1, 3), _nz(rng, -7, 7)
        a, b, c = p_ * r_, -(p_ * s_ + q_ * r_), q_ * s_
    elif mode < 0.75:          # иррациональные
        a = rng.choice([1, 1, 2])
        b, c = _nz(rng, -10, 10), _nz(rng, -12, 12)
        while b * b - 4 * a * c <= 0 or math.isqrt(b * b - 4 * a * c) ** 2 == b * b - 4 * a * c:
            b, c = _nz(rng, -10, 10), _nz(rng, -12, 12)
    elif mode < 0.85:          # без корней или с одним
        if rng.random() < 0.5:
            r = rng.randint(-9, 9)
            a, b, c = 1, -2 * r, r * r
        else:
            a, b = rng.choice([1, 2]), rng.randint(-6, 6)
            c = (b * b) // (4 * a) + rng.randint(1, 10)
    else:                      # неполные
        a = rng.choice([1, 1, 2, 3, -1])
        if rng.random() < 0.5:
            b, c = _nz(rng, -12, 12), 0
        else:
            b, c = 0, -a * rng.choice([1, 4, 9, 16, 25, 36, 49, 2, 3, 5, -4])
    steps: list[str] = []
    form = rng.random()
    if form < 0.15 and mode < 0.45 and r1 != r2:      # (x-r1)(x-r2)=0
        f1 = f"({fmt_terms([(1, var), (-r1, None)])})" if r1 else var
        f2 = f"({fmt_terms([(1, var), (-r2, None)])})" if r2 else var
        cond = f"{'' if k == 1 else ('-' if k == -1 else k)}{f1}{f2}=0"
        roots = []
        for r, f in ((r1, f1), (r2, f2)):
            if r:
                steps.append(f"{f.strip('()')}=0")
            steps.append(f"{var}={r}")
            roots.append(sp.Integer(r))
    else:
        if form < 0.4 and b and c:                     # не в стандартном виде: ax^2+bx=-c
            cond = f"{fmt_terms([(a, f'{var}^2'), (b, var)])}={-c}"
            steps.append(f"{_poly_str(a, b, c, var)}=0")
        elif form < 0.55 and b and c:                  # ax^2=-bx-c
            cond = f"{fmt_terms([(a, f'{var}^2')])}={fmt_terms([(-b, var), (-c, None)])}"
            steps.append(f"{_poly_str(a, b, c, var)}=0")
        else:
            cond = f"{_poly_str(a, b, c, var)}=0"
        roots = solve_quadratic_steps(a, b, c, var, steps)
    ans = _quad_answer(var, a, b, c, roots)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("quad_eq", cond, cond, tuple(steps), ans, kind="eq", check="roots")


# ---------------------------------------------------------------------------
# дробно-рациональные
# ---------------------------------------------------------------------------

def frac_eq(rng: random.Random) -> Example:
    var = "x"
    steps: list[str] = []
    if rng.random() < 0.55:    # (px+q)/(rx+s)=k
        p, q = _nz(rng, -6, 6), _nz(rng, -12, 12)
        r, s = rng.choice([1, 1, 1, 2, -1]), _nz(rng, -9, 9)
        k = _nz(rng, -6, 6)
        num, den = fmt_terms([(p, var), (q, None)]), fmt_terms([(r, var), (s, None)])
        cond = f"({num})/({den})={k}"
        excl = Fraction(-s, r)
        steps.append(f"{den}≠0")
        steps.append(f"{var}≠{_num(excl)}")
        cross = f"{num}={k}({den})"
        steps.append(cross)
        L, R = [(p, var), (q, None)], [(k * r, var), (k * s, None)]
        last = f"{num}={fmt_terms(R)}"
        steps.append(last)
        roots = solve_linear_steps(L, R, var, steps, last)
        if roots is None:          # тождество: все x из ОДЗ — такого не генерируем
            return frac_eq(rng)
        roots = [sp.Rational(v.numerator, v.denominator) for v in roots]
        good = [v for v in roots if v != sp.Rational(excl.numerator, excl.denominator)]
        if len(good) < len(roots):
            steps.append(f"{var}≠{_num(excl)}")
    else:                      # (x^2+bx+c)/(x-r)=0, r иногда совпадает с корнем числителя
        r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
        while r1 == r2 == 0:
            r2 = rng.randint(-9, 9)
        b, c = -(r1 + r2), r1 * r2
        rr = rng.choice([r1, r2, rng.randint(-9, 9)])
        den = fmt_terms([(1, var), (-rr, None)]) if rr else var
        cond = f"({_poly_str(1, b, c, var)})/({den})=0" if rr else f"({_poly_str(1, b, c, var)})/{var}=0"
        steps.append(f"{den}≠0")
        if rr:
            steps.append(f"{var}≠{rr}")
        steps.append(f"{_poly_str(1, b, c, var)}=0")
        roots = solve_quadratic_steps(1, b, c, var, steps)
        good = [v for v in roots if v != rr]
        if len(good) < len(set(roots)):
            steps.append(f"{var}≠{rr}")
    ans = _roots_answer(var, good)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("frac_eq", cond, cond, tuple(steps), ans, kind="eq", check="roots")


# ---------------------------------------------------------------------------
# модуль
# ---------------------------------------------------------------------------

def abs_eq(rng: random.Random) -> Example:
    var = rng.choice("xxxy")
    a, b = rng.choice([1, 1, 2, 3, -1, -2]), _nz(rng, -12, 12)
    c = rng.choice([rng.randint(1, 15)] * 4 + [0, -rng.randint(1, 9)])
    inner = fmt_terms([(a, var), (b, None)])
    cond = f"|{inner}|={c}"
    steps: list[str] = []
    if c < 0:
        steps.append(f"{c}<0")
        roots = []
    else:
        roots = []
        for rhs in ([c, -c] if c else [0]):
            steps.append(f"{inner}={rhs}")
            last = steps[-1]
            roots += solve_linear_steps([(a, var), (b, None)], [(rhs, None)], var, steps, last)
        roots = [sp.Rational(v.numerator, v.denominator) for v in roots]
    ans = _roots_answer(var, roots)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("abs_eq", cond, cond, tuple(steps), ans, kind="eq", check="roots")


# ---------------------------------------------------------------------------
# системы (метод Крамера)
# ---------------------------------------------------------------------------

def _det2(a: int, b: int, c: int, d: int) -> tuple[str, int]:
    """|a b; c d| = a*d-c*b: запись вычисления и значение."""
    ad, cb = a * d, c * b
    return f"{_p(a)}*{_p(d)}-{_p(c)}*{_p(b)}={ad}{'-' if cb >= 0 else '+'}{abs(cb)}", ad - cb


def _eq_str(coefs: list[int], names: str, rhs: int) -> str:
    return f"{fmt_terms([(k, v) for k, v in zip(coefs, names) if k])}={rhs}"


def sys2(rng: random.Random) -> Example:
    names = rng.choice(["xy", "xy", "xy", "ab"])
    while True:
        a1, b1, a2, b2 = (_nz(rng, -9, 9) for _ in range(4))
        if a1 * b2 - a2 * b1:
            break
    x0, y0 = rng.randint(-9, 9), rng.randint(-9, 9)
    c1, c2 = a1 * x0 + b1 * y0, a2 * x0 + b2 * y0
    u, v = names
    cond = "{" + _eq_str([a1, b1], names, c1) + ";" + _eq_str([a2, b2], names, c2) + "}"
    d, D = _det2(a1, b1, a2, b2)
    dx, Dx = _det2(c1, b1, c2, b2)
    dy, Dy = _det2(a1, c1, a2, c2)
    steps = [f"Δ={d}={D}", f"Δ{u}={dx}={Dx}", f"Δ{v}={dy}={Dy}",
             f"{u}=Δ{u}/Δ={Dx}/{_p(D)}={x0}", f"{v}=Δ{v}/Δ={Dy}/{_p(D)}={y0}"]
    ans = f"{u}={x0};{v}={y0}"
    steps.append(ans)
    return Example("sys2", cond, cond, tuple(steps), ans, kind="eq", check="system")


def _det3(m: list[list[int]]) -> tuple[str, int]:
    (a, b, c), (d, e, f), (g, h, i) = m
    m1, m2, m3 = e * i - f * h, d * i - f * g, d * h - e * g
    val = a * m1 - b * m2 + c * m3
    s = (f"{_p(a)}*({_p(e)}*{_p(i)}-{_p(f)}*{_p(h)})-{_p(b)}*({_p(d)}*{_p(i)}-{_p(f)}*{_p(g)})"
         f"+{_p(c)}*({_p(d)}*{_p(h)}-{_p(e)}*{_p(g)})"
         f"={_p(a)}*{_p(m1)}-{_p(b)}*{_p(m2)}+{_p(c)}*{_p(m3)}={val}")
    return s, val


def sys3(rng: random.Random) -> Example:
    names = "xyz"
    while True:
        A = [[rng.randint(-4, 4) for _ in range(3)] for _ in range(3)]
        if all(any(row) for row in A) and _det3(A)[1]:
            break
    sol = [rng.randint(-5, 5) for _ in range(3)]
    rhs = [sum(a * s for a, s in zip(row, sol)) for row in A]
    cond = "{" + ";".join(_eq_str(row, names, r) for row, r in zip(A, rhs)) + "}"
    d, D = _det3(A)
    steps = [f"Δ={d}"]
    vals = []
    for j, name in enumerate(names):
        Aj = [[rhs[i] if k == j else A[i][k] for k in range(3)] for i in range(3)]
        dj, Dj = _det3(Aj)
        steps.append(f"Δ{name}={dj}")
        vals.append(Dj)
    for name, Dj, s in zip(names, vals, sol):
        steps.append(f"{name}=Δ{name}/Δ={Dj}/{_p(D)}={s}")
    ans = ";".join(f"{n}={s}" for n, s in zip(names, sol))
    steps.append(ans)
    return Example("sys3", cond, cond, tuple(steps), ans, kind="eq", check="system")


GENERATORS = {
    "lin_eq": lin_eq,
    "quad_eq": quad_eq,
    "frac_eq": frac_eq,
    "abs_eq": abs_eq,
    "sys2": sys2,
    "sys3": sys3,
}
