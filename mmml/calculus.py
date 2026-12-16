"""Матанализ с пошаговым решением.

    deriv  — производные: (3x^2-5x)', (x^3*sin(x))', (x/(x+1))', (sin(x^2))', ((2x+1)^5)'
    integ  — интегралы: ∫(3x^2+2x)dx, ∫(cos(3x))dx, ∫(1/(2x+1))dx, по частям ∫(x*e^x)dx
    limit  — пределы: подстановка, 0/0 через разложение, x→∞, sin(kx)/x

Производная записывается как «(f)'», интеграл как «∫(f)dx», предел как «lim(x→a)(f)».
Ответ — «условие=результат», у интеграла с «+C».
"""

from __future__ import annotations

import random

import sympy as sp

from .data import Example
from .equations import _nz
from .notation import fmt

x = sp.Symbol("x")


def _par(e) -> str:
    s = fmt(e)
    return f"({s})" if (s.startswith("-") or isinstance(e, sp.Add)) else s


def _dstr(e) -> str:
    return f"({fmt(e)})'"


# ---------------------------------------------------------------------------
# производные
# ---------------------------------------------------------------------------

def canon_derivative(r, f=None):
    r = sp.sympify(r)
    if f is not None and f.is_polynomial(x) and f == sp.expand(f):
        return sp.expand(r)                     # многочлен в стандартном виде → ответ тоже
    if r.is_polynomial(x) and f is None:
        return sp.expand(r)
    if r.is_rational_function(x):
        return sp.factor(sp.together(r))
    return r


def _d(e, steps: list[str]):
    """Производная с записью шагов (правила и табличные значения)."""
    if not e.has(x):
        return sp.Integer(0)
    if e == x:
        return sp.Integer(1)
    if isinstance(e, sp.Add) and e.is_polynomial(x) and sp.degree(e, x) <= 1:
        r = sp.diff(e, x)                         # линейная функция: (2x-3)'=2
        steps.append(f"{_dstr(e)}={fmt(r)}")
        return r
    if isinstance(e, sp.Add):
        terms = e.as_ordered_terms()
        steps.append(_sum_of_derivs(terms))
        return sp.Add(*[_d(t, steps) for t in terms])
    if isinstance(e, sp.Mul):
        c, rest = e.as_coeff_Mul()
        if c != 1:
            if rest == x or (isinstance(rest, sp.Pow) and rest.base == x and not rest.exp.has(x)):
                r = sp.diff(e, x)                         # c·x^n — табличная: (3x^2)'=6x
                steps.append(f"{_dstr(e)}={fmt(r)}")
                return r
            inner = _d(rest, steps)
            res = sp.expand(c * inner) if inner.is_polynomial(x) else c * inner
            steps.append(f"{fmt(c)}*{_par(inner)}={fmt(res)}")
            return res
        num, den = sp.fraction(e)
        if den != 1 and den.has(x):                       # частное
            u, v = num, den
            steps.append(f"({_dstr(u)}*{_par(v)}-{_par(u)}*{_dstr(v)})/{_par(v)}^2")
            du, dv = _d(u, steps), _d(v, steps)
            return (du * v - u * dv) / v ** 2
        fs = rest.as_ordered_factors()
        u, v = fs[0], sp.Mul(*fs[1:])
        steps.append(f"{_dstr(u)}*{_par(v)}+{_par(u)}*{_dstr(v)}")   # (uv)'=u'v+uv'
        du, dv = _d(u, steps), _d(v, steps)
        return du * v + u * dv
    if isinstance(e, sp.Pow):
        b, n = e.as_base_exp()
        if b == x and not n.has(x):
            r = n * x ** (n - 1)
            steps.append(f"{_dstr(e)}={fmt(r)}")
            return r
        if not n.has(x):                                   # (g)^n — цепное правило
            db = _d(b, steps)
            outer = n * b ** (n - 1)
            r = outer * db
            steps.append(f"{_dstr(e)}={fmt(outer)}" if db == 1 else f"{_dstr(e)}={_par(outer)}*{_par(db)}")
            return r
        if not b.has(x):                                   # a^g
            dg = _d(n, steps)
            r = e * sp.log(b) * dg
            steps.append(f"{_dstr(e)}={fmt(e)}*ln({fmt(b)})*{_par(dg)}")
            return r
    table = {sp.sin: lambda g: sp.cos(g), sp.cos: lambda g: -sp.sin(g), sp.exp: lambda g: sp.exp(g),
             sp.log: lambda g: 1 / g, sp.tan: lambda g: 1 / sp.cos(g) ** 2}
    for f, df in table.items():
        if isinstance(e, f):
            g = e.args[0]
            outer = df(g)
            if g == x:
                steps.append(f"{_dstr(e)}={fmt(outer)}")
                return outer
            dg = _d(g, steps)
            r = outer * dg
            steps.append(f"{_dstr(e)}={_par(outer)}*{_par(dg)}")
            return r
    raise ValueError(f"не умею дифференцировать {e}")


def _sum_of_derivs(terms) -> str:
    out = ""
    for i, t in enumerate(terms):
        if i and t.could_extract_minus_sign():
            out += "-" + _dstr(-t)
        else:
            out += ("+" if i else "") + _dstr(t)
    return out


def _rand_elem(rng, simple=False):
    k = rng.choice([1, 1, 1, 2, 3, -1]) if not simple else 1
    g = k * x
    return rng.choice([sp.sin(g), sp.cos(g), sp.exp(g), sp.log(x), sp.tan(x) if simple else sp.sin(g)])


def _rand_poly(rng, max_deg=4):
    deg = rng.randint(1, max_deg)
    return sum(rng.choice([0, _nz(rng, -6, 6)]) * x ** i for i in range(deg)) + _nz(rng, -5, 5) * x ** deg


def deriv(rng: random.Random) -> Example:
    mode = rng.random()
    if mode < 0.25:                                     # многочлен
        f = _rand_poly(rng)
    elif mode < 0.35:                                   # степени: √x, 1/x^n
        f = rng.choice([sp.sqrt(x), 1 / x, 1 / x ** 2, x ** sp.Rational(3, 2)]) * rng.choice([1, 2, 3, -1]) \
            + rng.choice([0, _nz(rng, -5, 5) * x])
    elif mode < 0.5:                                    # элементарная (+ многочлен)
        f = rng.choice([1, 2, 3, -2]) * _rand_elem(rng) + rng.choice([0, 0, _nz(rng, -5, 5) * x ** rng.randint(1, 3)])
    elif mode < 0.7:                                    # произведение
        f = x ** rng.randint(1, 3) * _rand_elem(rng, simple=rng.random() < 0.5)
    elif mode < 0.82:                                   # частное
        f = rng.choice([x, x ** 2, sp.Integer(1), x + _nz(rng, -3, 3)]) / (x + _nz(rng, -5, 5))
        if rng.random() < 0.3:
            f = sp.sin(x) / x
    else:                                               # сложная функция
        inner = rng.choice([x ** 2, 2 * x + _nz(rng, -5, 5), x ** 2 + _nz(rng, -4, 4), 3 * x])
        f = rng.choice([sp.sin(inner), sp.cos(inner), sp.exp(inner), sp.log(x ** 2 + rng.randint(1, 5)),
                        (2 * x + _nz(rng, -5, 5)) ** rng.randint(2, 5), sp.sqrt(x ** 2 + rng.randint(1, 9))])
    f = sp.sympify(f)
    if not f.has(x) or f.is_number:
        return deriv(rng)
    cond = f"({fmt(f)})'"
    steps: list[str] = []
    raw = _d(f, steps)
    res = canon_derivative(sp.diff(f, x), f)
    if sp.simplify(raw - res) != 0:
        raise AssertionError(f"шаги не сошлись: {f}: {raw} != {res}")
    ans = fmt(res)
    if len(steps) > 14:                                 # слишком длинно — другая задача
        return deriv(rng)
    if not steps or steps[-1] != ans:
        steps.append(ans)
    return Example("deriv", cond, cond, tuple(steps), ans, check="expr")


# ---------------------------------------------------------------------------
# интегралы
# ---------------------------------------------------------------------------

def _int_term(t, steps: list[str]):
    """Табличный интеграл одного слагаемого: возвращает первообразную."""
    c, rest = t.as_coeff_Mul()
    if not rest.has(x):
        F = t * x
    elif rest == x:
        F = c * x ** 2 / 2
    elif isinstance(rest, sp.Pow) and rest.base == x and rest.exp != -1:
        n = rest.exp
        F = c * x ** (n + 1) / (n + 1)
    elif isinstance(rest, sp.Pow) and rest.base == x and rest.exp == -1:
        F = c * sp.log(sp.Abs(x))
    elif isinstance(rest, sp.Pow) and rest.exp == -1 and rest.base.is_polynomial(x) and sp.degree(rest.base, x) == 1:
        a = sp.Poly(rest.base, x).coeffs()[0]
        F = c * sp.log(sp.Abs(rest.base)) / a
    elif isinstance(rest, (sp.sin, sp.cos, sp.exp)):
        g = rest.args[0]
        k = sp.Poly(g, x).coeffs()[0]
        base = {sp.sin: -sp.cos(g), sp.cos: sp.sin(g), sp.exp: sp.exp(g)}[type(rest)]
        F = c * base / k
    else:
        raise ValueError(f"не табличный: {t}")
    steps.append(f"∫({fmt(t)})dx={fmt(F)}")
    return F


def integ(rng: random.Random) -> Example:
    mode = rng.random()
    steps: list[str] = []
    if mode < 0.35:                                     # многочлен
        f = _rand_poly(rng, 3)
        terms = sp.expand(f).as_ordered_terms()
        if len(terms) > 1:
            steps.append(_sum_ints(terms))
        F = sp.Add(*[_int_term(t, steps) for t in terms])
    elif mode < 0.6:                                    # табличные с линейным аргументом
        k = rng.choice([1, 2, 3, -1, 4])
        c = rng.choice([1, 2, 3, 6, -1])
        g = k * x + (rng.choice([0, 0, _nz(rng, -4, 4)]) if rng.random() < 0.3 else 0)
        f = c * rng.choice([sp.sin(g), sp.cos(g), sp.exp(g), 1 / (k * x + _nz(rng, -5, 5)), 1 / x,
                            sp.sqrt(x), 1 / x ** 2])
        f = sp.sympify(f)
        F = _int_term(f, steps)
    else:                                               # по частям
        kind = rng.choice(["xexp", "xsin", "xcos", "ln", "xln"])
        k = rng.choice([1, 1, 2, -1]) if kind in ("xexp", "xsin", "xcos") else 1
        if kind == "xexp":
            u, dv = x, sp.exp(k * x)
        elif kind == "xsin":
            u, dv = x, sp.sin(k * x)
        elif kind == "xcos":
            u, dv = x, sp.cos(k * x)
        elif kind == "ln":
            u, dv = sp.log(x), sp.Integer(1)
        else:
            u, dv = sp.log(x), x
        f = u * dv
        du = sp.diff(u, x)
        v = sp.integrate(dv, x)
        steps.append(f"∫({fmt(dv)})dx={fmt(v)}")          # ∫u·v'dx = u·v − ∫u'·v dx
        steps.append(f"{_dstr(u)}={fmt(du)}")
        vdu = sp.simplify(v * du)
        uv = u * v
        steps.append(f"{fmt(uv)}-∫({fmt(vdu)})dx")
        G = _int_term(sp.expand(vdu), steps)
        F = uv - G
    F = sp.expand(F)
    ans = fmt(F) + "+C"
    cond = f"∫({fmt(f)})dx"
    if sp.simplify(sp.diff(F.replace(sp.Abs, lambda a: a), x) - f) != 0:
        raise AssertionError(f"первообразная неверна: {f}: {F}")
    if not steps or steps[-1] != ans:
        steps.append(ans)
    return Example("integ", cond, cond, tuple(steps), ans, check="antiderivative")


def _sum_ints(terms) -> str:
    out = ""
    for i, t in enumerate(terms):
        out += ("+" if i else "") + f"∫({fmt(t)})dx"
    return out


# ---------------------------------------------------------------------------
# пределы
# ---------------------------------------------------------------------------

def limit(rng: random.Random) -> Example:
    mode = rng.random()
    steps: list[str] = []
    if mode < 0.25:                                     # подстановка
        a = rng.randint(-4, 4)
        f = _rand_poly(rng, 3)
        if rng.random() < 0.4:
            d = x + rng.randint(-4, 4)
            if d.subs(x, a) == 0:
                d += 1
            f = f / d
        point = sp.Integer(a)
        val = f.subs(x, point)
        steps.append(_subst(f, point))
        res = sp.nsimplify(val)
    elif mode < 0.55:                                   # 0/0: сокращение
        r, s = rng.randint(-6, 6), rng.randint(-6, 6)
        k = rng.choice([1, 1, 2])
        num = sp.expand(k * (x - r) * (x - s))
        den = x - r if rng.random() < 0.6 else sp.expand((x - r) * (x + rng.choice([1, 2, 3, -7])))
        if den.subs(x, r) != 0 or sp.cancel(den / (x - r)).subs(x, r) == 0:
            return limit(rng)
        f = num / den
        point = sp.Integer(r)
        fd = sp.factor(den)
        fd_s = f"({fmt(fd)})" if isinstance(fd, (sp.Add, sp.Mul)) else fmt(fd)
        steps.append(f"{fmt(sp.factor(num))}/{fd_s}={fmt(sp.cancel(f))}")
        g = sp.cancel(f)
        steps.append(_subst(g, point))
        res = sp.nsimplify(g.subs(x, point))
    elif mode < 0.8:                                    # x→∞
        dn, dd = rng.randint(1, 3), rng.randint(1, 3)
        num = _rand_poly(rng, dn) if dn > 1 else _nz(rng, -5, 5) * x + rng.randint(-5, 5)
        den = _rand_poly(rng, dd) if dd > 1 else _nz(rng, -5, 5) * x + rng.randint(-5, 5)
        num, den = sp.expand(num), sp.expand(den)
        f = num / den
        point = sp.oo
        m = max(sp.degree(num, x), sp.degree(den, x))
        steps.append(f"{_par(sp.expand(num / x ** m))}/{_par(sp.expand(den / x ** m))}")
        res = sp.limit(f, x, sp.oo)
        if res in (sp.oo, -sp.oo):
            steps.append(f"{fmt(sp.LC(num, x))}/{_par(sp.LC(den, x))}*x^{sp.degree(num, x) - sp.degree(den, x)}")
        else:
            steps.append(f"{_subst_inf(num, den, m)}")
    else:                                               # замечательный предел
        a, b = rng.choice([1, 2, 3, 5, 4]), rng.choice([1, 1, 2, 3])
        fn = rng.choice([sp.sin, sp.tan])
        f = fn(a * x) / (b * x)
        point = sp.Integer(0)
        name = "sin" if fn is sp.sin else "tg"
        steps.append(f"{name}(t)/t→1")
        steps.append(f"{_par(sp.Rational(a, b))}*{name}({fmt(a * x)})/({fmt(a * x)})")
        res = sp.Rational(a, b)
    cond = f"lim(x→{fmt(point)})({fmt(f)})"
    ref = sp.limit(f, x, point)
    if ref != res:
        raise AssertionError(f"предел не сошёлся: {cond}: {res} != {ref}")
    ans = fmt(res)
    if not steps or steps[-1] != ans:
        steps.append(ans)
    return Example("limit", cond, cond, tuple(steps), ans, check="expr")


def _subst(f, point) -> str:
    """Подстановка числа: «2^2+3*2=10»."""
    num, den = sp.fraction(sp.together(f))
    def sub(e):
        terms = sp.expand(e).as_ordered_terms()
        out = ""
        for i, t in enumerate(terms):
            c, rest = t.as_coeff_Mul()
            if rest == 1:
                s = fmt(abs(c))
            else:
                b, n = rest.as_base_exp()
                pw = _par(point) + (f"^{n}" if n != 1 else "")
                s = pw if abs(c) == 1 else f"{fmt(abs(c))}*{pw}"
            out += ("-" if c < 0 else ("+" if i else "")) + s
        return out
    val = sp.nsimplify(f.subs(x, point))
    if den == 1:
        return f"{sub(num)}={fmt(val)}"
    return f"({sub(num)})/({sub(den)})={fmt(val)}"


def _subst_inf(num, den, m) -> str:
    a = sp.Poly(num, x).coeff_monomial(x ** m)
    b = sp.Poly(den, x).coeff_monomial(x ** m)
    return f"{fmt(a)}/{_par(b)}"


GENERATORS = {
    "deriv": deriv,
    "integ": integ,
    "limit": limit,
}
