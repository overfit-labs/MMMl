"""Корни, показательные функции, логарифмы и тригонометрия с пошаговым решением.

    radicals  — √72=6√2, √8+√18=5√2, √2*√6=2√3, 6/√3=2√3          (выражение)
    exp_eq    — 2^(x+1)=16, 4^x=8, 3^x=1/9, 4^x-3*2^x+2=0 (замена t) (уравнение)
    log_val   — log_2(8)=3, log_3(1/9)=-2, ln(e^5)=5, log_2(4)+log_2(8)=5
    log_eq    — log_2(x-1)=3, log_3(2x+1)=log_3(x+5), log_2(x)+log_2(x-2)=3 (с ОДЗ)
    trig_val  — sin(5π/6)=1/2 через формулы приведения
    trig_eq   — sin(x)=1/2, 2cos(x)+√3=0, tg(2x)=1 → общее решение «…;k∈ℤ»
"""

from __future__ import annotations

import random

import sympy as sp

from .data import Example, fmt_terms
from .equations import _nz, _roots_answer, solve_linear_steps, solve_quadratic_steps
from .notation import fmt

PI = sp.pi


def _ft(terms) -> str:
    """fmt_terms без нулевых членов."""
    return fmt_terms([t for t in terms if t[0]])


def _sq_split(n: int) -> tuple[int, int]:
    """n = m^2 * k, k свободно от квадратов."""
    m, k, f = 1, n, 2
    while f * f <= k:
        while k % (f * f) == 0:
            k //= f * f
            m *= f
        f += 1
    return m, k


# ---------------------------------------------------------------------------
# радикалы
# ---------------------------------------------------------------------------

def radicals(rng: random.Random) -> Example:
    mode = rng.random()
    steps: list[str] = []
    if mode < 0.35:                                   # √n
        k = rng.choice([2, 3, 5, 6, 7, 10, 1])
        m = rng.randint(2, 12)
        n = m * m * k
        cond = f"√{n}"
        if k == 1:
            steps.append(f"{m}^2={n}")
        else:
            steps.append(f"{n}={m * m}*{k}")
            steps.append(f"√{m * m}*√{k}={m}√{k}")
        res = sp.sqrt(n)
    elif mode < 0.6:                                  # подобные радикалы
        k = rng.choice([2, 3, 5, 6, 7])
        a, b = rng.randint(1, 6), rng.randint(1, 6)
        op = rng.choice("+-")
        n1, n2 = a * a * k, b * b * k
        cond = f"√{n1}{op}√{n2}"
        parts = []
        for n, m in ((n1, a), (n2, b)):
            if m > 1:
                steps.append(f"√{n}=√({m * m}*{k})={m}√{k}")
            parts.append(f"{m if m > 1 else ''}√{k}")
        steps.append(f"{parts[0]}{op}{parts[1]}")
        res = sp.sqrt(n1) + (sp.sqrt(n2) if op == "+" else -sp.sqrt(n2))
    elif mode < 0.8:                                  # произведение
        k = rng.choice([2, 3, 5, 6])
        a, b = rng.choice([1, 2, 3]) * k, rng.choice([1, 2, 3, 6, 8])
        cond = f"√{a}*√{b}"
        steps.append(f"√({a}*{b})=√{a * b}")
        m, kk = _sq_split(a * b)
        if m > 1 and kk > 1:
            steps.append(f"√{a * b}=√({m * m}*{kk})={m}√{kk}")
        res = sp.sqrt(a * b)
    else:                                             # избавление от иррациональности
        k = rng.choice([2, 3, 5, 6, 7])
        a = rng.choice([1, 2, k, 2 * k, 3 * k])
        cond = f"{a}/√{k}"
        num = f"√{k}" if a == 1 else f"{a}√{k}"
        steps.append(f"{num}/(√{k}*√{k})={num}/{k}")
        res = sp.Integer(a) / sp.sqrt(k)
    ans = fmt(res)
    if not steps or steps[-1] != ans:
        steps.append(ans)
    return Example("radicals", cond, cond, tuple(steps), ans)


# ---------------------------------------------------------------------------
# показательные уравнения
# ---------------------------------------------------------------------------

POW_BASES = {2: [2, 4, 8, 16, 32], 3: [3, 9, 27, 81], 5: [5, 25, 125]}


def _log_int(n: int, b: int) -> int:
    e = 0
    while n > 1:
        n //= b
        e += 1
    return e


def exp_eq(rng: random.Random) -> Example:
    var = "x"
    steps: list[str] = []
    mode = rng.random()
    if mode < 0.65:                                   # a^(kx+m)=c с общим основанием
        p = rng.choice([2, 2, 3, 5])
        base = rng.choice(POW_BASES[p][:3])
        eb = _log_int(base, p)
        k, m = rng.choice([1, 1, 1, 2, 3, -1]), rng.randint(-3, 3)
        sol = sp.Rational(rng.randint(-3, 4), 1) if rng.random() < 0.8 else sp.Rational(rng.randint(-5, 5), 2)
        # правая часть: p^e, e = eb*(k*sol+m) должно быть целым и не слишком большим
        e = eb * (k * sol + m)
        if not e.is_integer or abs(e) > 7:
            return exp_eq(rng)
        e = int(e)
        rhs = sp.Integer(p) ** e
        lin = _ft([(k, var), (m, None)])
        arg = var if (k == 1 and m == 0) else f"({lin})"
        cond = f"{base}^{arg}={fmt(rhs)}"
        steps.append(f"{fmt(rhs)}={p}^{e if e >= 0 else f'({e})'}")
        if base != p:
            if steps[-1] != f"{base}={p}^{eb}":
                steps.append(f"{base}={p}^{eb}")
            steps.append(f"{p}^({eb}({lin}))={p}^{e if e >= 0 else f'({e})'}")
            steps.append(f"{eb}({lin})={e}")
            L, R = [(eb * k, var), (eb * m, None)], [(e, None)]
            steps.append(f"{_ft(L)}={e}")
        else:
            steps.append(f"{lin}={e}")
            L, R = [(k, var), (m, None)], [(e, None)]
        roots = solve_linear_steps(L, R, var, steps, steps[-1])
        roots = [sp.Rational(r.numerator, r.denominator) for r in roots]
    else:                                             # замена t=p^x
        p = rng.choice([2, 3])
        t1, t2 = rng.choice([1, p, p * p, -1, -p]), rng.choice([1, p, p * p, p ** 3])
        b, c = -(t1 + t2), t1 * t2
        tb = "" if b == 0 else (("+" if b > 0 else "-") + ("" if abs(b) == 1 else f"{abs(b)}*") + f"{p}^x")
        cond = f"{p * p}^x{tb}{'+' if c > 0 else '-'}{abs(c)}=0"
        steps.append(f"t={p}^x;t>0")
        steps.append(f"{_ft([(1, 't^2'), (b, 't'), (c, None)])}=0")
        troots = solve_quadratic_steps(1, b, c, "t", steps)
        roots = []
        for tr in sorted(set(troots), key=float):
            if tr <= 0:
                steps.append(f"t={fmt(tr)}≤0")
                continue
            e = _log_int(int(tr), p) if tr >= 1 else 0
            steps.append(f"{p}^x={fmt(tr)}")
            steps.append(f"x={e}")
            roots.append(sp.Integer(e))
    ans = _roots_answer(var, roots)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("exp_eq", cond, cond, tuple(steps), ans, kind="eq", check="roots")


# ---------------------------------------------------------------------------
# логарифмы
# ---------------------------------------------------------------------------

def _log_str(base, arg: str) -> str:
    return f"ln({arg})" if base == "e" else f"log_{base}({arg})"


def log_val(rng: random.Random) -> Example:
    steps: list[str] = []
    mode = rng.random()
    if mode < 0.55:                                   # log_b(b^n)
        b = rng.choice([2, 2, 3, 5, 10, "e", "1/2"])
        n = rng.randint(-3, 5) if b != 10 else rng.randint(-2, 4)
        if b == "e":
            arg = "e" if n == 1 else ("1" if n == 0 else (f"e^{n}" if n > 0 else f"1/e^{-n}"))
            cond = _log_str(b, arg)
            if arg == f"e^{n}":
                steps.append(f"{n}ln(e)={n}")
            else:
                steps.append(f"{arg}=e^{n if n >= 0 else f'({n})'}")
        else:
            bv = sp.Rational(1, 2) if b == "1/2" else sp.Integer(b)
            val = bv ** n
            arg = fmt(val)
            bs = "(1/2)" if b == "1/2" else str(b)
            cond = _log_str(bs, arg)
            steps.append(f"{arg}={bs}^{n if n >= 0 else f'({n})'}")
        ans = str(n)
    elif mode < 0.8:                                  # сумма / разность логарифмов
        b = rng.choice([2, 3, 2, 5])
        n = rng.randint(2, 6 if b == 2 else 4)
        total = b ** n
        divs = [d for d in range(2, total) if total % d == 0]
        if not divs:
            return log_val(rng)
        if rng.random() < 0.5:
            a1 = rng.choice(divs)
            a2 = total // a1
            cond = f"{_log_str(b, a1)}+{_log_str(b, a2)}"
            steps.append(f"{_log_str(b, f'{a1}*{a2}')}={_log_str(b, total)}")
        else:
            a2 = rng.randint(2, 6)
            a1 = total * a2
            cond = f"{_log_str(b, a1)}-{_log_str(b, a2)}"
            steps.append(f"{_log_str(b, f'{a1}/{a2}')}={_log_str(b, total)}")
        steps.append(f"{total}={b}^{n}")
        ans = str(n)
    else:                                             # k*log_b(a)
        b = rng.choice([2, 3, 5])
        n = rng.randint(1, 3)
        k = rng.randint(2, 4)
        a = b ** n
        cond = f"{k}{_log_str(b, a)}"
        steps.append(f"{_log_str(b, a)}={n}")
        steps.append(f"{k}*{n}={k * n}")
        ans = str(k * n)
    if steps[-1] != ans:
        steps.append(ans)
    return Example("log_val", cond, cond, tuple(steps), ans)


def log_eq(rng: random.Random) -> Example:
    var = "x"
    steps: list[str] = []
    mode = rng.random()
    if mode < 0.45:                                   # log_b(kx+m)=n
        b = rng.choice([2, 3, 5, "e"])
        k, m = rng.choice([1, 1, 2, 3]), rng.randint(-6, 6)
        n = rng.randint(0, 3) if b != "e" else rng.randint(1, 3)
        lin = _ft([(k, var), (m, None)])
        cond = f"{_log_str(b, lin)}={n}"
        steps.append(f"{lin}>0")
        if b == "e":
            en = fmt(sp.E ** n)
            steps.append(f"{lin}={en}")
            root = (sp.E ** n - m) / k
            roots = [root]
            num = en + (f"{-m:+d}" if m else "")
            steps.append(f"x={num if k == 1 else f'({num})/{k}'}")
        else:
            val = b ** n
            steps.append(f"{lin}={b}^{n}")
            steps.append(f"{lin}={val}")
            roots = solve_linear_steps([(k, var), (m, None)], [(val, None)], var, steps, steps[-1])
            roots = [sp.Rational(r.numerator, r.denominator) for r in roots]
    elif mode < 0.7:                                  # log_b(f)=log_b(g)
        b = rng.choice([2, 3, 5, 7])
        k1, m1 = rng.choice([1, 2, 3]), rng.randint(-6, 6)
        k2, m2 = rng.choice([1, 2]), rng.randint(-6, 8)
        if k1 == k2:
            k1 += 1
        f1, f2 = _ft([(k1, var), (m1, None)]), _ft([(k2, var), (m2, None)])
        cond = f"{_log_str(b, f1)}={_log_str(b, f2)}"
        steps.append(f"{f1}>0;{f2}>0")
        steps.append(f"{f1}={f2}")
        roots = solve_linear_steps([(k1, var), (m1, None)], [(k2, var), (m2, None)], var, steps, steps[-1])
        roots = [sp.Rational(r.numerator, r.denominator) for r in roots]
    else:                                             # log_b(x)+log_b(x+d)=n
        b = rng.choice([2, 3])
        r = rng.randint(1, 6)
        d = rng.randint(-r + 1, 6) if rng.random() < 0.5 else -rng.randint(1, r - 1 if r > 1 else 1)
        val = r * (r + d)
        if val <= 0 or b ** round(sp.log(val, b)) != val:
            return log_eq(rng)
        n = int(round(sp.log(val, b)))
        g = fmt_terms([(1, var), (d, None)]) if d else var
        cond = f"{_log_str(b, var)}+{_log_str(b, g)}={n}"
        steps.append(f"{var}>0;{g}>0")
        steps.append(f"{_log_str(b, f'{var}({g})')}={n}")
        steps.append(f"{var}({g})={b}^{n}")
        steps.append(f"{_ft([(1, var + '^2'), (d, var), (-val, None)])}=0")
        roots = solve_quadratic_steps(1, d, -val, var, steps)
    # ОДЗ
    x = sp.Symbol(var)
    if mode < 0.45:
        dom = [k * x + m]
    elif mode < 0.7:
        dom = [k1 * x + m1, k2 * x + m2]
    else:
        dom = [x, x + d]
    good = []
    for r in roots:
        bad = next((e for e in dom if sp.N(e.subs(x, r)) <= 0), None)
        if bad is None:
            good.append(r)
        else:                      # корень вне ОДЗ: показываем, какое условие нарушено
            steps.append(f"{var}={fmt(r)};{fmt(bad.subs(x, r))}≤0")
    ans = _roots_answer(var, good)
    if mode < 0.45 and b == "e":
        ans = steps[-1]
    if steps[-1] != ans:
        steps.append(ans)
    return Example("log_eq", cond, cond, tuple(steps), ans, kind="eq", check="roots")


# ---------------------------------------------------------------------------
# тригонометрия
# ---------------------------------------------------------------------------

TRIG = {"sin": sp.sin, "cos": sp.cos, "tg": sp.tan, "ctg": sp.cot}
BASE_ANGLES = [PI / 6, PI / 4, PI / 3]
# формулы приведения: (функция, n·π ± α) → (знак, функция)
REDUCE = {
    ("sin", 1, -1): (1, "sin"), ("sin", 1, 1): (-1, "sin"), ("sin", 2, -1): (-1, "sin"),
    ("cos", 1, -1): (-1, "cos"), ("cos", 1, 1): (-1, "cos"), ("cos", 2, -1): (1, "cos"),
    ("tg", 1, -1): (-1, "tg"), ("tg", 1, 1): (1, "tg"), ("tg", 2, -1): (-1, "tg"),
    ("ctg", 1, -1): (-1, "ctg"), ("ctg", 1, 1): (1, "ctg"), ("ctg", 2, -1): (-1, "ctg"),
}


def trig_val(rng: random.Random) -> Example:
    f = rng.choice(["sin", "sin", "cos", "cos", "tg", "ctg"])
    steps: list[str] = []
    mode = rng.random()
    if mode < 0.25:                                   # табличное значение
        ang = rng.choice(BASE_ANGLES + [sp.Integer(0), PI / 2])
        if (f == "tg" and ang == PI / 2) or (f == "ctg" and ang == 0):
            ang = PI / 4
        cond = f"{f}({fmt(ang)})"
    elif mode < 0.85:                                 # формулы приведения
        alpha = rng.choice(BASE_ANGLES)
        n, s = rng.choice([(1, -1), (1, 1), (2, -1)])
        ang = n * PI + s * alpha
        sign, g = REDUCE[(f, n, s)]
        cond = f"{f}({fmt(ang)})"
        base = "π" if n == 1 else "2π"
        steps.append(f"{f}({base}{'-' if s < 0 else '+'}{fmt(alpha)})={'-' if sign < 0 else ''}{g}({fmt(alpha)})")
        steps.append(f"{g}({fmt(alpha)})={fmt(TRIG[g](alpha))}")
    else:                                             # отрицательный угол
        alpha = rng.choice(BASE_ANGLES)
        ang = -alpha
        cond = f"{f}({fmt(ang)})"
        odd = f != "cos"
        steps.append(f"{f}({fmt(ang)})={'-' if odd else ''}{f}({fmt(alpha)})")
        steps.append(f"{f}({fmt(alpha)})={fmt(TRIG[f](alpha))}")
    val = TRIG[f](ang)
    ans = fmt(sp.nsimplify(sp.radsimp(val)))
    if not steps or steps[-1] != ans:
        steps.append(ans)
    return Example("trig_val", cond, cond, tuple(steps), ans)


SIN_VALUES = [sp.Integer(0), sp.Rational(1, 2), sp.sqrt(2) / 2, sp.sqrt(3) / 2, sp.Integer(1)]
TG_VALUES = [sp.Integer(0), sp.sqrt(3) / 3, sp.Integer(1), sp.sqrt(3)]


def _period(p: sp.Rational) -> str:
    """p·π·k: 2πk, πk, πk/2, 2πk/3."""
    num = "" if p.p == 1 else str(p.p)
    return f"{num}πk" + (f"/{p.q}" if p.q != 1 else "")


def _shift(v) -> str:
    """Слагаемое со знаком: «+π/6», «-π/3», «» для нуля."""
    if v == 0:
        return ""
    s = fmt(v)
    return s if s.startswith("-") else "+" + s


def trig_eq(rng: random.Random) -> Example:
    f = rng.choice(["sin", "sin", "cos", "cos", "tg"])
    sign = rng.choice([1, -1])
    if f == "tg":
        a = sign * rng.choice(TG_VALUES)
    elif rng.random() < 0.1:
        a = sign * rng.choice([sp.Integer(2), sp.Rational(3, 2), sp.sqrt(2)])   # нет решений
    else:
        a = sign * rng.choice(SIN_VALUES)
    kk = rng.choice([1, 1, 1, 1, 2, 3])
    arg = "x" if kk == 1 else f"{kk}x"
    steps: list[str] = []
    # условие: f(kx)=a или в виде c·f(kx)+d=0
    form = rng.random()
    if f in ("sin", "cos") and abs(a) in (sp.Rational(1, 2), sp.sqrt(2) / 2, sp.sqrt(3) / 2) and form < 0.4:
        cond = f"2{f}({arg}){_shift(-2 * a)}=0"                 # 2sin(x)-√3=0
        steps.append(f"{f}({arg})={fmt(a)}")
    elif f == "tg" and abs(a) == sp.sqrt(3) / 3 and form < 0.4:
        cond = f"√3tg({arg}){_shift(-sp.sqrt(3) * a)}=0"        # √3tg(x)-1=0
        steps.append(f"tg({arg})={fmt(sp.sign(a))}/√3={fmt(a)}".replace("1/√3", "1/√3"))
    elif f == "tg" and a != 0 and form < 0.3:
        cond = f"tg({arg}){_shift(-a)}=0"                        # tg(x)-√3=0
        steps.append(f"tg({arg})={fmt(a)}")
    else:
        cond = f"{f}({arg})={fmt(a)}"
    var_sol = arg
    if f in ("sin", "cos") and abs(a) > 1:
        steps.append(f"|{fmt(a)}|>1")
        ans = "x∈∅"
        steps.append(ans)
        return Example("trig_eq", cond, cond, tuple(steps), ans, kind="eq", check="exact")
    p = sp.Integer(1)            # период решения в единицах π для аргумента kx
    if f == "sin":
        if a == 0:
            sol, p = "", sp.Integer(1)
            steps.append(f"{var_sol}=πk")
        elif abs(a) == 1:
            v = PI / 2 * a
            p = sp.Integer(2)
            steps.append(f"{var_sol}={fmt(v)}+2πk")
        else:
            v = sp.asin(a)
            steps.append(f"{var_sol}=(-1)^k*arcsin({fmt(a)})+πk")
            steps.append(f"arcsin({fmt(a)})={fmt(v)}")
    elif f == "cos":
        if a == 0:
            v = PI / 2
            steps.append(f"{var_sol}=π/2+πk")
        elif abs(a) == 1:
            v = sp.Integer(0) if a == 1 else PI
            p = sp.Integer(2)
            steps.append(f"{var_sol}={'2πk' if a == 1 else 'π+2πk'}")
        else:
            v = sp.acos(a)
            p = sp.Integer(2)
            steps.append(f"{var_sol}=±arccos({fmt(a)})+2πk")
            steps.append(f"arccos({fmt(a)})={fmt(v)}")
    else:
        v = sp.atan(a)
        steps.append(f"{var_sol}=arctg({fmt(a)})+πk")
        if a != 0:
            steps.append(f"arctg({fmt(a)})={fmt(v)}")
    # общее решение для x (делим на kk)
    per = _period(p / kk)
    if f == "sin" and a != 0 and abs(a) != 1:
        if a > 0:
            head = f"(-1)^k*{fmt(v / kk)}"
        else:
            head = f"(-1)^(k+1)*{fmt(-v / kk)}"
        sol = f"x={head}+{per}"
    elif f == "cos" and a != 0 and abs(a) != 1:
        sol = f"x=±{fmt(v / kk)}+{per}"
    elif f == "sin" and a == 0:
        sol = f"x={per}"
    elif f == "cos" and a == 1:
        sol = f"x={per}"
    elif f == "tg" and a == 0:
        sol = f"x={per}"
    else:
        sol = f"x={fmt(v / kk)}+{per}"
    if kk != 1:
        steps.append(sol)
    ans = f"{sol};k∈ℤ"
    steps.append(ans)
    return Example("trig_eq", cond, cond, tuple(steps), ans, kind="eq", check="exact")


GENERATORS = {
    "radicals": radicals,
    "exp_eq": exp_eq,
    "log_val": log_val,
    "log_eq": log_eq,
    "trig_val": trig_val,
    "trig_eq": trig_eq,
}
