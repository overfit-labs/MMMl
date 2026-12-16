"""Независимая проверка строки ответа MMMl через SymPy.

    verify_line("x^2-5x+6=0∴x=2;x=3")        → True
    verify_line("(x^3)'=3x^2")                → True
    verify_line("∫(x*e^x)dx=x*e^x-e^x+C")     → True
    verify_line("lim(x→0)(sin(2x)/x)=2")      → True
    verify_line("2+2=5")                      → False
"""

from __future__ import annotations

import sympy as sp

from .notation import X, equivalent, fmt, parse, same_expr


def sympy_solution(cond: str, var_hint: str = "x") -> str:
    """Решение уравнения или системы в записи MMMl (эталон для проверки)."""
    if cond.startswith("{"):
        eqs = [e.split("=") for e in cond[1:-1].split(";")]
        exprs = [parse(l) - parse(r) for l, r in eqs]
        syms = sorted(set().union(*[e.free_symbols for e in exprs]), key=lambda s: "xyzabct".index(s.name))
        (vals,) = list(sp.linsolve(exprs, syms))
        return ";".join(f"{s}={fmt(sp.nsimplify(v))}" for s, v in zip(syms, vals))
    l, r = cond.split("=")
    e = parse(l) - parse(r)                    # без упрощения: оно сократило бы дробь вместе с ОДЗ
    var = next(iter(e.free_symbols), sp.Symbol(var_hint))
    sols = sp.solveset(e, var, domain=sp.S.Reals)
    if sols.has(sp.ConditionSet) or isinstance(sols, sp.ConditionSet):
        rv = sp.Symbol(var.name, real=True)
        found = set()
        for c in sp.solve(e.subs(var, rv), rv):
            val = complex(sp.N(e.subs(var, c)))
            in_domain = all(sp.N(lg.args[0].subs(var, c)) > 0 for lg in e.atoms(sp.log))
            if abs(val) < 1e-9 and sp.N(c).is_real and in_domain:
                found.add(sp.nsimplify(c))
        sols = sp.FiniteSet(*found) if found else sp.S.EmptySet
    if sols == sp.S.Reals:
        return f"{var}∈ℝ"
    if sols is sp.S.EmptySet:
        return f"{var}∈∅"
    if not isinstance(sols, sp.FiniteSet):
        raise ValueError(f"бесконечное множество решений: {sols}")
    return ";".join(f"{var}={fmt(v)}" for v in sorted(sols, key=lambda v: float(v)))


def verify_line(line: str) -> bool | None:
    """True/False — ответ верен/неверен; None — проверить не удалось."""
    try:
        if "∴" in line:
            cond, ans = line.split("∴", 1)
            if "k∈ℤ" in ans:
                return None                     # общие решения тригонометрических уравнений
            check = "system" if cond.startswith("{") else "roots"
            return equivalent(ans, sympy_solution(cond, ans[0]), check)
        if line.startswith("∫("):
            cond, ans = line.split(")dx=", 1)
            f = parse(cond[2:])
            F = parse(ans).replace(sp.Abs, lambda a: a)
            return same_expr(sp.diff(F, X), f)
        if line.startswith("lim(x→"):
            head, rest = line[len("lim(x→"):].split(")(", 1)
            body, ans = rest.rsplit(")=", 1)
            ref = sp.limit(parse(body), X, parse(head))
            return fmt(ref) == ans or (ref.is_finite and same_expr(ref, parse(ans)))
        if "'=" in line:
            cond, ans = line.split("'=", 1)
            return same_expr(parse(ans), sp.diff(parse(cond), X))
        cond, ans = line.split("=", 1)
        return same_expr(parse(cond), parse(ans))
    except Exception:
        return None
