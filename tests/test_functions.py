import random

import pytest
import sympy as sp

from mathcheck import numeric_chains_ok, sympy_solution
from mmml.functions import GENERATORS
from mmml.notation import equivalent, parse, same_expr
from mmml.tokenizer import MathTokenizer

TOK = MathTokenizer()
EXPR_TASKS = ["radicals", "log_val", "trig_val"]
EQ_TASKS = ["exp_eq", "log_eq"]


@pytest.mark.parametrize("name", EXPR_TASKS)
def test_value_tasks(name):
    rng = random.Random(3)
    for _ in range(200):
        ex = GENERATORS[name](rng)
        assert same_expr(parse(ex.condition), parse(ex.answer)), (ex.condition, ex.answer, ex.thinking)
        for step in ex.steps:
            assert numeric_chains_ok(step), (ex.condition, step)


@pytest.mark.parametrize("name", EQ_TASKS)
def test_equation_tasks(name):
    rng = random.Random(4)
    for _ in range(150):
        ex = GENERATORS[name](rng)
        ref = sympy_solution(ex.condition)
        assert equivalent(ex.answer, ref, "roots"), (ex.condition, ex.answer, ref, ex.thinking)


def _family(ans: str) -> set:
    """«x=±π/4+2πk;k∈ℤ» → значения на [0, 2π)."""
    if ans == "x∈∅":
        return set()
    rhs = ans.split(";")[0].split("=", 1)[1]
    k = sp.Symbol("k")
    vals = set()
    for sign in ([1, -1] if rhs.startswith("±") else [None]):
        expr = parse(rhs[1:]) * sign if sign else parse(rhs.replace("(-1)^(k+1)", "(-1)^(k+1)"))
        if sign is not None:
            # «±A+B»: ± относится только к первому слагаемому
            body = rhs[1:]
            first, rest = _split_first(body)
            expr = sign * parse(first) + parse(rest)
        for kv in range(-8, 9):
            v = sp.nsimplify(expr.subs(k, kv))
            if 0 <= float(v) < 2 * float(sp.pi) - 1e-9:
                vals.add(round(float(v), 9))
    return vals


def _split_first(body: str):
    depth = 0
    for i, ch in enumerate(body):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and i > 0 and ch in "+-":
            return body[:i], body[i:]
    return body, "0"


def test_trig_equations_match_sympy():
    rng = random.Random(5)
    x = sp.Symbol("x")
    for _ in range(200):
        ex = GENERATORS["trig_eq"](rng)
        l, r = ex.condition.split("=")
        sols = sp.solveset(parse(l) - parse(r), x, sp.Interval.Ropen(0, 2 * sp.pi))
        ref = {round(float(v), 9) for v in sols}
        assert _family(ex.answer) == ref, (ex.condition, ex.answer, ref)


@pytest.mark.parametrize("name", list(GENERATORS))
def test_tokenizable(name):
    rng = random.Random(6)
    for _ in range(200):
        ex = GENERATORS[name](rng)
        assert len(TOK.encode(ex.text)) < 400
        assert ex.steps[-1] == ex.answer
