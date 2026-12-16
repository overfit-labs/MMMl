import random

import sympy as sp

from mathcheck import numeric_chains_ok
from mmml.calculus import GENERATORS
from mmml.notation import X, equivalent, fmt, parse, same_expr
from mmml.tokenizer import MathTokenizer

TOK = MathTokenizer()


def test_derivatives():
    rng = random.Random(21)
    for _ in range(200):
        ex = GENERATORS["deriv"](rng)
        f = parse(ex.condition[1:-2])                       # «(f)'» → f
        assert same_expr(parse(ex.answer), sp.diff(f, X)), (ex.condition, ex.answer)
        assert ex.steps[-1] == ex.answer and len(TOK.encode(ex.text)) < 400


def test_integrals():
    rng = random.Random(22)
    for _ in range(200):
        ex = GENERATORS["integ"](rng)
        f = parse(ex.condition[2:-3])                       # «∫(f)dx» → f
        F = parse(ex.answer).replace(sp.Abs, lambda a: a)
        assert same_expr(sp.diff(F, X), f), (ex.condition, ex.answer)
        assert ex.answer.endswith("+C") and ex.check == "antiderivative"
        assert equivalent(ex.answer.replace("+C", "+5+C"), ex.answer, "antiderivative")
        assert len(TOK.encode(ex.text)) < 400


def test_limits():
    rng = random.Random(23)
    for _ in range(200):
        ex = GENERATORS["limit"](rng)
        head, body = ex.condition.split(")(", 1)            # «lim(x→a)(f)»
        point = parse(head[len("lim(x→"):])
        ref = sp.limit(parse(body[:-1]), X, point)
        assert fmt(ref) == ex.answer, (ex.condition, ex.answer, ref)
        for step in ex.steps:
            assert numeric_chains_ok(step), (ex.condition, step)
