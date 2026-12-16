import random

import pytest

from mathcheck import numeric_chains_ok
from mmml.algebra import GENERATORS
from mmml.notation import equivalent, is_factored, parse, same_expr
from mmml.tokenizer import MathTokenizer

TOK = MathTokenizer()


@pytest.mark.parametrize("name", list(GENERATORS))
def test_answer_equals_condition(name):
    rng = random.Random(11)
    for _ in range(200):
        ex = GENERATORS[name](rng)
        assert same_expr(parse(ex.condition), parse(ex.answer)), (ex.condition, ex.answer)
        assert ex.kind == "expr" and ex.steps[-1] == ex.answer
        if name == "factor":
            assert is_factored(ex.answer), ex.answer
            assert equivalent(ex.answer, ex.answer, "factor")
        for step in ex.steps:
            assert numeric_chains_ok(step), (ex.condition, step)
        assert len(TOK.encode(ex.text)) < 400


def test_factor_check_rejects_unfactored():
    assert not equivalent("x^2-9", "(x-3)(x+3)", "factor")
    assert equivalent("(x+3)(x-3)", "(x-3)(x+3)", "factor")
