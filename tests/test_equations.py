import random

import pytest

from mathcheck import numeric_chains_ok, sympy_solution
from mmml.equations import GENERATORS
from mmml.notation import equivalent
from mmml.tokenizer import MathTokenizer

TOK = MathTokenizer()


@pytest.mark.parametrize("name", list(GENERATORS))
def test_answers_match_sympy(name):
    rng = random.Random(hash(name) % 1000)
    for _ in range(150):
        ex = GENERATORS[name](rng)
        ref = sympy_solution(ex.condition, ex.answer[0])
        assert equivalent(ex.answer, ref, ex.check), (ex.condition, ex.answer, ref, ex.thinking)


@pytest.mark.parametrize("name", list(GENERATORS))
def test_steps_are_true_and_tokenizable(name):
    rng = random.Random(7)
    for _ in range(100):
        ex = GENERATORS[name](rng)
        assert ex.kind == "eq" and ex.steps[-1] == ex.answer
        for step in ex.steps:
            assert numeric_chains_ok(step), (ex.condition, step)
        assert len(TOK.encode(ex.text)) < 900
