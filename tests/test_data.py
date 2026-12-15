import random
import re

import pytest

from mmml.data import (DEFAULT_TASK_WEIGHTS, ProblemGenerator, add_spaces, add_trace, mul_trace,
                       reference, sub_trace)
from mmml.tokenizer import MathTokenizer


def to_python(expr: str) -> str:
    """«-2(a-4)» → «-2*(a-4)»: неявное умножение для eval."""
    return re.sub(r"(?<=[0-9a-z)])(?=[a-z(])", "*", expr)


def same_value(lhs: str, rhs: str, trials: int = 4) -> bool:
    """Тождество двух линейных выражений: сравнение в случайных точках."""
    rng = random.Random(0)
    for _ in range(trials):
        env = {v: rng.randint(-50, 50) for v in "abcxyz"}
        if eval(to_python(lhs), {}, env) != eval(to_python(rhs), {}, env):
            return False
    return True


@pytest.fixture(scope="module")
def examples():
    gen = ProblemGenerator(seed=42)
    return [gen.make(t) for t in DEFAULT_TASK_WEIGHTS for _ in range(1500)]


def test_every_step_is_true(examples):
    """Каждый шаг размышления вида «A=B» — верное равенство."""
    for ex in examples:
        for step in ex.steps:
            if "=" in step:
                lhs, rhs = step.split("=")
                assert same_value(lhs, rhs), (ex.condition, step)


def test_answer_is_correct(examples):
    for ex in examples:
        assert same_value(ex.condition, ex.answer), ex
        assert ex.steps[-1] == ex.answer


def test_target_format(examples):
    for ex in examples:
        assert ex.target == f"⟨{';'.join(ex.steps)}⟩\n{ex.condition}={ex.answer}∎"
        assert ex.prompt.replace(" ", "") == ex.condition
        assert len(MathTokenizer().encode(ex.text)) <= 200


def test_reference_reproduces_generator(examples):
    for ex in examples:
        ref = reference(ex.prompt)
        assert ref is not None, ex.prompt
        assert (ref.condition, ref.steps, ref.answer) == (ex.condition, ex.steps, ex.answer)


@pytest.mark.parametrize("a,b", [(2, 2), (47, 38), (999, 999), (0, 0), (5, 995)])
def test_add(a, b):
    steps, ans = add_trace(a, b)
    assert int(ans) == a + b


def test_known_traces():
    assert add_trace(47, 38)[0] == ["7+8=15", "4+3+1=8", "85"]
    assert sub_trace(100, 1)[0] == ["10-1=9", "10-0-1=9", "1-0-1=0", "99"]
    assert sub_trace(38, 52)[0] == ["-(52-38)", "12-8=4", "5-3-1=1", "-14"]
    assert mul_trace(347, 26)[0][-1] == "9022"
    assert mul_trace(6, 347)[0][0] == "347*6"
    assert reference("2 + 2").target == "⟨2+2=4;4⟩\n2+2=4∎"
    assert reference("(5a-2)-(a+4)").target == "⟨5a-2-a-4;5a-a=4a;-2-4=-6;4a-6⟩\n(5a-2)-(a+4)=4a-6∎"
    assert reference("-2(a-4)").target == "⟨-2*a=-2a;-2*(-4)=8;-2a+8⟩\n-2(a-4)=-2a+8∎"


def test_exhaustive_small_arithmetic():
    for a in range(0, 120, 7):
        for b in range(0, 120, 3):
            assert int(add_trace(a, b)[1]) == a + b
            assert int(sub_trace(a, b)[1]) == a - b
            assert int(mul_trace(a, b % 100)[1]) == a * (b % 100)


def test_add_spaces():
    assert add_spaces("(2x+3)-(x-1)") == "(2x + 3) - (x - 1)"
    assert add_spaces("-2(a-4)") == "-2(a - 4)"
    assert add_spaces("(x+2)*(-3)") == "(x + 2) * (-3)"
