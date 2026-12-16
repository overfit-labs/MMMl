"""Реестр задач MMMl и смеси для обучения.

    basic — базовые: + − × до 3 цифр, двучлены (первая версия MMMl)
    full  — всё: базовые, уравнения и системы, преобразования выражений,
            корни/логарифмы/тригонометрия, матанализ
"""

from __future__ import annotations

import random
from dataclasses import replace

from . import algebra, calculus, equations, functions
from .data import DEFAULT_TASK_WEIGHTS, Example, ProblemGenerator, add_spaces

ADVANCED = {**equations.GENERATORS, **algebra.GENERATORS, **functions.GENERATORS, **calculus.GENERATORS}
BASIC = tuple(DEFAULT_TASK_WEIGHTS)
GROUPS = {
    "базовые": BASIC,
    "уравнения": tuple(equations.GENERATORS),
    "выражения": tuple(algebra.GENERATORS),
    "функции": tuple(functions.GENERATORS),
    "матанализ": tuple(calculus.GENERATORS),
}

MIXES: dict[str, dict[str, float]] = {
    "basic": dict(DEFAULT_TASK_WEIGHTS),
    "full": {
        # базовые — 12%
        "add": 0.025, "sub": 0.025, "mul": 0.03, "binom": 0.02, "scalar": 0.02,
        # уравнения и системы — 28%
        "lin_eq": 0.07, "quad_eq": 0.08, "frac_eq": 0.04, "abs_eq": 0.03, "sys2": 0.04, "sys3": 0.02,
        # преобразования выражений — 20%
        "powers": 0.03, "expand": 0.05, "polyops": 0.03, "factor": 0.05, "fractions": 0.04,
        # корни, логарифмы, тригонометрия — 21%
        "radicals": 0.03, "exp_eq": 0.04, "log_val": 0.03, "log_eq": 0.04, "trig_val": 0.03, "trig_eq": 0.04,
        # матанализ — 19%
        "deriv": 0.08, "integ": 0.07, "limit": 0.04,
    },
}


class TaskSampler:
    """Случайные задачи из смеси. Базовые генерирует ProblemGenerator, остальные —
    генераторы из equations/algebra/functions/calculus."""

    def __init__(self, seed: int | None = None, mix: str | dict = "full", space_prob: float = 0.3):
        self.rng = random.Random(seed)
        self.weights = dict(MIXES[mix]) if isinstance(mix, str) else dict(mix)
        self.tasks = list(self.weights)
        self._w = [self.weights[t] for t in self.tasks]
        self.space_prob = space_prob
        self.basic = ProblemGenerator(space_prob=space_prob)
        self.basic.rng = self.rng

    def make(self, task: str) -> Example:
        if task in BASIC:
            return self.basic.make(task)
        for _ in range(10):                  # генератор может отказаться от редкого вырожденного случая
            try:
                ex = ADVANCED[task](self.rng)
                break
            except (AssertionError, ValueError, ZeroDivisionError, RecursionError):
                continue
        else:
            raise RuntimeError(f"генератор {task} 10 раз подряд не смог построить задачу")
        if self.rng.random() < self.space_prob:
            ex = replace(ex, prompt=add_spaces(ex.prompt))
        return ex

    def sample(self) -> Example:
        return self.make(self.rng.choices(self.tasks, self._w)[0])
