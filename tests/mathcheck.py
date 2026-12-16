"""Общие проверки для тестов генераторов: независимое решение SymPy и проверка шагов."""
from mmml.notation import parse, same_expr
from mmml.verify import sympy_solution  # noqa: F401


def numeric_chains_ok(step: str) -> bool:
    """Все чисто численные звенья цепочки «A=B=C» равны между собой."""
    if "=" not in step or any(ch in step for ch in "≠±<>∈"):
        return True
    values = []
    for part in step.split("="):
        if any(ch.isalpha() for ch in part.replace("√", "")):
            continue                           # звено с переменной — это уравнение, а не число
        try:
            v = parse(part)
        except Exception:
            continue
        if not v.free_symbols:
            values.append(v)
    return all(same_expr(values[0], v) for v in values[1:])
