import math

def exact_div_float(a: float, b: float, tol: float = 1e-9) -> int:
    if math.isclose(b, 0.0, abs_tol=tol):
        raise ZeroDivisionError("division by zero")

    q = a / b
    q_round = round(q)

    if not math.isclose(q, q_round, rel_tol=0.0, abs_tol=tol):
        raise ValueError(f"{a} / {b} is not an integer")

    return int(q_round)

