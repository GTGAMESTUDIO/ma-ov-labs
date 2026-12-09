import math


def perturbations(a: int, b: int, c: int):
    result = [
        ("a+1", ((a + 1) % b, b, c)),
        ("a-1", ((a - 1) % b, b, c)),
        ("c+1", (a, b, (c + 1) % b)),
        ("c-1", (a, b, (c - 1) % b)),
    ]
    for label, nb in (("b+1", b + 1), ("b-1", b - 1)):
        if nb >= 2:
            result.append((label, (a % nb, nb, c % nb)))
    return result


def param_change(p, q) -> float:
    return max(abs(qi - pi) / max(abs(pi), 1) for pi, qi in zip(p, q))


def sensitivity(n_p: int, n_q: int, p, q):
    denom = param_change(p, q)
    if denom == 0:
        return None
    return (abs(n_q - n_p) / max(n_p, 1)) / denom


def strict_sensitivity(n_p: int, n_q: int, p, q):
    denom = param_change(p, q)
    if denom == 0:
        return None
    if n_p == 0:
        return math.inf if n_q != 0 else 0.0
    return (abs(n_q - n_p) / n_p) / denom


def kappa_lab(count, a: int, b: int, c: int):
    p = (a, b, c)
    n_p = count(a, b, c)
    details = []
    best, best_label = 0.0, None
    for label, q in perturbations(a, b, c):
        n_q = count(*q)
        s = sensitivity(n_p, n_q, p, q)
        details.append({"label": label, "q": q, "n_q": n_q, "S": s})
        if s is not None and s > best:
            best, best_label = s, label
    return {"kappa": best, "argmax": best_label, "n": n_p, "details": details}
