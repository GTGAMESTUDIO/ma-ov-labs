import math

from oracle import (
    STOP_ACCURACY, STOP_BUDGET, STOP_GRID_LIMIT, STOP_MAX_ITER, STOP_PLAN_DONE, STOP_ROUNDING,
    Oracle, Result, finish,
)

TAU = (math.sqrt(5.0) - 1.0) / 2.0
GRID_NODE_LIMIT = 100_000
FINAL_RESERVE = 1


def check_args(a, b, eps, budget):
    if not a < b:
        raise ValueError(f"нужен a < b, получено [{a}, {b}]")
    if eps is None and budget is None:
        raise ValueError("нужно задать точность eps или бюджет budget")
    if eps is not None and eps < 0:
        raise ValueError("eps должно быть неотрицательным")
    if budget is not None and budget < 4:
        raise ValueError("бюджет должен быть не меньше 4 (концы + хотя бы одна точка + финал)")


def compare(a, b, c, d, fc, fd):
    if fc <= fd:
        return a, d, "[a,d]"
    return c, b, "[c,b]"


def record(history, k, a, b, c, d, fc, fd, kept, a_new, b_new, **extra):
    history.append({"k": k, "a": a, "b": b, "c": c, "d": d, "fc": fc, "fd": fd, "kept": kept,
                    "a_new": a_new, "b_new": b_new, "L": b_new - a_new, **extra})


def start(f, a, b, budget):
    orc = Oracle(f, budget)
    orc(a)
    orc(b)
    return orc


def grid_nodes_for_eps(a, b, eps):
    return math.floor((b - a) / eps) + 2


def grid_search(f, a, b, eps=None, budget=None, node_limit=GRID_NODE_LIMIT):
    check_args(a, b, eps, budget)
    if budget is not None:
        n_nodes = (budget - 3) + 2
    else:
        n_nodes = grid_nodes_for_eps(a, b, eps)
    params = {"nodes": n_nodes, "eps": eps, "budget": budget}
    if n_nodes > node_limit:
        return Result("сетка", None, None, None, None, 0, 0, STOP_GRID_LIMIT, False, [],
                      {**params, "nf_theory": n_nodes})
    orc = start(f, a, b, budget)
    n_int = n_nodes - 1
    h = (b - a) / n_int
    xs = [a + i * h for i in range(n_int)] + [b]
    values = [orc(x) for x in xs]
    i = min(range(len(xs)), key=lambda j: (values[j], j))
    lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, n_int)]
    reason = STOP_BUDGET if budget is not None else STOP_ACCURACY
    history = [{"k": 1, "a_new": lo, "b_new": hi, "L": hi - lo, "argmin_node": i}]
    x_hat = xs[i] if 0 < i < n_int else None
    return finish("сетка", orc, lo, hi, 1, reason, eps, history, params, x_hat=x_hat)


def dichotomy(f, a, b, eps=None, budget=None, delta=None, max_iter=10_000):
    check_args(a, b, eps, budget)
    if delta is None:
        delta = eps if eps else 1e-9 * (b - a)
    orc = start(f, a, b, budget)
    history = [{"k": 0, "a_new": a, "b_new": b, "L": b - a}]
    k, reason = 0, None
    while True:
        if eps is not None and b - a <= 2 * eps:
            reason = STOP_ACCURACY
            break
        if k >= max_iter:
            reason = STOP_MAX_ITER
            break
        m = 0.5 * (a + b)
        c, d = m - 0.5 * delta, m + 0.5 * delta
        if not a < c < d < b:
            reason = STOP_ROUNDING
            break
        if not orc.can_afford([c, d], FINAL_RESERVE):
            reason = STOP_BUDGET
            break
        fc, fd = orc(c), orc(d)
        a_new, b_new, kept = compare(a, b, c, d, fc, fd)
        k += 1
        record(history, k, a, b, c, d, fc, fd, kept, a_new, b_new)
        if b_new - a_new >= b - a:
            reason = STOP_ROUNDING
            break
        a, b = a_new, b_new
    return finish("дихотомия", orc, a, b, k, reason, eps, history,
                  {"delta": delta, "eps": eps, "budget": budget})


def golden_section(f, a, b, eps=None, budget=None, max_iter=10_000):
    check_args(a, b, eps, budget)
    orc = start(f, a, b, budget)
    c, d = b - TAU * (b - a), a + TAU * (b - a)
    history = [{"k": 0, "a_new": a, "b_new": b, "L": b - a}]
    k, reason = 0, None
    while True:
        if eps is not None and b - a <= 2 * eps:
            reason = STOP_ACCURACY
            break
        if k >= max_iter:
            reason = STOP_MAX_ITER
            break
        if not a < c < d < b:
            reason = STOP_ROUNDING
            break
        if not orc.can_afford([c, d], FINAL_RESERVE):
            reason = STOP_BUDGET
            break
        fc, fd = orc(c), orc(d)
        a_new, b_new, kept = compare(a, b, c, d, fc, fd)
        k += 1
        record(history, k, a, b, c, d, fc, fd, kept, a_new, b_new)
        if b_new - a_new >= b - a:
            reason = STOP_ROUNDING
            break
        if kept == "[a,d]":
            b, d = d, c
            c = b - TAU * (b - a)
        else:
            a, c = c, d
            d = a + TAU * (b - a)
    return finish("золотое сечение", orc, a, b, k, reason, eps, history,
                  {"eps": eps, "budget": budget})


def fib_numbers(n):
    fib = [1, 1]
    while len(fib) <= n:
        fib.append(fib[-1] + fib[-2])
    return fib[: n + 1]


def fibonacci_index_for_eps(length, eps, delta):
    if delta >= 2 * eps:
        raise ValueError("δ должно быть меньше 2·eps")
    n = 2
    while length / fib_numbers(n)[n] + delta > 2 * eps:
        n += 1
    return n


def _fibonacci_last_step(b, xm, delta):
    xs = xm + delta if xm + delta < b else xm - delta
    return min(xm, xs), max(xm, xs)


def fibonacci_search(f, a, b, eps=None, budget=None, delta=None):
    check_args(a, b, eps, budget)
    length0 = b - a
    if budget is not None:
        n = budget - 3
        if delta is None:
            delta = 0.01 * length0 / fib_numbers(n)[n]
    else:
        if delta is None:
            delta = 0.5 * eps
        n = fibonacci_index_for_eps(length0, eps, delta)
    fib = fib_numbers(n)
    params = {"n": n, "F_n": fib[n], "delta": delta, "eps": eps, "budget": budget}
    orc = start(f, a, b, budget)
    history = [{"k": 0, "a_new": a, "b_new": b, "L": b - a}]
    k, reason, retained = 0, None, None
    for j in range(n, 2, -1):
        L = b - a
        c = a + fib[j - 2] / fib[j] * L
        d = a + fib[j - 1] / fib[j] * L
        if retained is not None:
            if retained[1] == "d":
                d = retained[0]
            else:
                c = retained[0]
        if not a < c < d < b:
            reason = STOP_ROUNDING
            break
        if not orc.can_afford([c, d], FINAL_RESERVE + 1):
            reason = STOP_BUDGET
            break
        fc, fd = orc(c), orc(d)
        a_new, b_new, kept = compare(a, b, c, d, fc, fd)
        k += 1
        record(history, k, a, b, c, d, fc, fd, kept, a_new, b_new, ratio=f"F{j-1}/F{j}")
        retained = (c, "d") if kept == "[a,d]" else (d, "c")
        a, b = a_new, b_new
    if reason is None:
        xm = 0.5 * (a + b) if retained is None else retained[0]
        c, d = _fibonacci_last_step(b, xm, delta)
        if not a < c < d < b:
            reason = STOP_ROUNDING
        elif not orc.can_afford([c, d], FINAL_RESERVE):
            reason = STOP_BUDGET
        else:
            fc, fd = orc(c), orc(d)
            a_new, b_new, kept = compare(a, b, c, d, fc, fd)
            k += 1
            record(history, k, a, b, c, d, fc, fd, kept, a_new, b_new, ratio="последний (δ)")
            a, b = a_new, b_new
            if budget is not None:
                reason = STOP_BUDGET
            elif b - a <= 2 * eps:
                reason = STOP_ACCURACY
            else:
                reason = STOP_PLAN_DONE
    return finish("Фибоначчи", orc, a, b, k, reason, eps, history, params)


METHODS = {
    "сетка": grid_search,
    "дихотомия": dichotomy,
    "золотое сечение": golden_section,
    "Фибоначчи": fibonacci_search,
}
