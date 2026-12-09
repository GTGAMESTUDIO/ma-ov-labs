import math

from methods import check_args, start
from oracle import STOP_ACCURACY, STOP_BUDGET, STOP_MAX_ITER, Result

CGOLD = (3.0 - math.sqrt(5.0)) / 2.0

STEP_GOLDEN = "золотой"
STEP_PARABOLIC = "параболический"


def parabola_vertex(x, fx, w, fw, v, fv):
    r = (x - w) * (fx - fv)
    t = (x - v) * (fx - fw)
    p = (x - v) * t - (x - w) * r
    q = 2.0 * (t - r)
    if x == w or x == v or w == v:
        return p, q, 0.0
    curvature = ((fw - fx) / (w - x) - (fv - fx) / (v - x)) / (w - v)
    return p, q, curvature


def _try_parabolic(a, b, x, fx, w, fw, v, fv, e, tol):
    if abs(e) <= tol:
        return None
    p, q, curvature = parabola_vertex(x, fx, w, fw, v, fv)
    if curvature <= 0 or q == 0:
        return None
    step = -p / q
    if abs(step) >= 0.5 * abs(e):
        return None
    u = x + step
    if not (a + 2 * tol <= u <= b - 2 * tol):
        return None
    return step


def brent(f, a, b, eps=None, budget=None, max_iter=1000):
    check_args(a, b, eps, budget)
    tol = 0.5 * eps if eps else 1e-10 * (b - a)
    orc = start(f, a, b, budget)
    x = w = v = a + CGOLD * (b - a)
    fx = fw = fv = orc(x)
    d = e = 0.0
    history = [{"k": 0, "a_new": a, "b_new": b, "L": b - a, "u": x, "type": "старт"}]
    k, reason = 0, None
    while True:
        m = 0.5 * (a + b)
        if max(x - a, b - x) <= 2 * tol:
            reason = STOP_ACCURACY
            break
        if k >= max_iter:
            reason = STOP_MAX_ITER
            break
        step = _try_parabolic(a, b, x, fx, w, fw, v, fv, e, tol)
        if step is not None:
            e, d, kind = d, step, STEP_PARABOLIC
        else:
            e = (b - x) if x < m else (a - x)
            d, kind = CGOLD * e, STEP_GOLDEN
        u = x + d if abs(d) >= tol else x + math.copysign(tol, d if d else (m - x))
        if not orc.can_afford([u], reserve=0):
            reason = STOP_BUDGET
            break
        fu = orc(u)
        k += 1
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        history.append({"k": k, "u": u, "fu": fu, "type": kind, "a_new": a, "b_new": b,
                        "L": b - a, "x": x})
    reached = reason == STOP_ACCURACY
    return Result("Брент", x, fx, a, b, k, orc.nf, reason, reached, history,
                  {"eps": eps, "budget": budget, "tol": tol,
                   "criterion": "max(x−a, b−x) <= 2·tol, tol = eps/2"})
