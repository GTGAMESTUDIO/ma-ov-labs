import math
import time


def md_table(headers, rows) -> str:
    def fmt(v):
        if isinstance(v, float):
            if math.isinf(v):
                return "+∞" if v > 0 else "−∞"
            if v != 0 and (abs(v) >= 1e6 or abs(v) < 1e-3):
                return f"{v:.3e}"
            return f"{v:.4g}"
        return str(v)

    lines = ["| " + " | ".join(map(str, headers)) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def best_time(func, *args, repeats: int = 3, budget_s: float = 2.0):
    best, result = math.inf, None
    for i in range(repeats):
        t0 = time.perf_counter()
        result = func(*args)
        dt = time.perf_counter() - t0
        best = min(best, dt)
        if dt * (i + 2) > budget_s:
            break
    return best, result


def loglog_slope(xs, ys) -> float:
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    num = sum((u - mx) * (v - my) for u, v in zip(lx, ly))
    den = sum((u - mx) ** 2 for u in lx)
    return num / den
