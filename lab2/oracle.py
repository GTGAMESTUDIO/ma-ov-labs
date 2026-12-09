from dataclasses import dataclass, field

STOP_ACCURACY = "точность"
STOP_BUDGET = "бюджет"
STOP_ROUNDING = "округление"
STOP_MAX_ITER = "лимит итераций"
STOP_GRID_LIMIT = "превышен лимит"
STOP_PLAN_DONE = "план исчерпан"


class BudgetExceeded(RuntimeError):
    pass


class Oracle:
    def __init__(self, f, budget=None):
        if budget is not None and budget < 0:
            raise ValueError("бюджет не может быть отрицательным")
        self._f = f
        self._cache = {}
        self.nf = 0
        self.budget = budget

    def __call__(self, x: float) -> float:
        if x in self._cache:
            return self._cache[x]
        if self.budget is not None and self.nf >= self.budget:
            raise BudgetExceeded(f"бюджет {self.budget} исчерпан")
        value = self._f(x)
        self.nf += 1
        self._cache[x] = value
        return value

    def known(self, x: float) -> bool:
        return x in self._cache

    def new_points(self, xs) -> int:
        return len({x for x in xs if x not in self._cache})

    def can_afford(self, xs, reserve: int = 0) -> bool:
        if self.budget is None:
            return True
        return self.nf + self.new_points(xs) + reserve <= self.budget


@dataclass
class Result:
    method: str
    x_hat: float | None
    f_hat: float | None
    a: float | None
    b: float | None
    iterations: int
    nf: int
    stop_reason: str
    accuracy_reached: bool
    history: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def length(self):
        return None if self.a is None else self.b - self.a


def finish(method, orc, a, b, iterations, reason, eps, history, params, x_hat=None):
    if x_hat is None:
        x_hat = 0.5 * (a + b)
    f_hat = orc(x_hat)
    reached = reason == STOP_ACCURACY and eps is not None and (b - a) <= 2 * eps
    return Result(method, x_hat, f_hat, a, b, iterations, orc.nf, reason, reached, history, params)
