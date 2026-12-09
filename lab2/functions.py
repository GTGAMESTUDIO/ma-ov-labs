from dataclasses import dataclass
from typing import Callable

C = 0.37
R = 0.4
A0, B0 = -2.0, 2.0


@dataclass(frozen=True)
class TestFunction:
    name: str
    formula: str
    f: Callable[[float], float]
    f_star: float
    x_star: str
    dist: Callable[[float], float]
    monotonic: str
    a: float = A0
    b: float = B0

    def errors(self, x_hat: float):
        return self.dist(x_hat), self.f(x_hat) - self.f_star


def _g(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


F1 = TestFunction("f1", "x", lambda x: x, -2.0, "{−2}", lambda x: abs(x + 2.0),
                  "строго возрастает на [−2, 2]")
F2 = TestFunction("f2", "−x", lambda x: -x, -2.0, "{2}", lambda x: abs(x - 2.0),
                  "строго убывает на [−2, 2]")
F3 = TestFunction("f3", "(x−c)²", lambda x: (x - C) ** 2, 0.0, "{0.37}", lambda x: abs(x - C),
                  "убывает на [−2, c], возрастает на [c, 2]")
F4 = TestFunction("f4", "|x−c|", lambda x: abs(x - C), 0.0, "{0.37}", lambda x: abs(x - C),
                  "убывает на [−2, c], возрастает на [c, 2]")
F5 = TestFunction("f5", "(x−c)⁴", lambda x: (x - C) ** 4, 0.0, "{0.37}", lambda x: abs(x - C),
                  "убывает на [−2, c], возрастает на [c, 2]")
F6 = TestFunction("f6", "(max{|x−c|−r, 0})²", lambda x: max(abs(x - C) - R, 0.0) ** 2, 0.0,
                  "[c−r, c+r] = [−0.03, 0.77]", lambda x: max(abs(x - C) - R, 0.0),
                  "убывает на [−2, −0.03], 0 на [−0.03, 0.77], возрастает на [0.77, 2]")
F0 = TestFunction("f0", "1", lambda x: 1.0, 1.0, "[−2, 2]", lambda x: 0.0, "постоянна")
FB = TestFunction("fb", "(x−2)²", lambda x: (x - 2.0) ** 2, 0.0, "{2} (граничный)",
                  lambda x: abs(x - 2.0), "строго убывает на [−2, 2]")
G_FULL = TestFunction("g[−2,2]", "min{(x−1.2)², (x+0.8)²+0.15}", _g, 0.0, "{1.2}",
                      lambda x: abs(x - 1.2), "НЕ унимодальна: ↓ до −0.8, ↑ до 0.1625, ↓ до 1.2, ↑")
G_HALF = TestFunction("g[0.5,2]", "min{(x−1.2)², (x+0.8)²+0.15}", _g, 0.0, "{1.2}",
                      lambda x: abs(x - 1.2), "унимодальна: g=(x−1.2)² на [0.5, 2]", 0.5, 2.0)

MAIN_SET = [F1, F2, F3, F4, F5, F6]
