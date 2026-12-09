import unittest

from brent import brent, parabola_vertex
from functions import F0, F1, F2, F3, F6, FB, MAIN_SET
from methods import METHODS, TAU, dichotomy, fib_numbers, fibonacci_search, golden_section, grid_search
from oracle import STOP_ACCURACY, STOP_BUDGET, STOP_GRID_LIMIT, BudgetExceeded, Oracle

ALL_METHODS = {**METHODS, "Брент": brent}


class TestOracle(unittest.TestCase):
    def test_cache_does_not_increase_nf(self):
        calls = []
        orc = Oracle(lambda x: calls.append(x) or x * x)
        orc(1.0)
        orc(1.0)
        orc(2.0)
        self.assertEqual(orc.nf, 2)
        self.assertEqual(len(calls), 2)

    def test_budget_is_hard(self):
        orc = Oracle(lambda x: x, budget=1)
        orc(0.0)
        with self.assertRaises(BudgetExceeded):
            orc(1.0)


class TestMethodsAccuracy(unittest.TestCase):
    def test_all_methods_reach_eps_on_unimodal(self):
        for tf in MAIN_SET + [F0, FB]:
            for eps in (1e-2, 1e-4):
                for name, method in ALL_METHODS.items():
                    res = method(tf.f, tf.a, tf.b, eps=eps)
                    ex, ef = tf.errors(res.x_hat)
                    self.assertEqual(res.stop_reason, STOP_ACCURACY, (tf.name, name, eps))
                    self.assertTrue(res.accuracy_reached)
                    self.assertLessEqual(res.length, 2 * eps * (1 + 1e-9), (tf.name, name))
                    self.assertLessEqual(ex, eps * (1 + 1e-9), (tf.name, name, eps, res.x_hat))
                    self.assertGreaterEqual(ef, -1e-15)

    def test_grid_limit(self):
        res = grid_search(F3.f, -2, 2, eps=1e-6)
        self.assertEqual(res.stop_reason, STOP_GRID_LIMIT)
        self.assertEqual(res.nf, 0)
        self.assertEqual(res.params["nf_theory"], 4_000_002)

    def test_golden_ratio_constant(self):
        res = golden_section(F3.f, -2, 2, eps=1e-6)
        ratios = [h2["L"] / h1["L"] for h1, h2 in zip(res.history, res.history[1:])]
        for r in ratios:
            self.assertAlmostEqual(r, TAU, places=6)

    def test_golden_reuses_one_point(self):
        res = golden_section(F3.f, -2, 2, eps=1e-6)
        self.assertEqual(res.nf, 2 + 2 + (res.iterations - 1) + 1)

    def test_dichotomy_recurrence(self):
        delta = 1e-3
        res = dichotomy(F3.f, -2, 2, eps=0.0, delta=delta, max_iter=30)
        for h1, h2 in zip(res.history, res.history[1:]):
            self.assertAlmostEqual(h2["L"], 0.5 * (h1["L"] + delta), places=12)

    def test_fibonacci_final_length(self):
        res = fibonacci_search(F3.f, -2, 2, eps=1e-4)
        n, fn = res.params["n"], res.params["F_n"]
        self.assertEqual(fn, fib_numbers(n)[n])
        self.assertLessEqual(res.length, 4 / fn + res.params["delta"] + 1e-12)
        self.assertEqual(res.nf, 2 + n + 1)


class TestBudget(unittest.TestCase):
    def test_budget_never_exceeded(self):
        for tf in (F3, F6):
            for n_budget in (10, 20, 40):
                for name, method in METHODS.items():
                    res = method(tf.f, tf.a, tf.b, budget=n_budget)
                    self.assertLessEqual(res.nf, n_budget, (tf.name, name, n_budget))
                    self.assertEqual(res.stop_reason, STOP_BUDGET, (tf.name, name, n_budget))
                    self.assertFalse(res.accuracy_reached)


class TestBrent(unittest.TestCase):
    def test_brent_respects_budget(self):
        for n_budget in (10, 20, 40):
            res = brent(F6.f, -2, 2, budget=n_budget)
            self.assertLessEqual(res.nf, n_budget)

    def test_parabola_vertex_exact_on_quadratic(self):
        def f(x):
            return 3 * (x - 0.7) ** 2 + 1

        x, w, v = 0.1, 1.5, 0.9
        p, q, curv = parabola_vertex(x, f(x), w, f(w), v, f(v))
        self.assertAlmostEqual(x - p / q, 0.7, places=12)
        self.assertAlmostEqual(curv, 3.0, places=9)

    def test_parabolic_steps_used_on_quadratic(self):
        res = brent(F3.f, -2, 2, eps=1e-6)
        kinds = [h["type"] for h in res.history[1:]]
        self.assertIn("параболический", kinds)
        self.assertLess(res.nf, golden_section(F3.f, -2, 2, eps=1e-6).nf)


class TestSpecialCases(unittest.TestCase):
    def test_monotone_functions_go_to_ends(self):
        for tf, end in ((F1, -2.0), (F2, 2.0)):
            res = golden_section(tf.f, -2, 2, eps=1e-4)
            self.assertLessEqual(abs(res.x_hat - end), 1e-4)

    def test_f6_lands_on_plateau(self):
        res = golden_section(F6.f, -2, 2, eps=1e-4)
        self.assertLessEqual(F6.dist(res.x_hat), 1e-4)
        self.assertLessEqual(abs(res.a - (0.37 - 0.4)), 2e-4)


if __name__ == "__main__":
    unittest.main()
