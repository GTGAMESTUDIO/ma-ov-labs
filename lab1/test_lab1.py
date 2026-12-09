import math
import random
import unittest

from counting import (
    FULL_METHODS, SPARSE_METHODS, binpow, binpow_mults, count_fastpow_py, count_iter,
    naive_pow, sparse_ys,
)
from sensitivity import kappa_lab, perturbations, sensitivity, strict_sensitivity


def brute(a, b, c, ys=None):
    ys = range(b) if ys is None else ys
    return sum(1 for y in ys if (1 if y == 0 else (a ** y) % b) == c)


class TestCounting(unittest.TestCase):
    def test_power_helpers(self):
        for a, y, b in [(0, 0, 7), (0, 5, 7), (2, 10, 1000), (3, 0, 2), (12345, 77, 99991)]:
            self.assertEqual(naive_pow(a, y, b), pow(a, y, b))
            self.assertEqual(binpow(a, y, b), pow(a, y, b))

    def test_zero_pow_zero_is_one(self):
        self.assertEqual(count_iter(0, 7, 1), 1)
        self.assertEqual(count_iter(0, 7, 0), 6)

    def test_full_methods_agree_with_bruteforce(self):
        rng = random.Random(1)
        for _ in range(300):
            b = rng.randint(2, 60)
            a, c = rng.randrange(b), rng.randrange(b)
            expected = brute(a, b, c)
            for name, f in FULL_METHODS.items():
                self.assertEqual(f(a, b, c), expected, (name, a, b, c))
            self.assertEqual(count_fastpow_py(a, b, c), expected)

    def test_sparse_methods_agree(self):
        rng = random.Random(2)
        for b in [2, 3, 10, 499, 500, 501, 1000, 5003]:
            for _ in range(3):
                a, c = rng.randrange(b), rng.randrange(b)
                vals = {name: f(a, b, c) for name, f in SPARSE_METHODS.items()}
                self.assertEqual(len(set(vals.values())), 1, (a, b, c, vals))
                self.assertEqual(vals["count_sp_fastpow"], brute(a, b, c, sparse_ys(b)))

    def test_sparse_set_is_full_range_for_small_b(self):
        self.assertEqual(sparse_ys(300), list(range(300)))
        self.assertEqual(len(sparse_ys(10**6)), 500)

    def test_validation(self):
        with self.assertRaises(ValueError):
            count_iter(1, 1, 0)
        with self.assertRaises(ValueError):
            count_iter(7, 7, 0)
        with self.assertRaises(TypeError):
            count_iter(1.0, 7, 0)

    def test_binpow_mults(self):
        self.assertEqual(binpow_mults(0), 0)
        self.assertEqual(binpow_mults(1), 2)
        self.assertEqual(binpow_mults(8), 5)


class TestSensitivity(unittest.TestCase):
    def test_perturbations_count_and_b_floor(self):
        self.assertEqual(len(perturbations(1, 5, 2)), 6)
        labels = [lab for lab, _ in perturbations(1, 2, 1)]
        self.assertNotIn("b-1", labels)
        self.assertIn(("b-1", (1, 6, 0)), perturbations(1, 7, 6))

    def test_regularized_vs_strict(self):
        p, q = (2, 7, 3), (2, 7, 4)
        self.assertTrue(math.isinf(strict_sensitivity(0, 2, p, q)))
        self.assertAlmostEqual(sensitivity(0, 2, p, q), 2 / (1 / 3))
        self.assertIsNone(sensitivity(1, 1, p, p))

    def test_kappa_zero_when_n_constant(self):
        res = kappa_lab(count_iter, 1, 5, 2)
        self.assertEqual(len(res["details"]), 6)
        expected = max(d["S"] for d in res["details"])
        self.assertEqual(res["kappa"], expected)


if __name__ == "__main__":
    unittest.main()
