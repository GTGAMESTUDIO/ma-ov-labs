K_SPARSE = 500


def validate(a: int, b: int, c: int) -> None:
    for name, value in (("a", a), ("b", b), ("c", c)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} должно быть int, получено {type(value).__name__}")
    if b < 2:
        raise ValueError(f"b должно быть >= 2, получено b={b}")
    if not 0 <= a < b:
        raise ValueError(f"a должно лежать в [0, b-1], получено a={a}, b={b}")
    if not 0 <= c < b:
        raise ValueError(f"c должно лежать в [0, b-1], получено c={c}, b={b}")


def naive_pow(a: int, y: int, b: int) -> int:
    r = 1 % b
    for _ in range(y):
        r = r * a % b
    return r


def binpow(a: int, y: int, b: int) -> int:
    r = 1 % b
    base = a % b
    while y:
        if y & 1:
            r = r * base % b
        base = base * base % b
        y >>= 1
    return r


def count_naive(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    return sum(1 for y in range(b) if naive_pow(a, y, b) == c)


def count_fastpow(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    return sum(1 for y in range(b) if pow(a, y, b) == c)


def count_fastpow_py(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    return sum(1 for y in range(b) if binpow(a, y, b) == c)


def count_iter(a: int, b: int, c: int) -> int:
    validate(a, b, c)
    count = 0
    r = 1 % b
    for _ in range(b):
        if r == c:
            count += 1
        r = r * a % b
    return count


def sparse_ys(b: int, k: int = K_SPARSE) -> list:
    if k < 2:
        raise ValueError("k должно быть >= 2")
    return sorted({(i * (b - 1)) // (k - 1) for i in range(k)})


def count_sp_naive(a: int, b: int, c: int, k: int = K_SPARSE) -> int:
    validate(a, b, c)
    return sum(1 for y in sparse_ys(b, k) if naive_pow(a, y, b) == c)


def count_sp_fastpow(a: int, b: int, c: int, k: int = K_SPARSE) -> int:
    validate(a, b, c)
    return sum(1 for y in sparse_ys(b, k) if pow(a, y, b) == c)


def count_sp_iter(a: int, b: int, c: int, k: int = K_SPARSE) -> int:
    validate(a, b, c)
    ys = set(sparse_ys(b, k))
    count = 0
    r = 1 % b
    for y in range(b):
        if r == c and y in ys:
            count += 1
        r = r * a % b
    return count


def binpow_mults(y: int) -> int:
    return y.bit_length() + bin(y).count("1") if y else 0


def mults_naive(ys) -> int:
    return sum(ys)


def mults_fastpow(ys) -> int:
    return sum(binpow_mults(y) for y in ys)


def mults_iter(b: int) -> int:
    return b


FULL_METHODS = {
    "count_naive": count_naive,
    "count_fastpow": count_fastpow,
    "count_iter": count_iter,
}

SPARSE_METHODS = {
    "count_sp_naive": count_sp_naive,
    "count_sp_fastpow": count_sp_fastpow,
    "count_sp_iter": count_sp_iter,
}
