import matplotlib.pyplot as plt
import pandas as pd

from functions import F3
from methods import TAU, dichotomy, fib_numbers, fibonacci_search, golden_section
from report_utils import save_plot, save_table

EPS = 1e-6


def ratios(res):
    ls = [h["L"] for h in res.history]
    return ls, [l2 / l1 for l1, l2 in zip(ls, ls[1:])]


def theory_dichotomy(ls, delta):
    return [0.5 + delta / (2 * L) for L in ls[:-1]]


def theory_fibonacci(res):
    n = res.params["n"]
    fib = fib_numbers(n)
    out = [fib[j - 1] / fib[j] for j in range(n, 2, -1)]
    return out + [float("nan")]


def run(summary):
    print("[3] интервал неопределённости")
    f, a, b = F3.f, F3.a, F3.b
    dich = dichotomy(f, a, b, eps=EPS)
    gold = golden_section(f, a, b, eps=EPS)
    fib = fibonacci_search(f, a, b, eps=EPS)
    fib_small = fibonacci_search(f, a, b, eps=1e-2)
    dich_long = {d: dichotomy(f, a, b, eps=0.0, delta=d, max_iter=45) for d in (1e-2, 1e-4, 1e-6)}

    rows = []
    for name, res, theo in (
        (f"дихотомия δ={EPS:g}", dich, theory_dichotomy(ratios(dich)[0], dich.params["delta"])),
        ("золотое сечение", gold, [TAU] * res_len(gold)),
        (f"Фибоначчи n={fib.params['n']}", fib, theory_fibonacci(fib)),
        (f"Фибоначчи n={fib_small.params['n']}", fib_small, theory_fibonacci(fib_small)),
    ):
        ls, rs = ratios(res)
        for k, r in enumerate(rs):
            rows.append([name, k, ls[k], ls[k + 1], r, theo[k] if k < len(theo) else float("nan")])
    for d, res in dich_long.items():
        ls, rs = ratios(res)
        theo = theory_dichotomy(ls, d)
        for k, r in enumerate(rs):
            rows.append([f"дихотомия δ={d:g} (45 итераций)", k, ls[k], ls[k + 1], r, theo[k]])
    df = pd.DataFrame(rows, columns=["метод", "k", "L_k", "L_{k+1}", "r_k", "r_k теория"])
    save_table(df, "3_ratios_full", "Задание 3: длины и отношения соседних длин")

    summ = []
    for name, res in (("дихотомия", dich), ("золотое сечение", gold), ("Фибоначчи", fib),
                      ("Фибоначчи (ε=1e-2)", fib_small)):
        ls, rs = ratios(res)
        summ.append([name, res.iterations, res.nf, ls[-1], rs[0], rs[len(rs) // 2], rs[-1],
                     (ls[-1] / ls[0]) ** (1 / len(rs)), (ls[-1] / ls[0]) ** (1 / (res.nf - 3))])
    df_s = pd.DataFrame(summ, columns=["метод", "итераций", "Nf", "L итог", "r_0", "r в середине",
                                       "r последний", "средний r за итерацию",
                                       "средний r за вычисление"])
    save_table(df_s, "3_summary", "Задание 3: сводка (ε = 1e-6)",
               "Средний r за вычисление = (L_итог/L_0)^(1/(Nf−3)): дихотомия тратит 2 вычисления "
               "на шаг, поэтому её «цена» за вычисление ≈ √0.5 ≈ 0.707 > τ ≈ 0.618.")
    summary["task3"] = df_s.to_dict(orient="records")
    _plots(dich, gold, fib, fib_small, dich_long)


def res_len(res):
    return len(res.history) - 1


def _plots(dich, gold, fib, fib_small, dich_long):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for res, lab, st in ((dich, "дихотомия δ=1e-6", "o-"), (gold, "золотое сечение", "s-"),
                         (fib, f"Фибоначчи n={fib.params['n']}", "^-")):
        ls, rs = ratios(res)
        axes[0].semilogy(range(len(ls)), ls, st, ms=3, label=lab)
        axes[1].plot(range(len(rs)), rs, st, ms=3, label=lab)
    axes[0].axhline(2 * EPS, color="gray", ls=":", label="2ε")
    axes[0].set_xlabel("итерация k")
    axes[0].set_ylabel("L_k")
    axes[0].set_title("Длина интервала неопределённости")
    axes[1].axhline(TAU, color="gray", ls="--", lw=1, label="τ ≈ 0.618")
    axes[1].axhline(0.5, color="gray", ls=":", lw=1, label="1/2")
    axes[1].set_xlabel("итерация k")
    axes[1].set_ylabel("r_k = L_{k+1}/L_k")
    axes[1].set_title("Отношение соседних длин")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    save_plot(fig, "3_L_and_r.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for d, res in dich_long.items():
        ls, rs = ratios(res)
        axes[0].semilogy(range(len(ls)), ls, "-o", ms=2, label=f"δ={d:g}")
        axes[0].axhline(d, ls=":", lw=0.8, color=axes[0].lines[-1].get_color())
        axes[1].plot(range(len(rs)), rs, "-o", ms=2, label=f"δ={d:g}")
    axes[0].set_title("Дихотомия: L_k → δ (пунктир — уровень δ)")
    axes[0].set_xlabel("k")
    axes[1].axhline(0.5, color="gray", ls=":", lw=1)
    axes[1].axhline(1.0, color="gray", ls="--", lw=1)
    axes[1].set_title("Дихотомия: r_k = 1/2 + δ/(2L_k) → 1")
    axes[1].set_xlabel("k")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    save_plot(fig, "3_dichotomy_delta.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for res, lab in ((fib, f"n={fib.params['n']}"), (fib_small, f"n={fib_small.params['n']}")):
        _, rs = ratios(res)
        ax.plot(range(len(rs)), rs, "o-", ms=3, label=f"Фибоначчи {lab}")
    ax.axhline(TAU, color="gray", ls="--", lw=1, label="τ")
    ax.axhline(0.5, color="gray", ls=":", lw=1, label="1/2")
    ax.set_xlabel("k")
    ax.set_ylabel("r_k")
    ax.set_title("Фибоначчи: r_k = F_{j−1}/F_j зависит от n и k")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    save_plot(fig, "3_fibonacci_r.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for res, lab in ((dich, "дихотомия"), (gold, "золотое сечение"), (fib, "Фибоначчи")):
        nf_axis = _nf_per_step(res)
        ax.semilogy(nf_axis, [h["L"] for h in res.history], "o-", ms=3, label=lab)
    ax.set_xlabel("число вычислений f (без финального)")
    ax.set_ylabel("L")
    ax.set_title("Длина интервала в зависимости от затрат")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    save_plot(fig, "3_L_vs_cost.png")


def _nf_per_step(res):
    seen, out = set(), []
    nf = 2
    for h in res.history:
        for key in ("c", "d"):
            if key in h and h[key] not in seen:
                seen.add(h[key])
                nf += 1
        out.append(nf)
    return out


if __name__ == "__main__":
    run({})
