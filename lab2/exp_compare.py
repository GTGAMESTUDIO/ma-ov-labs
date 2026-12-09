import math

import matplotlib.pyplot as plt
import pandas as pd

from functions import F0, F3, F6, FB, MAIN_SET
from methods import METHODS, TAU, fibonacci_index_for_eps, grid_nodes_for_eps
from oracle import STOP_GRID_LIMIT
from report_utils import save_plot, save_table

EPS_LIST = (1e-2, 1e-4, 1e-6)
BUDGETS = (10, 20, 40)
METHOD_STYLE = {"сетка": "o", "дихотомия": "s", "золотое сечение": "^", "Фибоначчи": "D"}


def nf_theory(method, length, eps):
    if method == "сетка":
        return grid_nodes_for_eps(0.0, length, eps)
    if method == "дихотомия":
        delta = eps
        n = math.ceil(math.log2((length - delta) / (2 * eps - delta)))
        return 2 + 2 * n + 1
    if method == "золотое сечение":
        s = math.ceil(math.log(2 * eps / length) / math.log(TAU))
        return 2 + (s + 1) + 1
    n = fibonacci_index_for_eps(length, eps, 0.5 * eps)
    return 2 + n + 1


def run_row(tf, method_name, eps=None, budget=None):
    res = METHODS[method_name](tf.f, tf.a, tf.b, eps=eps, budget=budget)
    if res.stop_reason == STOP_GRID_LIMIT:
        return {"функция": tf.name, "метод": method_name, "ε_x": eps, "бюджет N": budget,
                "Nf": f"{res.params['nf_theory']} (теор.)", "Nf_num": res.params["nf_theory"],
                "итераций": None, "L": None, "x̂": None, "E_x": None, "E_f": None,
                "остановка": "превышен лимит 1e5", "точность достигнута": False}
    ex, ef = tf.errors(res.x_hat)
    return {"функция": tf.name, "метод": method_name, "ε_x": eps, "бюджет N": budget,
            "Nf": res.nf, "Nf_num": res.nf, "итераций": res.iterations, "L": res.length,
            "x̂": res.x_hat, "E_x": ex, "E_f": ef, "остановка": res.stop_reason,
            "точность достигнута": res.accuracy_reached}


def task_eps(summary):
    rows = []
    for tf in MAIN_SET:
        for eps in EPS_LIST:
            for m in METHODS:
                row = run_row(tf, m, eps=eps)
                row["Nf теория"] = nf_theory(m, tf.b - tf.a, eps)
                rows.append(row)
    df = pd.DataFrame(rows)
    cols = ["функция", "метод", "ε_x", "Nf", "Nf теория", "итераций", "L", "x̂", "E_x", "E_f",
            "остановка", "точность достигнута"]
    save_table(df[cols], "4_2_eps_table", "Задание 4.2: заданная точность")
    pivot = df[df["функция"] == "f3"].pivot(index="метод", columns="ε_x", values="Nf")
    pivot = pivot.reset_index()
    pivot.columns = ["метод"] + [f"Nf при ε={e:g}" for e in pivot.columns[1:]]
    save_table(pivot, "4_2_nf_pivot", "Nf в зависимости от ε (f3; для остальных f так же, "
                                      "кроме +1 у сетки при минимуме на краю)")
    summary["task4_eps"] = df[cols].to_dict(orient="records")
    return df


def task_special(summary):
    rows = []
    for tf in (F0, FB):
        for m in METHODS:
            rows.append(run_row(tf, m, eps=1e-4))
    df = pd.DataFrame(rows)
    cols = ["функция", "метод", "Nf", "L", "x̂", "E_x", "E_f", "остановка"]
    save_table(df[cols], "4_1_special", "Задание 4.1: f0 = 1 и граничный минимум (x−2)², ε = 1e-4")
    summary["task4_special"] = df[cols].to_dict(orient="records")


def task_budget(summary):
    rows = []
    for tf in (F3, F6):
        for n_budget in BUDGETS:
            for m in METHODS:
                rows.append(run_row(tf, m, budget=n_budget))
    df = pd.DataFrame(rows)
    cols = ["функция", "метод", "бюджет N", "Nf", "итераций", "L", "x̂", "E_x", "E_f", "остановка",
            "точность достигнута"]
    save_table(df[cols], "4_3_budget_table", "Задание 4.3: заданный бюджет",
               "Резерв: 2 вычисления на концах + 1 на финальное f(x̂); внутренние шаги ≤ N − 3. "
               "Остановка «бюджет» не означает достижения какой-либо точности.")
    summary["task4_budget"] = df[cols].to_dict(orient="records")
    return df


def _plot_nf_vs_eps(df_eps):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sub = df_eps[df_eps["функция"] == "f3"]
    for m, mk in METHOD_STYLE.items():
        s = sub[sub["метод"] == m]
        ax.loglog(s["ε_x"], s["Nf_num"], mk + "-", label=m)
    ax.invert_xaxis()
    ax.axhline(1e5, color="gray", ls=":", lw=1, label="лимит сетки 1e5")
    ax.set_xlabel("требуемая точность ε_x")
    ax.set_ylabel("Nf (для сетки при ε=1e-6 — теоретическое)")
    ax.set_title("Затраты в зависимости от точности (f3)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save_plot(fig, "4_nf_vs_eps.png")


def _plot_errors_vs_cost(df_eps):
    ok = df_eps.dropna(subset=["L"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for m, mk in METHOD_STYLE.items():
        s = ok[ok["метод"] == m]
        axes[0].loglog(s["Nf_num"], s["L"], mk, label=m, alpha=0.8)
        axes[1].loglog(s["Nf_num"], s["E_x"].clip(lower=1e-17), mk, label=m, alpha=0.8)
        axes[2].loglog(s["Nf_num"], s["E_f"].clip(lower=1e-30), mk, label=m, alpha=0.8)
    nf = [8, 15, 25, 36]
    axes[0].loglog(nf, [4 * TAU ** (n - 4) for n in nf], "k:", label="4·τ^(Nf−4)")
    axes[0].loglog([400, 40000], [8 / 400, 8 / 40000], "k--", lw=0.8, label="сетка: 8/Nf")
    titles = ("итоговая длина L", "E_x (0 заменён на 1e-17)", "E_f (0 заменён на 1e-30)")
    for ax, t in zip(axes, titles):
        ax.set_xlabel("Nf")
        ax.set_title(t + " от затрат")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    save_plot(fig, "4_errors_vs_cost.png")


def _plot_budget(df_budget):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, fname in zip(axes, ("f3", "f6")):
        s0 = df_budget[df_budget["функция"] == fname]
        for m, mk in METHOD_STYLE.items():
            s = s0[s0["метод"] == m]
            ax.semilogy(s["бюджет N"], s["L"], mk + "-", label=f"{m}: L")
            ax.semilogy(s["бюджет N"], s["E_x"].clip(lower=1e-17), mk + ":", alpha=0.6,
                        label=f"{m}: E_x")
        ax.set_xlabel("бюджет N")
        ax.set_title(f"{fname}: длина интервала и E_x при заданном бюджете")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    save_plot(fig, "4_budget.png")


def run(summary):
    print("[4] сравнение функций, точности и бюджета")
    task_special(summary)
    df_eps = task_eps(summary)
    df_budget = task_budget(summary)
    _plot_nf_vs_eps(df_eps)
    _plot_errors_vs_cost(df_eps)
    _plot_budget(df_budget)


if __name__ == "__main__":
    run({})
