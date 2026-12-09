import matplotlib.pyplot as plt
import pandas as pd

from functions import G_FULL, G_HALF
from methods import METHODS
from report_utils import save_plot, save_table, save_text

EPS = 1e-4
X_GLOBAL = 1.2
X_SWITCH = 0.1625


def first_exclusion(res):
    for h in res.history[1:]:
        if "c" not in h:
            continue
        if h["a"] <= X_GLOBAL <= h["b"] and not h["a_new"] <= X_GLOBAL <= h["b_new"]:
            return h
    return None


def run(summary):
    print("[5] без унимодальности")
    rows, hist_text = [], []
    for tf in (G_FULL, G_HALF):
        for name, method in METHODS.items():
            res = method(tf.f, tf.a, tf.b, eps=EPS)
            ex, ef = tf.errors(res.x_hat)
            excl = first_exclusion(res)
            excl_txt = "—"
            if excl is not None:
                rel = "≤" if excl["fc"] <= excl["fd"] else ">"
                excl_txt = (f"шаг {excl['k']}: g(c={excl['c']:.6g})={excl['fc']:.6g} {rel} "
                            f"g(d={excl['d']:.6g})={excl['fd']:.6g} ⇒ {excl['kept']} = "
                            f"[{excl['a_new']:.6g}, {excl['b_new']:.6g}]")
            rows.append([tf.name, name, res.nf, res.length, res.x_hat, res.f_hat, ex, ef,
                         res.stop_reason, excl_txt])
            if name != "сетка":
                hist_text.append(_history_md(tf.name, name, res))
    df = pd.DataFrame(rows, columns=["отрезок", "метод", "Nf", "L", "x̂", "g(x̂)", "E_x", "E_f",
                                     "остановка", "первое исключение x*=1.2"])
    save_table(df, "5_nonunimodal", f"Задание 5: g при ε = {EPS:g}",
               "Длина L ≤ 2ε у всех последовательных методов, но на [−2, 2] E_x ≈ 2 — "
               "малый интервал ничего не говорит о глобальном минимуме без унимодальности.")
    save_text("5_histories.md", "\n".join(hist_text))
    summary["task5"] = df.to_dict(orient="records")
    _plot(df)


def _history_md(seg, name, res, max_rows=12):
    lines = [f"### {seg}, {name}\n", "| k | a | b | c | d | g(c) | g(d) | оставлен | 1.2 внутри? |",
             "|---|---|---|---|---|---|---|---|---|"]
    for h in res.history[1:max_rows + 1]:
        inside = "да" if h["a_new"] <= X_GLOBAL <= h["b_new"] else "**нет**"
        lines.append(f"| {h['k']} | {h['a']:.6g} | {h['b']:.6g} | {h['c']:.6g} | {h['d']:.6g} | "
                     f"{h['fc']:.6g} | {h['fd']:.6g} | {h['kept']} | {inside} |")
    if len(res.history) - 1 > max_rows:
        last = res.history[-1]
        lines.append(f"| … | | | | | | | | |\n| {last['k']} | итог | [{last['a_new']:.8g}, "
                     f"{last['b_new']:.8g}] | | | | | | |")
    return "\n".join(lines) + "\n"


def _plot(df):
    xs = [-2 + 4 * i / 2000 for i in range(2001)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, tf in zip(axes, (G_FULL, G_HALF)):
        grid = [x for x in xs if tf.a <= x <= tf.b]
        ax.plot(grid, [tf.f(x) for x in grid], "k-", lw=1.5, label="g(x)")
        if tf.a < X_SWITCH < tf.b:
            ax.axvline(X_SWITCH, color="gray", ls=":", lw=1, label="смена ветви x=0.1625")
        sub = df[df["отрезок"] == tf.name]
        for (_, r), mk in zip(sub.iterrows(), ("o", "s", "^", "D")):
            ax.plot(r["x̂"], r["g(x̂)"], mk, ms=9, alpha=0.75, label=f"{r['метод']}: x̂={r['x̂']:.4f}")
        ax.set_title(f"{tf.name}: {tf.monotonic}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    save_plot(fig, "5_g_results.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (name, method), col in zip(list(METHODS.items())[1:], ("#4C72B0", "#55A868", "#C44E52")):
        res = method(G_FULL.f, G_FULL.a, G_FULL.b, eps=EPS)
        ks = [h["k"] for h in res.history]
        ax.plot(ks, [h["a_new"] for h in res.history], "-", color=col, label=f"{name}: a_k")
        ax.plot(ks, [h["b_new"] for h in res.history], "--", color=col, label=f"{name}: b_k")
    ax.axhline(X_GLOBAL, color="k", lw=1, label="глобальный минимум 1.2")
    ax.axhline(-0.8, color="gray", lw=1, ls=":", label="локальный минимум −0.8")
    ax.set_xlabel("итерация k")
    ax.set_title("g на [−2, 2]: эволюция интервала неопределённости")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    save_plot(fig, "5_intervals.png")


if __name__ == "__main__":
    run({})
