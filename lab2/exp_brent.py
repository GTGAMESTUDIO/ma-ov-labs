from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd

from brent import STEP_GOLDEN, STEP_PARABOLIC, brent
from functions import F3, F4, F5
from methods import golden_section
from report_utils import save_plot, save_table

EPS_LIST = (1e-4, 1e-6)


def run(summary):
    print("[7] метод Брента")
    rows = []
    for tf in (F3, F4, F5):
        for eps in EPS_LIST:
            for name, method in (("золотое сечение", golden_section), ("Брент", brent)):
                res = method(tf.f, tf.a, tf.b, eps=eps)
                ex, ef = tf.errors(res.x_hat)
                kinds = Counter(h.get("type") for h in res.history[1:])
                criterion = res.params.get("criterion", "L <= 2ε, x̂ = середина")
                rows.append({"функция": tf.name, "ε_x": eps, "метод": name, "Nf": res.nf,
                             "итераций": res.iterations,
                             "параб. шагов": kinds.get(STEP_PARABOLIC, "—") if name == "Брент" else "—",
                             "зол. шагов": kinds.get(STEP_GOLDEN, "—") if name == "Брент" else "—",
                             "x̂": res.x_hat, "E_x": ex, "E_f": ef, "L": res.length,
                             "E_x ≤ ε": ex <= eps, "остановка": res.stop_reason,
                             "критерий": criterion})
    df = pd.DataFrame(rows)
    save_table(df, "7_brent", "Задание 7: Брент vs золотое сечение",
               "Критерий Брента max(x−a, b−x) ≤ 2·tol (tol = ε/2) вместе с инвариантом x* ∈ [a, b] "
               "даёт |x̂ − x*| ≤ ε — ту же гарантию, что и L ≤ 2ε для середины, но только при "
               "унимодальности; x̂ — лучшая точка, а не середина.")
    summary["task7"] = df.to_dict(orient="records")
    _plot()


def _plot():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, tf in zip(axes, (F3, F4, F5)):
        for name, method, st in (("золотое сечение", golden_section, "-"), ("Брент", brent, "-")):
            res = method(tf.f, tf.a, tf.b, eps=1e-6)
            if name == "Брент":
                xs = [h.get("x", h.get("u")) for h in res.history]
                kinds = [h["type"] for h in res.history]
                errs = [max(tf.dist(x), 1e-17) for x in xs]
                ax.semilogy(range(len(errs)), errs, st, color="#C44E52", label="Брент: |x_k − x*|")
                par = [i for i, kd in enumerate(kinds) if kd == STEP_PARABOLIC]
                ax.semilogy(par, [errs[i] for i in par], "o", color="#C44E52", ms=4, mfc="none",
                            label="параболический шаг")
            else:
                errs = [max(tf.dist(0.5 * (h["a_new"] + h["b_new"])), 1e-17) for h in res.history]
                ax.semilogy(range(len(errs)), errs, st, color="#4C72B0",
                            label="золотое: |середина − x*|")
            ax.semilogy(range(len(res.history)), [h["L"] for h in res.history], ":",
                        color="#C44E52" if name == "Брент" else "#4C72B0", alpha=0.6,
                        label=f"{name}: L_k")
        ax.set_title(f"{tf.name} = {tf.formula}, ε = 1e-6")
        ax.set_xlabel("итерация")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    save_plot(fig, "7_brent_vs_golden.png")


if __name__ == "__main__":
    run({})
