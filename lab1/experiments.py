import json
import math
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from counting import (
    FULL_METHODS, K_SPARSE, SPARSE_METHODS, binpow_mults, count_fastpow_py, count_iter,
    count_sp_fastpow, mults_fastpow, mults_iter, mults_naive, sparse_ys,
)
from report_utils import best_time, loglog_slope, md_table
from sensitivity import kappa_lab, perturbations, sensitivity, strict_sensitivity

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
PLOTS = ROOT / "plots"
SUMMARY = {}
TIME_LIMIT_S = 60.0


def save(name: str, text: str) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(text, encoding="utf-8")
    print(f"  -> results/{name}")


def save_plot(fig, name: str) -> None:
    PLOTS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=130)
    plt.close(fig)
    print(f"  -> plots/{name}")


def solutions(a, b, c):
    return [y for y in range(b) if pow(a, y, b) == c]


def exp_verification():
    print("[6.1] проверочная таблица")
    table = [(2, 7, 4, 2), (2, 7, 3, 0), (3, 11, 1, 1), (0, 7, 0, 1), (0, 7, 1, 1)]
    rows, mismatches = [], []
    for a, b, c, given in table:
        vals = [f(a, b, c) for f in FULL_METHODS.values()]
        assert len(set(vals)) == 1, (a, b, c, vals)
        ys = solutions(a, b, c)
        residues = [pow(a, y, b) for y in range(b)]
        ok = "да" if vals[0] == given else "**НЕТ**"
        if vals[0] != given:
            mismatches.append({"p": [a, b, c], "given": given, "computed": vals[0], "ys": ys})
        rows.append([a, b, c, given, *vals, ok, str(ys), str(residues)])
    SUMMARY["verification_mismatches"] = mismatches
    save("6_1_verification.md", md_table(
        ["a", "b", "c", "N из задания", "count_naive", "count_fastpow", "count_iter",
         "совпадает с заданием", "решения y", "a^y mod b, y=0..b-1"], rows))


def exp_mult_counts():
    print("[5] число модульных умножений")
    rows = []
    for b in (100, 1000, 10**4):
        ys = range(b)
        rows.append(["полный", b, b, mults_naive(ys), b * (b - 1) // 2,
                     mults_fastpow(ys), round(2 * b * math.log2(b)), mults_iter(b)])
    for b in (10**4, 10**6, 10**9, 10**12):
        ys = sparse_ys(b)
        k = len(ys)
        rows.append(["разреженный", b, k, mults_naive(ys), k * (b - 1) // 2,
                     mults_fastpow(ys), round(2 * k * math.log2(b)), mults_iter(b)])
    save("5_mult_counts.md", md_table(
        ["режим", "b", "|Y|", "naive (точно)", "naive: k(b−1)/2", "fastpow (точно)",
         "fastpow: 2k·log₂b", "iter (точно) = b"], rows))


def exp_timing_full():
    print("[6.2] замеры времени, полный диапазон")
    bs = [100, 300, 1000, 3000, 10**4]
    a, c = 2, 1
    methods = dict(FULL_METHODS)
    methods["count_fastpow_py (своя binpow)"] = count_fastpow_py
    times = {name: [] for name in methods}
    rows = []
    for b in bs:
        row, answers = [b], set()
        for name, f in methods.items():
            t, n = best_time(f, a, b, c, repeats=5)
            times[name].append(t)
            answers.add(n)
            row.append(t)
        assert len(answers) == 1
        row.append(answers.pop())
        rows.append(row)
        print(f"   b={b}: " + ", ".join(f"{t:.4f}s" for t in row[1:-1]))

    slopes = {name: loglog_slope(bs, ts) for name, ts in times.items()}
    slopes_tail = {name: loglog_slope(bs[2:], ts[2:]) for name, ts in times.items()}
    t_naive, t_iter = times["count_naive"][-1], times["count_iter"][-1]
    ratio = t_naive / t_iter
    extrap_1e5 = t_naive * (10**5 / 10**4) ** 2
    extrap_1e5_fit = t_naive * 10 ** slopes["count_naive"]
    SUMMARY["timing_full"] = {
        "b": bs, "times": times, "slopes": slopes, "slopes_b>=1000": slopes_tail,
        "naive_over_iter_at_1e4": ratio,
        "naive_extrapolated_1e5_quadratic_s": extrap_1e5,
        "naive_extrapolated_1e5_fitted_slope_s": extrap_1e5_fit,
        "fastpow_c_over_py": times["count_fastpow_py (своя binpow)"][-1] / times["count_fastpow"][-1],
        "naive_over_fastpow_c_at_1e4": t_naive / times["count_fastpow"][-1],
    }
    text = md_table(["b", *methods.keys(), "N(2,b,1)"], rows)
    text += "\nНаклоны МНК в log-log (все точки / только b ≥ 1000):\n\n"
    text += md_table(["реализация", "наклон (все)", "наклон (b≥1000)"],
                     [[n, slopes[n], slopes_tail[n]] for n in methods])
    text += (f"\ncount_naive / count_iter при b=10^4: **{ratio:.0f}×**\n\n"
             f"Экстраполяция count_naive на b=10^5: t(10^4)·(10^5/10^4)^2 ≈ **{extrap_1e5:.0f} с** "
             f"(по подогнанному наклону: {extrap_1e5_fit:.0f} с)\n")
    save("6_2_timing_full.md", text)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, ts in times.items():
        ax.loglog(bs, ts, "o-", label=f"{name} (наклон {slopes[name]:.2f})")
    ref = times["count_iter"][0]
    ax.loglog(bs, [ref * (b / bs[0]) for b in bs], "k:", lw=1, label="∝ b (наклон 1)")
    ax.loglog(bs, [times["count_naive"][0] * (b / bs[0]) ** 2 for b in bs], "k--", lw=1,
              label="∝ b² (наклон 2)")
    ax.set_xlabel("b")
    ax.set_ylabel("время, с")
    ax.set_title("Полный диапазон, a=2, c=1")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save_plot(fig, "6_2_timing_full.png")


GRID_B = (7, 11, 13, 17)
GRID_A = (2, 3, 5)


def exp_perturbation_tables():
    print("[7.2.1–2] таблицы возмущений")
    rows_c, rows_a, rows_b, jumps = [], [], [], []
    stats = {lab: [0, 0, 0] for lab in ("c+1", "a+1", "a-1", "b+1", "b-1")}
    for b in GRID_B:
        for a in GRID_A:
            for c in range(b):
                n = count_iter(a, b, c)
                nc = count_iter(a, b, (c + 1) % b)
                na_p, na_m = count_iter((a + 1) % b, b, c), count_iter((a - 1) % b, b, c)
                nb_p = count_iter(a % (b + 1), b + 1, c % (b + 1))
                nb_m = count_iter(a % (b - 1), b - 1, c % (b - 1))
                rows_c.append([a, b, c, n, nc])
                rows_a.append([a, b, c, n, na_p, na_m])
                rows_b.append([a, b, c, n, nb_p, nb_m])
                for lab, v in (("c+1", nc), ("a+1", na_p), ("a-1", na_m), ("b+1", nb_p), ("b-1", nb_m)):
                    stats[lab][0] += v != n
                    stats[lab][1] += abs(v - n)
                    stats[lab][2] += 1
                if abs(nc - n) >= 2 or (n == 0) != (nc == 0):
                    jumps.append([a, b, c, n, nc, nc - n])
    jumps.sort(key=lambda r: -abs(r[5]))
    save("7_2_1_c_table.md", md_table(["a", "b", "c", "N(a,b,c)", "N(a,b,(c+1) mod b)"], rows_c))
    save("7_2_1_c_jumps.md", md_table(["a", "b", "c", "N(p)", "N(c+1)", "ΔN"], jumps))
    save("7_2_2_a_table.md", md_table(["a", "b", "c", "N", "N(a+1 mod b)", "N(a−1 mod b)"], rows_a))
    save("7_2_2_b_table.md", md_table(["a", "b", "c", "N", "N(b+1)", "N(b−1)"], rows_b))
    stat_rows = [[lab, s[0] / s[2], s[1] / s[2]] for lab, s in stats.items()]
    save("7_2_2_stats.md", md_table(["возмущение", "доля точек с ΔN≠0", "средний |ΔN|"], stat_rows))
    SUMMARY["perturbation_stats_grid"] = {r[0]: {"frac_changed": r[1], "mean_abs_dN": r[2]}
                                          for r in stat_rows}
    SUMMARY["c_jumps_top"] = jumps[:10]


KAPPA_POINTS = [(2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1),
                (2, 13, 1), (3, 13, 9), (6, 7, 6), (5, 17, 13), (1, 10, 1)]


def exp_kappa_points():
    print("[7.2.3] κ_lab в 10 точках")
    rows, best = [], None
    for p in KAPPA_POINTS:
        res = kappa_lab(count_iter, *p)
        neigh = ", ".join(f"{d['label']}:{d['n_q']}" for d in res["details"])
        rows.append([str(p), res["n"], neigh, res["kappa"], res["argmax"] or "—"])
        if best is None or res["kappa"] > best[1]:
            best = (p, res["kappa"], res["argmax"])
    SUMMARY["kappa10_best"] = best
    save("7_2_3_kappa_points.md",
         md_table(["p=(a,b,c)", "N(p)", "N(p') по возмущениям", "κ_lab", "худшее возмущение"], rows))


def exp_zero_points():
    print("[7.2.4] точки N=0 -> N>0")
    found, used_labels = [], set()
    for b in range(3, 18):
        for a in range(b):
            for c in range(b):
                if count_iter(a, b, c) != 0:
                    continue
                for lab, q in perturbations(a, b, c):
                    nq = count_iter(*q)
                    kind = lab[0]
                    if nq > 0 and (kind not in used_labels or len(found) < 3):
                        p = (a, b, c)
                        found.append([str(p), str(q), lab, 0, nq,
                                      strict_sensitivity(0, nq, p, q), sensitivity(0, nq, p, q)])
                        used_labels.add(kind)
                        break
                if len(used_labels) == 3 and len(found) >= 4:
                    break
            if len(used_labels) == 3 and len(found) >= 4:
                break
        if len(used_labels) == 3 and len(found) >= 4:
            break
    SUMMARY["zero_points"] = found
    save("7_2_4_zero_points.md", md_table(
        ["p", "p'", "возмущение", "N(p)", "N(p')", "S строгая", "S регуляризованная"], found))


def build_n_table(b_max: int):
    table = {}
    for b in range(2, b_max + 1):
        rows = []
        for a in range(b):
            cnt = [0] * b
            r = 1 % b
            for _ in range(b):
                cnt[r] += 1
                r = r * a % b
            rows.append(cnt)
        table[b] = rows
    return table


def exp_mini_study():
    print("[7.2.5] мини-исследование b <= 50")
    b_max = 50
    tab = build_n_table(b_max + 1)
    rng = random.Random(0)
    for _ in range(200):
        b = rng.randint(2, b_max)
        a, c = rng.randrange(b), rng.randrange(b)
        assert tab[b][a][c] == count_iter(a, b, c)

    def N(a, b, c):
        return tab[b][a][c]

    total = zeros = ge2 = 0
    hist = Counter()
    best = (-1.0, None, None)
    stable_examples = []
    frac_any, frac_type = {}, {"a": {}, "b": {}, "c": {}}
    per_kind = {kd: {"total": 0, "changed": 0, "sum_abs_dn": 0, "sum_S": 0.0, "max_S": 0.0, "argmax": 0}
                for kd in "abc"}
    for b in range(2, b_max + 1):
        changed_any = 0
        changed_type = Counter()
        for a in range(b):
            for c in range(b):
                n = N(a, b, c)
                total += 1
                hist[n] += 1
                zeros += n == 0
                ge2 += n >= 2
                res = kappa_lab(N, a, b, c)
                if res["kappa"] > best[0]:
                    best = (res["kappa"], (a, b, c), res)
                for d in res["details"]:
                    st = per_kind[d["label"][0]]
                    st["total"] += 1
                    st["changed"] += d["n_q"] != n
                    st["sum_abs_dn"] += abs(d["n_q"] - n)
                    if d["S"] is not None:
                        st["sum_S"] += d["S"]
                        st["max_S"] = max(st["max_S"], d["S"])
                if res["argmax"]:
                    per_kind[res["argmax"][0]]["argmax"] += 1
                kinds_changed = {d["label"][0] for d in res["details"] if d["n_q"] != n}
                changed_any += bool(kinds_changed)
                for kd in kinds_changed:
                    changed_type[kd] += 1
                if not kinds_changed and len(res["details"]) == 6 and len(stable_examples) < 40:
                    stable_examples.append(((a, b, c), n))
        frac_any[b] = changed_any / b**2
        for kd in "abc":
            frac_type[kd][b] = changed_type[kd] / b**2

    kappa, p_best, res_best = best
    stable_pos = [s for s in stable_examples if s[1] > 0][:5]
    stable_zero = [s for s in stable_examples if s[1] == 0][:5]
    SUMMARY["mini_study"] = {
        "total_points": total, "N_eq_0": zeros, "N_ge_2": ge2,
        "kappa_max": kappa, "kappa_max_point": p_best, "kappa_max_argmax": res_best["argmax"],
        "kappa_max_details": [(d["label"], d["q"], d["n_q"], d["S"]) for d in res_best["details"]],
        "stable_examples_N_pos": stable_pos, "stable_examples_N_zero": stable_zero,
        "hist": dict(sorted(hist.items())),
    }
    text = md_table(["величина", "значение"], [
        ["всего точек (a,b,c), 2 ≤ b ≤ 50", total],
        ["точек с N = 0", f"{zeros} ({zeros / total:.1%})"],
        ["точек с N ≥ 2", f"{ge2} ({ge2 / total:.1%})"],
        ["max κ_lab", kappa],
        ["точка max κ_lab", str(p_best)],
        ["худшее возмущение", res_best["argmax"]],
        ["устойчивые точки (N>0), все 6 возмущений не меняют N", str(stable_pos)],
        ["устойчивые точки (N=0)", str(stable_zero)],
    ])
    text += "\nДетали для точки максимума κ_lab:\n\n" + md_table(
        ["возмущение", "p'", "N(p')", "S"],
        [[d["label"], str(d["q"]), d["n_q"], d["S"]] for d in res_best["details"]])
    kind_rows = [[f"{kd}±1", st["changed"] / st["total"], st["sum_abs_dn"] / st["total"],
                  st["sum_S"] / st["total"], st["max_S"], st["argmax"]] for kd, st in per_kind.items()]
    SUMMARY["mini_study"]["per_kind"] = kind_rows
    text += "\nСтатистика по типу возмущения (все точки b ≤ 50):\n\n" + md_table(
        ["возмущение", "доля ΔN≠0", "средний |ΔN|", "средняя S", "max S", "сколько раз даёт κ_lab"],
        kind_rows)
    text += "\nРаспределение N:\n\n" + md_table(["N", "число точек"], sorted(hist.items()))
    save("7_2_5_mini_study.md", text)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ks = sorted(hist)
    ax.bar(ks, [hist[k] for k in ks], color="#4C72B0")
    ax.set_yscale("log")
    ax.set_xlabel("N(a, b, c)")
    ax.set_ylabel("число точек (лог. шкала)")
    ax.set_title("Распределение N по всем (a,b,c), 2 ≤ b ≤ 50")
    ax.grid(True, axis="y", alpha=0.3)
    save_plot(fig, "7_2_5_hist_N.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bs = sorted(frac_any)
    ax.plot(bs, [frac_any[b] for b in bs], "k-o", ms=3, label="хотя бы одно из 6 возмущений")
    for kd, col in (("a", "#4C72B0"), ("c", "#55A868"), ("b", "#C44E52")):
        ax.plot(bs, [frac_type[kd][b] for b in bs], "-", color=col, lw=1.2, label=f"возмущение {kd}±1")
    ax.set_xlabel("b")
    ax.set_ylabel("доля точек с ΔN ≠ 0")
    ax.set_ylim(0, 1.02)
    ax.set_title("Доля точек, где N меняется при возмущении")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    save_plot(fig, "7_2_5_frac_changed.png")
    SUMMARY["mini_study"]["frac_any_by_b"] = {b: round(v, 4) for b, v in frac_any.items()}


def exp_sparse_check():
    print("[8.3.1] совпадение разреженных реализаций")
    rng = random.Random(7)
    bs = [2, 3, 7, 50, 499, 500, 501, 997, 1000, 4096, 10007, 65536, 99991, 10**5]
    rows = []
    for b in bs:
        ys = sparse_ys(b)
        cases = [(2 % b, 1 % b), (3 % b, pow(3, ys[len(ys) // 2], b))]
        if b <= 5000:
            cases += [(rng.randrange(b), rng.randrange(b)) for _ in range(3)]
        for a, c in cases:
            vals = [f(a, b, c) for f in SPARSE_METHODS.values()]
            rows.append([b, len(ys), a, c, *vals, "да" if len(set(vals)) == 1 else "**НЕТ**"])
    assert all(r[-1] == "да" for r in rows)
    SUMMARY["sparse_check_cases"] = len(rows)
    save("8_3_1_sparse_check.md", md_table(
        ["b", "|Y(b)|", "a", "c", *SPARSE_METHODS.keys(), "совпадают"], rows))


def predict(name, b, measured):
    b0, t0 = measured[-1]
    if name == "count_sp_naive":
        return t0 * (b - 1) / (b0 - 1)
    if name == "count_sp_iter":
        return t0 * b / b0
    return t0 * math.log2(b) / math.log2(b0)


def exp_sparse_timing():
    print("[8.3.2] время разреженной модели")
    bs = [10**3, 10**5, 10**7, 10**9, 10**12, 10**15]
    a, c = 2, 1
    measured = {name: [] for name in SPARSE_METHODS}
    cells = {name: {} for name in SPARSE_METHODS}
    for b in bs:
        for name, f in SPARSE_METHODS.items():
            if measured[name]:
                est = predict(name, b, measured[name])
                if est > TIME_LIMIT_S:
                    cells[name][b] = ("не выполнять", est)
                    continue
            t, n = best_time(f, a, b, c, repeats=3, budget_s=5.0)
            measured[name].append((b, t))
            cells[name][b] = ("замер", t, n)
            print(f"   b=1e{round(math.log10(b))} {name}: {t:.4g}s  N={n}")

    def cell(v):
        if v[0] == "замер":
            return f"{v[1]:.3g} с"
        est = v[1]
        human = f"{est:.3g} с"
        if est > 3600 * 24 * 365:
            human += f" (≈{est / (3600 * 24 * 365):.2g} лет)"
        elif est > 3600 * 24:
            human += f" (≈{est / 86400:.2g} сут)"
        elif est > 3600:
            human += f" (≈{est / 3600:.2g} ч)"
        elif est > 60:
            human += f" (≈{est / 60:.2g} мин)"
        return f"не выполнять, оценка {human}"

    rows = [[f"10^{round(math.log10(b))}", *(cell(cells[n][b]) for n in SPARSE_METHODS)] for b in bs]
    SUMMARY["sparse_timing"] = {n: {str(b): list(v) for b, v in cells[n].items()} for n in SPARSE_METHODS}
    save("8_3_2_sparse_timing.md", md_table(["b", *SPARSE_METHODS.keys()], rows))

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, col in zip(SPARSE_METHODS, ("#C44E52", "#4C72B0", "#55A868")):
        mb = [b for b in bs if cells[name][b][0] == "замер"]
        eb = [b for b in bs if cells[name][b][0] != "замер"]
        ax.loglog(mb, [cells[name][b][1] for b in mb], "o-", color=col, label=f"{name} (замер)")
        if eb:
            ax.loglog([mb[-1], *eb], [cells[name][mb[-1]][1], *(cells[name][b][1] for b in eb)],
                      "x--", color=col, alpha=0.7, label=f"{name} (экстраполяция)")
    ax.axhline(TIME_LIMIT_S, color="gray", lw=1, ls=":", label="60 с")
    ax.set_xlabel("b")
    ax.set_ylabel("время, с")
    ax.set_title(f"Разреженная модель, k={K_SPARSE}, a=2, c=1")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save_plot(fig, "8_3_2_sparse_timing.png")


def exp_sparse_kappa():
    print("[8.3.3] κ_lab разреженной модели")
    rows = []
    for b in (10**6, 10**9, 10**12):
        ys = sparse_ys(b)
        points = [(2, b, 1), (3, b, 1), (3, b, pow(3, ys[250], b)), (b - 1, b, 1), (7, b, 3)]
        for p in points:
            res = kappa_lab(count_sp_fastpow, *p)
            det = ", ".join(f"{d['label']}:{d['n_q']}" for d in res["details"])
            a_lab = "b−1" if p[0] == b - 1 else p[0]
            c_lab = "3^y₂₅₀ mod b" if p == points[2] else p[2]
            rows.append([f"10^{round(math.log10(b))}", a_lab, c_lab, res["n"], det,
                         res["kappa"], res["argmax"] or "—"])
    SUMMARY["sparse_kappa"] = rows
    save("8_3_3_sparse_kappa.md", md_table(
        ["b", "a", "c", "N_sp(p)", "N_sp(p') по возмущениям", "κ_lab", "худшее"], rows))


def exp_sparse_c1():
    print("[8.3.4] N_sp(a, 10^12, 1)")
    b = 10**12
    rng = random.Random(3)
    sample = [rng.randrange(2, b - 1) for _ in range(300)]
    values = Counter(count_sp_fastpow(a, b, 1) for a in sample)
    special = [
        (0, "0: 0^0=1, 0^y=0"), (1, "1: порядок 1"), (b - 1, "b−1 ≡ −1: порядок 2"),
        (b // 2 + 1, "5·10^11+1: (b/2+1)^2 ≡ 1, порядок 2"), (2, "2: не взаимно просто с b"),
        (5, "5: не взаимно просто с b"), (3, "3: взаимно просто, большой порядок"),
        (7, "7"),
    ]
    rows = [[lab, count_sp_fastpow(a, b, 1)] for a, lab in special]
    ys = sparse_ys(b)
    SUMMARY["sparse_c1"] = {"random_sample_distribution": dict(values), "special": rows,
                            "even_ys": sum(1 for y in ys if y % 2 == 0)}
    text = md_table(["a", "N_sp(a, 10^12, 1)"], rows)
    text += "\nСлучайные a (300 шт.), распределение значений N_sp:\n\n"
    text += md_table(["N_sp", "сколько a"], sorted(values.items()))
    text += f"\nЧётных y в Y(10^12): {SUMMARY['sparse_c1']['even_ys']} из {len(ys)}\n"
    save("8_3_4_sparse_c1.md", text)


def main():
    exp_verification()
    exp_mult_counts()
    exp_perturbation_tables()
    exp_kappa_points()
    exp_zero_points()
    exp_mini_study()
    exp_sparse_check()
    exp_sparse_kappa()
    exp_sparse_c1()
    exp_timing_full()
    exp_sparse_timing()
    RES.mkdir(exist_ok=True)
    (RES / "summary.json").write_text(json.dumps(SUMMARY, ensure_ascii=False, indent=1, default=str),
                                      encoding="utf-8")
    print("готово: results/summary.json")


if __name__ == "__main__":
    main()
