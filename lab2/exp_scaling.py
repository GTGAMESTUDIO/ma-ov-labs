import mpmath
import pandas as pd

from functions import C, F3, F5
from methods import golden_section
from report_utils import save_table

EPS = 1e-6
A_LIST = (1e-12, 1.0, 1e12)
B_LIST = (0.0, 1e16)
POWER = {"f3": 2, "f5": 4}
mpmath.mp.dps = 80


def scaled(tf, A, B):
    return lambda x: A * tf.f(x) + B


def exact_value(tf, A, B, x):
    return mpmath.mpf(A) * (mpmath.mpf(x) - mpmath.mpf(C)) ** POWER[tf.name] + mpmath.mpf(B)


def decisions(res):
    return [h["kept"] for h in res.history[1:]]


def analyze(tf, A, B, reference):
    res = golden_section(scaled(tf, A, B), tf.a, tf.b, eps=EPS)
    ties = mismatches = 0
    examples = []
    for h in res.history[1:]:
        ties += h["fc"] == h["fd"]
        exact_left = exact_value(tf, A, B, h["c"]) <= exact_value(tf, A, B, h["d"])
        if exact_left != (h["kept"] == "[a,d]"):
            mismatches += 1
            if len(examples) < 3:
                diff = exact_value(tf, A, B, h["c"]) - exact_value(tf, A, B, h["d"])
                examples.append({"функция": tf.name, "A": A, "B": B, "шаг": h["k"],
                                 "c": f"{h['c']:.12g}", "d": f"{h['d']:.12g}",
                                 "f̃(c) float": f"{h['fc']:.17g}", "f̃(d) float": f"{h['fd']:.17g}",
                                 "точная f̃(c)−f̃(d)": mpmath.nstr(diff, 6),
                                 "машинное решение": h["kept"],
                                 "точное решение": "[a,d]" if exact_left else "[c,b]"})
    seq, ref_seq = decisions(res), decisions(reference)
    diverge = next((i + 1 for i, (u, v) in enumerate(zip(seq, ref_seq)) if u != v), None)
    if diverge is None and len(seq) != len(ref_seq):
        diverge = min(len(seq), len(ref_seq)) + 1
    ex, ef = tf.errors(res.x_hat)
    row = {"функция": tf.name, "A": A, "B": B, "x̂": res.x_hat, "a": res.a, "b": res.b,
           "L": res.length, "Nf": res.nf, "итераций": res.iterations, "остановка": res.stop_reason,
           "E_x": ex, "E_f по исходной f": ef,
           "f̃(x̂)−f̃* (float)": res.f_hat - (A * 0.0 + B),
           "равенств f̃(c)=f̃(d)": ties, "сравнений ≠ точным": mismatches,
           "первый шаг ≠ эталону (A=1,B=0)": diverge if diverge else "—"}
    return row, examples


def run(summary):
    print("[6] масштабирование значений")
    rows, examples = [], []
    for tf in (F3, F5):
        reference = golden_section(tf.f, tf.a, tf.b, eps=EPS)
        for B in B_LIST:
            for A in A_LIST:
                row, ex = analyze(tf, A, B, reference)
                rows.append(row)
                examples.extend(ex)
    df = pd.DataFrame(rows)
    save_table(df, "6_scaling", "Задание 6: золотое сечение на A·f + B, ε = 1e-6",
               "«сравнений ≠ точным» — шаги, где машинное f̃(c) <= f̃(d) дало другой ответ, чем точная "
               "арифметика (mpmath, 80 знаков) для тех же c, d. ulp(1e16) = 2, поэтому при B = 1e16 "
               "все приращения A·f < 1 теряются.")
    save_table(pd.DataFrame(examples), "6_rounding_examples",
               "Примеры сравнений, изменённых округлением")
    summary["task6"] = df.to_dict(orient="records")


if __name__ == "__main__":
    run({})
