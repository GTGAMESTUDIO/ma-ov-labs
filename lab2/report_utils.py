import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
PLOTS = ROOT / "plots"


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, float):
        if math.isinf(v):
            return "+∞" if v > 0 else "−∞"
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            return f"{v:.3e}"
        return f"{v:.6g}"
    return str(v)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, name: str, title: str = "", note: str = "") -> None:
    RES.mkdir(exist_ok=True)
    df.to_csv(RES / f"{name}.csv", index=False)
    text = (f"### {title}\n\n" if title else "") + df_to_md(df) + (f"\n{note}\n" if note else "")
    (RES / f"{name}.md").write_text(text, encoding="utf-8")
    print(f"  -> results/{name}.md")


def save_text(name: str, text: str) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(text, encoding="utf-8")
    print(f"  -> results/{name}")


def save_plot(fig, name: str) -> None:
    PLOTS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=130)
    plt.close(fig)
    print(f"  -> plots/{name}")
