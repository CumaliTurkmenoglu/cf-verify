"""Table + figure for the predictor-robustness experiment."""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .. import config as C
from . import figstyle as FS

FS.apply()
INK = FS.INK
MORDER = ["CF-Verify-NSGA2", "MOC", "Wachter", "Random"]
PORDER = ["LightGBM", "XGBoost", "MLP"]
SER0, SER1 = FS.TWO_SERIES


def _summary():
    d = pd.read_csv(C.METRICS / "predictor_robustness.csv")
    cv = pd.read_csv(C.METRICS / "predictor_cv.csv")
    r2 = {n: cv[(cv.model == ("LightGBM-tuned" if n == "LightGBM" else n)) & (cv.cv == "LOYO")].R2.iloc[0]
          for n in PORDER}
    g = d.groupby(["predictor", "method"]).agg(
        valmod=("valid_model", "mean"), valsim=("valid_sim", "mean"),
        vergap=("verification_gap", "mean"))
    return g, r2


def write_table(g=None, r2=None):
    """LaTeX table only (natural-width columns, stacked headers -- see make_tables)."""
    if g is None:
        g, r2 = _summary()
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccc}", r"\toprule",
             r"\hd{Predictor\\\hdu{(LOYO $R^2$)}} & \textbf{Method} & \textbf{val@mod} & \textbf{val@sim}"
             r" & \hd{Ver.\ gap\\\hdu{(kg ha$^{-1}$)}}\\",
             r"\midrule"]
    for p in PORDER:
        for j, m in enumerate(MORDER):
            row = g.loc[(p, m)]
            first = f"{p} ({r2[p]:.3f})" if j == 0 else ""
            lines.append(f"{first} & {m} & {row.valmod:.2f} & {row.valsim:.2f} & ${row.vergap:+.0f}$\\\\")
        if p != PORDER[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (C.TABLES / "tbl_predictor_robustness.tex").write_text("\n".join(lines))


def run():
    g, r2 = _summary()
    write_table(g, r2)

    # ---- figure: our method + Wachter, model vs sim, across predictors ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, meth, ttl in zip(axes, ["CF-Verify-NSGA2", "Wachter"],
                             ["CF-Verify-NSGA-II (constrained)", "Wachter (model-only)"]):
        vm = [g.loc[(p, meth), "valmod"] for p in PORDER]
        vs = [g.loc[(p, meth), "valsim"] for p in PORDER]
        x = np.arange(len(PORDER)); w = 0.38
        ax.bar(x - w/2, vm, w, color=SER0, edgecolor=INK, linewidth=0.6,
               hatch=FS.HATCH_TWO[0], label="validity@model")
        ax.bar(x + w/2, vs, w, color=SER1, edgecolor=INK, linewidth=0.6,
               hatch=FS.HATCH_TWO[1], label="validity@sim")
        for xi, (a, b) in enumerate(zip(vm, vs)):
            ax.text(xi - w/2, a + 0.02, f"{a:.2f}", ha="center", fontsize=8, color=INK)
            ax.text(xi + w/2, b + 0.02, f"{b:.2f}", ha="center", fontsize=8, fontweight="bold", color=INK)
        ax.set_xticks(x); ax.set_xticklabels(PORDER); ax.set_ylim(0, 1.3)
        ax.set_title(ttl, fontsize=10)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Validity"); axes[0].legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("The model-validity vs simulator-validity gap persists across ML predictors")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig_predictor_robustness.pdf", dpi=300)
    plt.close(fig)
    print("Saved tbl_predictor_robustness.tex and fig_predictor_robustness.pdf")


if __name__ == "__main__":
    run()
