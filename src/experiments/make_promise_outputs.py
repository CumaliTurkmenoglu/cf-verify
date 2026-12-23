"""
Figures and tables of the promised-versus-realised paper (E14, E15, E16).
  results/figures/fig_promise.pdf, fig_cftrials.pdf, fig_levers.pdf
  results/tables/tbl_methods.tex, tbl_learners.tex, tbl_cftrials.tex, tbl_levers.tex, tbl_prices.tex, tbl_sites.tex
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

from .. import config as C
from . import figstyle as FS

FS.apply()
INK, GREY = FS.INK, "#8a8a8a"
M = C.METRICS
LN = ["LightGBM", "XGBoost", "RandomForest", "MLP", "Ridge"]
LLAB = {"RandomForest": "Random forest", "MLP": "Neural network", "Ridge": "Ridge regression"}
SCH = {("wheat", "year"): "Wheat, unseen year", ("wheat", "past"): "Wheat, past years only",
       ("maize", "year"): "Maize, unseen year", ("maize", "siteyear"): "Maize, unseen site-year"}
NUM = {}


def num(v, d=0):
    s = f"{abs(v):,.{d}f}".replace(",", "{,}")
    return ("$-$" if round(v, d) < 0 else "") + s


def ci(v, lo, hi, d=0):
    return f"{num(v, d)} ({num(lo, d)} to {num(hi, d)})"


def fig_promise(L):
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for a, crop, tag in zip(ax[:2], ["wheat", "maize"], "ab"):
        y = 0; yt = []
        for (c, s), lab in SCH.items():
            if c != crop:
                continue
            a.text(0.02, y - 0.75, lab.split(", ")[1].capitalize(), fontsize=8, fontweight="bold", transform=a.get_yaxis_transform(), va="center")
            for k in LN:
                r = L[(L.data == c) & (L.scheme == s) & (L.learner == k)].iloc[0]
                a.plot([r.real, r.prom], [y, y], color="#c8c8c8", lw=1.2, zorder=1)
                a.errorbar(r.real, y, xerr=[[r.real - r.real_lo], [r.real_hi - r.real]], fmt="o", ms=5, color=INK,
                           capsize=2, lw=0.9, zorder=3, label="Realised" if y == 0 else None)
                a.errorbar(r.prom, y, xerr=[[r.prom - r.prom_lo], [r.prom_hi - r.prom]], fmt="s", ms=5, color=GREY,
                           mfc="white", capsize=2, lw=0.9, zorder=2, label="Promised" if y == 0 else None)
                yt.append((y, LLAB.get(k, k))); y += 1
            y += 1.4
        a.axvline(0, color=INK, lw=0.8, ls="--"); a.set_yticks([v for v, _ in yt]); a.set_yticklabels([t for _, t in yt], fontsize=7.8)
        a.set_ylim(y - 1.2, -1.4); a.grid(axis="y", visible=False)
        a.set_xlabel("Gain over a fixed rate (\\$ ha$^{-1}$)"); a.set_title(f"({tag}) {crop.capitalize()}")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], fontsize=8.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.36, 0.06))
    a = ax[2]; y = 0; yt = []
    for (c, s), lab in SCH.items():
        g = L[(L.data == c) & (L.scheme == s)].set_index("learner").loc[LN]
        off = np.linspace(-0.28, 0.28, len(LN))
        a.errorbar(g["shape"], y + off, xerr=[g["shape"] - g.shape_lo, g.shape_hi - g["shape"]], fmt="^", ms=4, color=GREY,
                   mfc="white", lw=0.8, label="At the rates advised to other fields" if y == 0 else None)
        a.errorbar(g.selection, y + off, xerr=[g.selection - g.selection_lo, g.selection_hi - g.selection], fmt="D", ms=4,
                   color=INK, lw=0.8, label="Added by choosing the own best rate" if y == 0 else None)
        yt.append((y, lab.replace(", ", ",\n"))); y += 1
    a.axvline(0, color=INK, lw=0.8, ls="--"); a.set_yticks([v for v, _ in yt]); a.set_yticklabels([t for _, t in yt], fontsize=7.8)
    a.set_ylim(3.6, -0.6); a.grid(axis="y", visible=False)
    a.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17))
    a.set_xlabel("Over-promise (\\$ ha$^{-1}$)"); a.set_title("(c) Where the over-promise arises")
    fig.tight_layout(w_pad=1.2); fig.savefig(C.FIGURES / "fig_promise.pdf"); plt.close(fig)


RULE = {"q75": "Upper-quartile yield", "r96": "Yield at 96 kg N", "r144": "Yield at 144 kg N", "r192": "Yield at 192 kg N",
        "r90": "Yield at 90 kg N", "r135": "Yield at 135 kg N", "r180": "Yield at 180 kg N"}


def fig_cftrials(A):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for crop, mk in (("wheat", "o"), ("maize", "^")):
        for mode, col, mfc in (("level", GREY, "white"), ("anchored", INK, INK)):
            g = A[(A.crop == crop) & (A["mode"] == mode) & ~A.margin80].sort_values("slack")
            lab = f"{crop.capitalize()}, {'model level' if mode == 'level' else 'anchored'}"
            ax[0].errorbar(g.y_prom / 1000, g.y_real / 1000, yerr=[(g.y_real - g.y_real_lo) / 1000, (g.y_real_hi - g.y_real) / 1000],
                           fmt=mk, ms=5.5, color=col, mfc=mfc, lw=0.9, capsize=2, label=lab)
            ax[1].plot(g.slack / 1000, 100 * g.met, marker=mk, ms=5.5, color=col, mfc=mfc, lw=1.0, ls="-" if mode == "anchored" else "--")
    ax[0].plot([1, 3.5], [1, 3.5], ls="--", lw=0.8, color=INK); ax[0].set_xlim(1.2, 3.4); ax[0].set_ylim(0.6, 3.5)
    ax[0].set_xlabel("Promised yield gain (t ha$^{-1}$)"); ax[0].set_ylabel("Realised yield gain (t ha$^{-1}$)")
    ax[0].set_title("(a) The average gain is realised"); ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    ax[1].axhline(100, ls="--", lw=0.8, color=INK); ax[1].text(2.3, 96, "promised", fontsize=7.5, ha="right", va="top")
    ax[1].set_ylim(0, 105); ax[1].set_xlabel("Distance of the target below the yield plateau (t ha$^{-1}$)")
    ax[1].set_ylabel("Advice that met its target (%)"); ax[1].set_title("(b) The target often is not")
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig_cftrials.pdf"); plt.close(fig)


LV = ["nitrogen", "irrigation", "sowing", "all"]
LVL = {"nitrogen": "Nitrogen", "irrigation": "Irrigation", "sowing": "Sowing date", "all": "All three"}


def fig_levers(B):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for a, rule, t in zip(ax, ["best", "cf"], ["(a) Highest predicted profit", "(b) Smallest change to the target"]):
        for i, k in enumerate(LV):
            r = B[(B.rule == rule) & (B.levers == k)].iloc[0]
            a.bar(i - 0.19, r.usd_prom, 0.36, color="white", edgecolor=INK, hatch="////", lw=0.8, label="Promised" if i == 0 else None)
            a.bar(i + 0.19, r.usd_real, 0.36, color="#6e6e6e", edgecolor=INK, lw=0.8, label="Realised" if i == 0 else None)
            a.errorbar(i + 0.19, r.usd_real, yerr=[[r.usd_real - r.usd_real_lo], [r.usd_real_hi - r.usd_real]], color=INK, capsize=3, lw=0.9)
        a.axhline(0, color=INK, lw=0.8); a.set_xticks(range(4)); a.set_xticklabels([LVL[k] for k in LV]); a.set_title(t)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Gain over current practice (\\$ ha$^{-1}$)"); ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig_levers.pdf"); plt.close(fig)


def tables(L, A, B, S):
    T = []
    lab = {"fixed": "Fixed rate (baseline)", "fixed_rot": "Fixed rate by previous crop", "farmer": "Farmer's intended rate$^a$",
           "yield_goal": "Yield-goal rule", "ml": "ML, highest predicted profit", "ml_sel80": "ML with 80\\% abstention rule",
           "rf_eonr": "ML, optimum rate predicted directly", "ml_hindsight": "ML with the season's weather (hindsight)"}
    s = S[S.price == "base"]
    for (d, sch), t in SCH.items():
        if sch not in ("year",):
            continue
        T.append(r"\multicolumn{5}{l}{\emph{%s (mean optimum %s kg N ha$^{-1}$)}}\\" % (t, num(s[(s.data == d) & (s.scheme == sch)].n_opt.iloc[0])))
        for k, v in lab.items():
            r = s[(s.data == d) & (s.scheme == sch) & (s.method == k)]
            if not len(r):
                continue
            r = r.iloc[0]
            gain = "--" if k == "fixed" else ci(-r["diff"], -r.hi, -r.lo)
            fol = "--" if k in ("fixed", "fixed_rot", "farmer", "yield_goal") else f"{100 * r.followed:.0f}"
            T.append(rf"\quad {v} & {num(r.n)} & {num(r.regret)} & {gain} & {fol}\\")
        T.append(r"\midrule")
    (C.TABLES / "tbl_methods.tex").write_text("\n".join(T[:-1]) + "\n")
    T = []
    for (d, sch), t in SCH.items():
        T.append(r"\multicolumn{5}{l}{\emph{%s}}\\" % t)
        for k in LN:
            r = L[(L.data == d) & (L.scheme == sch) & (L.learner == k)].iloc[0]
            T.append(rf"\quad {LLAB.get(k, k)} & {ci(r.prom, r.prom_lo, r.prom_hi)} & {ci(r.real, r.real_lo, r.real_hi)} & "
                     rf"{ci(r.over, r.over_lo, r.over_hi)} & {num(r['corr'], 2)}\\")
        T.append(r"\midrule")
    (C.TABLES / "tbl_learners.tex").write_text("\n".join(T[:-1]) + "\n")
    T = []
    for crop in ("wheat", "maize"):
        T.append(r"\multicolumn{6}{l}{\emph{%s}}\\" % ("Winter wheat, Broadbalk" if crop == "wheat" else "Maize, US Midwest"))
        g = A[(A.crop == crop) & ~A.margin80]
        for rule in g.groupby("target").slack.mean().sort_values(ascending=False).index:
            for mode in ("level", "anchored"):
                r = g[(g.target == rule) & (g["mode"] == mode)].iloc[0]
                T.append((rf"\quad {RULE[rule]}" if mode == "level" else "") + rf" & {'model level' if mode == 'level' else 'anchored'} & {int(r.n)} & "
                         rf"{num(r.y_prom)} & {ci(r.y_real, r.y_real_lo, r.y_real_hi)} & {100 * r.met:.0f}\\")
        T.append(r"\midrule")
    (C.TABLES / "tbl_cftrials.tex").write_text("\n".join(T[:-1]) + "\n")
    T = []
    for rule, t in (("best", "Highest predicted profit"), ("cf", "Smallest change predicted to reach the target")):
        T.append(r"\multicolumn{6}{l}{\emph{%s}}\\" % t)
        for k in LV:
            r = B[(B.rule == rule) & (B.levers == k)].iloc[0]
            T.append(rf"\quad {LVL[k]} & {100 * r.advised:.0f} & {num(r.usd_prom)} & {ci(r.usd_real, r.usd_real_lo, r.usd_real_hi)} & "
                     rf"{100 * r.loss:.0f} & {100 * r.met:.0f}\\")
        T.append(r"\midrule")
    (C.TABLES / "tbl_levers.tex").write_text("\n".join(T[:-1]) + "\n")

    # supplement: price sensitivity and single levers by location
    T = []
    for (d, sch), t in SCH.items():
        T.append(r"\multicolumn{4}{l}{\emph{%s}}\\" % t)
        for k, v in (("ml", "ML, highest predicted profit"), ("ml_sel80", "ML with 80\\% abstention rule"), ("rf_eonr", "ML, optimum rate predicted directly")):
            c = []
            for pr in ("N_half", "base", "N_double"):
                r = S[(S.data == d) & (S.scheme == sch) & (S.price == pr) & (S.method == k)].iloc[0]
                c.append(ci(-r["diff"], -r.hi, -r.lo))
            T.append(rf"\quad {v} & " + " & ".join(c) + r"\\")
    (C.TABLES / "tbl_prices.tex").write_text("\n".join(T) + "\n")
    d = pd.read_csv(M / "promise_levers.csv"); d = d[d.rule == "best"]
    T = []
    for s_ in sorted(d.site.unique()):
        g = d[d.site == s_]
        c = [f"{num(g[g.levers == k][v].mean())}" for k in LV[:3] for v in ("prom_d", "real_d")]
        T.append(f"{' '.join(s_.split('_')[:-1])} & {g.inst.nunique()} & " + " & ".join(c) + r"\\")
    (C.TABLES / "tbl_sites.tex").write_text("\n".join(T) + "\n")


def main():
    L = pd.read_csv(M / "promise_learners_summary.csv"); A = pd.read_csv(M / "promise_cf_trials_summary.csv")
    B = pd.read_csv(M / "promise_levers_summary.csv"); S = pd.read_csv(M / "agronomic_summary.csv")
    fig_promise(L); fig_cftrials(A); fig_levers(B); tables(L, A, B, S)


if __name__ == "__main__":
    main()
