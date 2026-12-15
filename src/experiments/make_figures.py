"""
Generate all manuscript figures from results/metrics/ into results/figures/.
Minimalist, print-safe (grayscale) academic style shared via figstyle.py:
series are distinguished by grey shade + marker shape + line style + hatching,
not by colour.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .. import config as C
from . import figstyle as FS

FS.apply()
EXT = "pdf"  # vector output for Elsevier submission
INK, MUT = FS.INK, FS.MUT
MCOL, MARK = FS.MCOL, FS.MARK
METHOD_ORDER = FS.METHOD_ORDER
F = C.FIGURES


def _order(methods):
    return FS.order(methods)


def _disp(m):
    return FS.disp(m)


def fig_parity():
    p = C.METRICS / "predictor_oof.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(d.observed/1000, d.oof_pred/1000, s=9, alpha=0.35,
               color="#555555", edgecolor="none")
    lim = [d.observed.min()/1000*0.95, d.observed.max()/1000*1.05]
    ax.plot(lim, lim, ls="--", lw=1, color=INK)
    from sklearn.metrics import r2_score
    r2 = r2_score(d.observed, d.oof_pred)
    ax.set_xlabel("Observed yield (t ha$^{-1}$)"); ax.set_ylabel("Predicted (LOYO, t ha$^{-1}$)")
    ax.set_title(f"Blocked-CV parity  ($R^2$={r2:.3f})", fontsize=9.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    fig.savefig(F / f"fig_parity.{EXT}"); plt.close(fig)


FEATURE_LABEL = {"n_total": "nitrogen rate", "irrig_total": "irrigation", "sowing_doy": "sowing date",
                 "ctx_hotdays": "heat days (>28 °C)", "lat": "latitude", "ctx_tmax_mean": "mean Tmax",
                 "ctx_tmin_mean": "mean Tmin", "ctx_aridity": "aridity index", "ctx_irrad_MJ": "radiation",
                 "ctx_gdd": "growing degree-days", "ctx_rain_mm": "season rainfall"}


def fig_shap():
    p = C.METRICS / "shap_importance.csv"
    if not p.exists(): return
    d = pd.read_csv(p).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(6, 4))
    cols = ["#6f6f6f" if f in C.LEVER_NAMES else "#c4c4c4" for f in d.feature]
    bars = ax.barh([FEATURE_LABEL.get(f, f) for f in d.feature], d.mean_abs_shap, color=cols,
                   edgecolor=INK, linewidth=0.6)
    for bar, f in zip(bars, d.feature):
        if f in C.LEVER_NAMES:
            bar.set_hatch("///")
    ax.set_xlabel("Mean |SHAP| (kg ha$^{-1}$)")
    ax.set_title("Global feature attribution\n(hatched = actionable levers)", fontsize=9.5)
    fig.savefig(F / f"fig_shap.{EXT}"); plt.close(fig)


def fig_validity():
    p = C.METRICS / "cf_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    g = d.groupby("method")[["valid_model", "valid_sim"]].mean()
    order = _order(g.index)
    g = g.loc[order]
    x = np.arange(len(order)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - w/2, g.valid_model, w, label="validity@model",
           color=FS.TWO_SERIES[0], edgecolor=INK, linewidth=0.6, hatch=FS.HATCH_TWO[0])
    ax.bar(x + w/2, g.valid_sim, w, label="validity@sim (WOFOST)",
           color=FS.TWO_SERIES[1], edgecolor=INK, linewidth=0.6, hatch=FS.HATCH_TWO[1])
    ax.set_xticks(x); ax.set_xticklabels([_disp(m) for m in order], rotation=30, ha="right")
    ax.set_ylabel("Validity"); ax.set_ylim(0, 1.18)
    ax.set_title("Model-validity vs simulator-verified validity", fontsize=10)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    fig.savefig(F / f"fig_validity.{EXT}"); plt.close(fig)


def fig_calibration():
    p = C.METRICS / "cf_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    methods = _order(d.method.unique())
    n = len(methods); ncol = 4; nrow = int(np.ceil(n/ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3*ncol, 3*nrow), sharex=True, sharey=True)
    axes = np.array(axes).ravel()
    lim = [d[["pred_gain", "sim_gain"]].min().min()/1000,
           d[["pred_gain", "sim_gain"]].max().max()/1000]
    for ax, m in zip(axes, methods):
        s = d[d.method == m]
        ax.scatter(s.pred_gain/1000, s.sim_gain/1000, s=10, alpha=0.55,
                   color=MCOL[m], edgecolor="none")
        ax.plot(lim, lim, ls="--", lw=0.8, color=INK)
        ax.set_title(_disp(m), fontsize=9); ax.set_xlim(lim); ax.set_ylim(lim)
    for ax in axes[n:]:
        ax.axis("off")
    fig.supxlabel("Predicted gain (t ha$^{-1}$)"); fig.supylabel("Simulated gain (t ha$^{-1}$)")
    fig.suptitle("Verification calibration: predicted vs realised yield gain")
    fig.savefig(F / f"fig_calibration.{EXT}"); plt.close(fig)


def fig_vergap():
    p = C.METRICS / "cf_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    order = _order(d.method.unique())
    data = [d[d.method == m].verification_gap.values/1000 for m in order]
    # sized close to its printed width (~3.3 in) so text stays legible after scaling
    fig, ax = plt.subplots(figsize=(4.4, 3.1))
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.2),
                    whiskerprops=dict(color=INK, lw=0.8),
                    capprops=dict(color=INK, lw=0.8))
    for patch in bp["boxes"]:
        patch.set_facecolor("#d9d9d9"); patch.set_edgecolor(INK); patch.set_linewidth(0.8)
    ax.axhline(0, color=INK, lw=0.8, ls="--")
    ax.set_xticklabels([_disp(m) for m in order], rotation=30, ha="right")
    ax.set_ylabel("Verification gap (t ha$^{-1}$)\n[predicted $-$ realised]")
    ax.set_title("Verification gap: predicted minus realised gain")
    fig.tight_layout()
    fig.savefig(F / f"fig_vergap.{EXT}"); plt.close(fig)


def fig_tradeoff():
    p = C.METRICS / "cf_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    g = d.groupby("method").agg(prox=("proximity", "mean"), simg=("sim_gain", "mean"),
                                cost=("cost", "mean"), vsim=("valid_sim", "mean"))
    order = _order(g.index)
    # the methods lie close together, so the legend goes to the right of the axes
    # (inside it would cover the points)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, m in enumerate(order):
        mk, sz = MARK.get(m, ("o", 110))
        ax.scatter(g.loc[m, "prox"], g.loc[m, "simg"]/1000, s=sz*0.6, marker=mk,
                   color=MCOL[m], edgecolor=INK, linewidth=0.7, alpha=0.95,
                   zorder=3 + i, label=_disp(m))
    ax.set_xlabel("Proximity (mean normalised change;\nlower = less disruptive)", fontsize=9)
    ax.set_ylabel("Realised yield gain (t ha$^{-1}$)", fontsize=9)
    ax.set_title("Recourse effort vs realised benefit", fontsize=9.5)
    ax.margins(x=0.08, y=0.12)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
              handletextpad=0.3, labelspacing=0.5)
    fig.tight_layout()
    fig.savefig(F / f"fig_tradeoff.{EXT}"); plt.close(fig)


def fig_pareto():
    p = C.METRICS / "cf_example_fronts.json"
    if not p.exists(): return
    ex = json.load(open(p))
    insts = sorted({k.split("|")[0] for k in ex})
    if not insts: return
    inst = insts[0]
    fig, ax = plt.subplots(figsize=(6.2, 4.7))
    present = [m for m in METHOD_ORDER if any(k == f"{inst}|{m}" for k in ex)]
    for m in present:
        Fv = np.array(ex[f"{inst}|{m}"])
        mk, _ = MARK.get(m, ("o", 110))
        ax.scatter(Fv[:, 2], Fv[:, 0]/1000, s=34, alpha=0.7, marker=mk,
                   color=MCOL.get(m, "#777777"), edgecolor=INK, linewidth=0.3, label=_disp(m))
    ax.scatter([0], [0], marker="*", s=240, color=INK, zorder=5)
    # label placed in axes coordinates (top left, clear of the points and of the legend),
    # so it stays inside the frame whatever the range of the fronts
    ax.annotate("ideal\n(no change, target met)", xy=(0.005, 0.03), xytext=(0.17, 0.90),
                textcoords="axes fraction",
                fontsize=7.5, color=INK, va="center", ha="center", zorder=6,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8,
                                connectionstyle="arc3,rad=-0.15"))
    ax.set_xlabel("Proximity $f_3$ — normalised amount of change (lower = less disruptive)", fontsize=8.5)
    ax.set_ylabel("Yield shortfall $f_1$ (t ha$^{-1}$; lower = closer to target)", fontsize=8.5)
    ax.set_title("Pareto fronts for one query field-season", fontsize=9.5)
    ax.legend(fontsize=7, loc="upper right", title="lower-left is better")
    fig.savefig(F / f"fig_pareto.{EXT}"); plt.close(fig)


def fig_cd():
    """Demsar-style critical-difference diagram on simulator-verified validity.
    Labels are listed on both sides with elbow leader lines, so clustered ranks
    stay legible; thick bars join methods whose mean ranks differ by < CD."""
    fr = C.METRICS / "friedman.csv"
    rk = C.METRICS / "ranks_valid_sim.csv"
    if not (fr.exists() and rk.exists()): return
    fri = pd.read_csv(fr).set_index("metric")
    ranks = pd.read_csv(rk, index_col=0)["mean_rank"].sort_values()
    names = list(ranks.index); rv = ranks.values
    cd = float(fri.loc["valid_sim", "CD"]) if "valid_sim" in fri.index else np.nan
    k = len(names)
    lo, hi = 1, k
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.set_xlim(lo - 2.6, hi + 2.6); ax.set_ylim(-0.6 - 0.42 * ((k + 1) // 2), 2.6); ax.axis("off")
    ax.plot([lo, hi], [0, 0], color=INK, lw=1.3)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [0, 0.10], color=INK, lw=1)
        ax.text(t, 0.20, str(t), ha="center", va="bottom", fontsize=8, color=INK)
    n_left = (k + 1) // 2
    for i, (nm, r) in enumerate(zip(names, rv)):
        left = i < n_left
        lvl = i if left else (k - 1 - i)            # right side: worst rank closest to the axis
        y = -0.45 - 0.42 * lvl
        xe = lo - 0.15 if left else hi + 0.15
        ax.plot([r, r, xe], [0, y, y], color=INK, lw=0.9)
        ax.plot([r], [0], "o", color=MCOL.get(nm, INK), ms=5, mec=INK, mew=0.5, zorder=4)
        ax.text(xe - 0.08 if left else xe + 0.08, y, f"{_disp(nm)} ({r:.2f})",
                ha="right" if left else "left", va="center", fontsize=8, color=INK)
    if not np.isnan(cd):
        groups = []
        for i in range(k):
            j = i
            while j + 1 < k and rv[j + 1] - rv[i] <= cd:
                j += 1
            if j > i:
                groups.append((i, j))
        groups = [g for g in groups if not any(o[0] <= g[0] and g[1] <= o[1] and o != g for o in groups)]
        gy = 0.55
        for a, b in groups:
            ax.plot([rv[a] - 0.04, rv[b] + 0.04], [gy, gy], color=INK, lw=4, solid_capstyle="round")
            gy += 0.28
        y_cd = 2.15
        ax.plot([lo, lo + cd], [y_cd, y_cd], color=INK, lw=2.5, solid_capstyle="butt")
        for xx in (lo, lo + cd):
            ax.plot([xx, xx], [y_cd - 0.10, y_cd + 0.10], color=INK, lw=1.5)
        ax.text(lo + cd / 2, y_cd + 0.15, f"CD = {cd:.2f}", ha="center", fontsize=8.5,
                fontweight="bold", color=INK)
    ax.set_title("Critical-difference diagram, simulator-verified validity "
                 "(mean rank; 1 = most often valid)", fontsize=10)
    fig.savefig(F / f"fig_cd.{EXT}"); plt.close(fig)


def fig_robust():
    p = C.METRICS / "robust_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    order = ["Nominal", "Robust-mean", "Robust-CVaR"]
    g = d.groupby("method").agg(ho=("heldout_valid", "mean"), rv=("robust_validity", "mean"),
                                my=("mean_yield", "mean"), wy=("worst_yield", "mean"),
                                cost=("cost", "mean")).loc[order]
    x = np.arange(len(order))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    a1.bar(x - 0.2, g.ho, 0.4, label="held-out query season",
           color=FS.TWO_SERIES[0], edgecolor=INK, linewidth=0.6, hatch=FS.HATCH_TWO[0])
    a1.bar(x + 0.2, g.rv, 0.4, label="all seasons",
           color=FS.TWO_SERIES[1], edgecolor=INK, linewidth=0.6, hatch=FS.HATCH_TWO[1])
    a1.set_xticks(x); a1.set_xticklabels(order); a1.set_ylim(0, 1.05)
    a1.set_ylabel("Simulator-verified validity"); a1.legend(frameon=False, fontsize=8)
    a1.set_title("Reliability: query season vs all seasons", fontsize=9.5)
    a2.bar(x-0.2, g.my/1000, 0.4, label="mean season",
           color=FS.TWO_SERIES[0], edgecolor=INK, linewidth=0.6, hatch=FS.HATCH_TWO[0])
    a2.bar(x+0.2, g.wy/1000, 0.4, label="worst season",
           color=FS.TWO_SERIES[1], edgecolor=INK, linewidth=0.6, hatch=FS.HATCH_TWO[1])
    a2.set_xticks(x); a2.set_xticklabels(order); a2.set_ylabel("Simulated yield (t ha$^{-1}$)")
    a2.set_ylim(0, 1.25 * float(g.my.max()) / 1000)
    a2.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    a2.set_title("Yield level across seasons", fontsize=9.5)
    fig.suptitle("Robust recourse under climate variability", fontsize=10.5)
    fig.savefig(F / f"fig_robust.{EXT}"); plt.close(fig)


def _binom_ci(k, n):
    from scipy.stats import binomtest
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return ci.low, ci.high


def fig_margin():
    """E9 + E11. (a) verified validity vs nitrogen added for fixed and calibrated
    margins, with the baselines; (b) calibration: nominal vs achieved reliability
    (exact binomial 95% CIs)."""
    p, pc = C.METRICS / "cf_margin.csv", C.METRICS / "cf_calibrated.csv"
    if not (p.exists() and pc.exists()): return
    m = pd.read_csv(p); cal = pd.read_csv(pc); rec = pd.read_csv(C.METRICS / "cf_records.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    g = m.groupby("delta").agg(v=("valid_sim", "mean"), n=("d_n", "mean"))
    a1.plot(g.n, g.v, "--s", color="#8a8a8a", mec=INK, lw=1.0, ms=5,
            label=r"fixed margin $\delta$", zorder=3)
    gc = cal[cal["mode"] == "global"].groupby("reliability").agg(v=("valid_sim", "mean"), n=("d_n", "mean"))
    a1.plot(gc.n, gc.v, "-o", color=MCOL["CF-Verify-NSGA2"], mec=INK, lw=1.3, ms=6,
            label="calibrated margin", zorder=4)
    for rel, r in gc.iterrows():
        a1.annotate(f"{100*rel:.0f}%", (r.n, r.v), textcoords="offset points", xytext=(5, -9),
                    fontsize=7.5, color=INK)
    for meth in ["MOC", "Wachter", "Random"]:
        s_ = rec[rec.method == meth]
        mk, sz = MARK.get(meth, ("o", 90))
        a1.scatter(s_.d_n.mean(), s_.valid_sim.mean(), marker=mk, s=sz * 0.6, color=MCOL[meth],
                   edgecolor=INK, linewidth=0.7, label=_disp(meth), zorder=5)
    a1.set_xlabel("Mean nitrogen added (kg ha$^{-1}$)", fontsize=9)
    a1.set_ylabel("Simulator-verified validity", fontsize=9); a1.set_ylim(0, 1.05)
    a1.set_title("(a) Reliability vs input use", fontsize=9.5)
    a1.legend(fontsize=7, frameon=False, loc="lower right")
    a2.plot([0.4, 1.0], [0.4, 1.0], ls="--", lw=0.8, color=INK, label="perfect calibration")
    for mode, mk, off in [("global", "o", -0.006), ("site", "^", 0.006)]:
        gg = cal[cal["mode"] == mode].groupby("reliability").valid_sim.agg(["sum", "count", "mean"])
        lo, hi = zip(*[_binom_ci(k, n) for k, n in zip(gg["sum"], gg["count"])])
        a2.errorbar(gg.index.values + off, gg["mean"],
                    yerr=[gg["mean"] - np.array(lo), np.array(hi) - gg["mean"]],
                    fmt=mk, ms=5, color=INK if mode == "global" else "#8a8a8a", capsize=3, lw=0.9,
                    label=f"{mode} calibration")
    a2.set_xlim(0.4, 1.0); a2.set_ylim(0.3, 1.0)
    a2.set_xlabel(r"Nominal reliability $1-\alpha$", fontsize=9)
    a2.set_ylabel("Achieved validity@sim", fontsize=9)
    a2.set_title("(b) Calibration of the margin", fontsize=9.5)
    a2.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(F / f"fig_margin.{EXT}"); plt.close(fig)


def fig_ablation():
    p = C.METRICS / "cf_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    keep = ["CF-Verify-NSGA2", "Ours-noPlaus", "Ours-noEnv"]
    d = d[d.method.isin(keep)]
    g = d.groupby("method").agg(vsim=("valid_sim", "mean"), prox=("proximity", "mean"),
                                cost=("cost", "mean"), ns=("n_surplus", "mean")).loc[keep]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4))
    for ax, col, ttl in zip(axes, ["vsim", "prox", "cost", "ns"],
                            ["validity@sim", "proximity", "cost ($)", "N surplus (kg/ha)"]):
        ax.bar(range(len(keep)), g[col], color=FS.THREE_SERIES, edgecolor=INK, linewidth=0.6)
        ax.set_xticks(range(len(keep))); ax.set_xticklabels(["Full", "$-$plaus", "$-$env"], fontsize=9)
        ax.set_title(ttl, fontsize=9.5)
    fig.suptitle("Ablation of plausibility constraint and environmental/cost objectives", fontsize=10.5)
    fig.savefig(F / f"fig_ablation.{EXT}"); plt.close(fig)


def fig_framework():
    """Black-and-white pipeline diagram. Boxes differ by LINE STYLE, not colour:
    solid = pipeline stages; dashed = primary oracle; dotted = independent
    cross-model oracles; dash-dotted = the check against measured yields.
    The safety margin precedes the optimiser (it raises the target the search aims at),
    and nothing leads from the verification band back into the search."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
    bw, bh = 1.95, 1.3
    P = 0.04       # the rounded boxes extend P beyond (x, y, w, h): their drawn edge

    def box(x, y, title, sub, ls="-", w=bw, h=bh):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={P}",
                     linewidth=1.4, edgecolor=INK, facecolor="white", linestyle=ls))
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h * 0.29, sub, ha="center", va="center", fontsize=6.6, color=MUT)

    # all connectors are horizontal or vertical and touch the drawn box edges exactly
    # (shrinkA/shrinkB = 0: no gap at either end)
    def arrow(x0, y0, x1, y1, ls="-"):
        assert x0 == x1 or y0 == y1, "connectors must be orthogonal"
        if ls != "-":
            # a dash pattern would also be applied to the outline of the arrowhead and
            # deform it: draw the shaft dashed, and the last short piece with the head solid
            n = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            tail = 0.16
            xm, ym = x1 - (x1 - x0) * tail / n, y1 - (y1 - y0) * tail / n
            ax.plot([x0, xm], [y0, ym], color=INK, lw=1.4, linestyle=ls)
            x0, y0 = xm, ym
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                     mutation_scale=14, color=INK, lw=1.4, linestyle="-",
                     shrinkA=0, shrinkB=0))

    def line(xs_, ys_):
        ax.plot(xs_, ys_, color=INK, lw=1.4, solid_capstyle="projecting")

    # --- pipeline row (solid) ---
    py = 3.55
    xs = [0.05, 2.25, 4.45, 6.65, 8.85]
    box(xs[0], py, "Crop model\n(WOFOST)", "training data:\nsites $\\times$ seasons\n$\\times$ sampled management")
    box(xs[1], py, "ML predictor\n(LightGBM)", "trained without the\nadvised season\n(out-of-season)")
    box(xs[2], py, "Calibrated\nsafety margin", "target raised by the\n$(1-\\alpha)$ quantile of\nout-of-season errors;\noptionally anchored on\nthe field's observed yield")
    box(xs[3], py, "Multi-objective\nrecourse", "NSGA-II/III, MOEA/D:\n5 objectives +\nplausibility")
    box(xs[4], py, "Recommended\nmanagement", "sowing date,\nnitrogen, irrigation")
    for x, xn in zip(xs[:-1], xs[1:]):
        arrow(x + bw + P, py + bh / 2, xn - P, py + bh / 2)

    # --- verification band (dashed container) ---
    cx0, cx1, cy0, cy1 = 3.85, 10.95, 0.40, 2.45
    ax.add_patch(FancyBboxPatch((cx0, cy0), cx1 - cx0, cy1 - cy0, boxstyle="round,pad=0.03",
                 linewidth=1.0, edgecolor=INK, facecolor="none", linestyle=(0, (6, 4))))
    ax.text(cx0 + 0.12, cy1 - 0.14, "Verification: re-simulate the recommendation in each crop model",
            ha="left", va="top", fontsize=7.4, style="italic", color=INK)
    vw, vy, vh = 2.15, 0.58, 1.18
    vxs = [4.05, 6.4, 8.75]
    box(vxs[0], vy, "WOFOST", "realised gain,\nvalidity@sim,\nverification gap", ls=(0, (5, 3)), w=vw, h=vh)
    box(vxs[1], vy, "DSSAT\nCERES-Wheat", "independent\ncross-check", ls=(0, (1, 2)), w=vw, h=vh)
    box(vxs[2], vy, "APSIM\nNext Gen Wheat", "independent\ncross-check", ls=(0, (1, 2)), w=vw, h=vh)

    # recommended management -> one vertical trunk -> horizontal bus -> three branches;
    # the trunk sits exactly above the APSIM branch, so the right branch continues it
    split_y = cy1 - 0.40
    trunk_x = xs[4] + bw / 2
    branch_x = [vx + vw / 2 for vx in vxs]
    assert abs(trunk_x - branch_x[2]) < 1e-9
    line([trunk_x, trunk_x], [py - P, split_y])
    line([branch_x[0], branch_x[2]], [split_y, split_y])
    for bx in branch_x:
        arrow(bx, split_y, bx, vy + vh + P)

    # climate-robust variant: a note attached to the recourse box by a thin leader
    # without an arrowhead (it is a variant of the objective, not a flow of results)
    rx = xs[3] + bw / 2
    note_y = (cy1 + py) / 2 - 0.05
    ax.plot([rx, rx], [py - P, note_y + 0.27], color=MUT, lw=0.8)
    ax.text(rx, note_y, "climate-robust variant:\nobjective aggregated over\nthe site's other seasons",
            ha="center", va="center", fontsize=6.8, style="italic", color=MUT)

    # --- check against measured yields (separate band: the same protocol, repeated
    # on two nitrogen-rate experiments; not fed by the simulated benchmark) ---
    fx0, fx1 = 0.05, 3.65
    ax.add_patch(FancyBboxPatch((fx0, cy0), fx1 - fx0, cy1 - cy0, boxstyle="round,pad=0.03",
                 linewidth=1.0, edgecolor=INK, facecolor="none", linestyle=(0, (6, 4))))
    ax.text(fx0 + 0.12, cy1 - 0.14, "Field check: the same protocol on measured yields",
            ha="left", va="top", fontsize=7.4, style="italic", color=INK)
    box(fx0 + 0.2, vy, "Nitrogen-rate experiments",
        "Broadbalk winter wheat, PRNT maize:\npredictor trained on the trial data;\n"
        "referee: measured yield response",
        ls=(0, (6, 2, 1, 2)), w=fx1 - fx0 - 0.4, h=vh)

    fig.savefig(F / f"fig_framework.{EXT}"); plt.close(fig)


def run():
    failed = []
    for fn in [fig_framework, fig_parity, fig_shap, fig_validity, fig_calibration,
               fig_vergap, fig_tradeoff, fig_pareto, fig_cd, fig_robust, fig_ablation,
               fig_margin]:
        try:
            fn(); print("  ok", fn.__name__)
        except Exception as e:
            print("  FAIL", fn.__name__, e); failed.append(fn.__name__)
    print("Figures done ->", F)
    if failed:
        raise RuntimeError(f"figure generation failed: {failed}")


if __name__ == "__main__":
    run()
