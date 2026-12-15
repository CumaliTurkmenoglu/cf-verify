"""
Combined cross-model outputs: DSSAT + APSIM (two independent mechanistic oracles)
vs WOFOST. One table and one two-panel figure.
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .. import config as C
from . import figstyle as FS

FS.apply()
ORDER = FS.METHOD_ORDER
DISPLAY = {"Ours-noPlaus": r"CF-Verify ($-$plaus)", "Ours-noEnv": r"CF-Verify ($-$env)"}
DISPLAY_FIG = FS.DISPLAY
MCOL = FS.MCOL
MARK = FS.MARK
INK = FS.INK


def _summary():
    dd = pd.read_csv(C.METRICS / "cf_crossmodel_dssat.csv")
    ap = pd.read_csv(C.METRICS / "cf_crossmodel_apsim.csv")
    # gains: groupby-mean skips NaN; % beneficial computed on completed runs only
    gd = pd.DataFrame({
        "dssat": dd.groupby("method").dssat_gain.mean(),
        "dben": dd.groupby("method").dssat_gain.apply(lambda s: (s.dropna() > 0).mean()),
        "dn": dd.groupby("method").dssat_gain.apply(lambda s: s.notna().mean())})
    ga = pd.DataFrame({
        "apsim": ap.groupby("method").apsim_gain.mean(),
        "aben": ap.groupby("method").apsim_gain.apply(lambda s: (s.dropna() > 0).mean()),
        "an": ap.groupby("method").apsim_gain.apply(lambda s: s.notna().mean())})
    pred = dd.groupby("method").pred_gain.mean()
    return dd, ap, gd, ga, pred


def write_table(pred=None, gd=None, ga=None):
    """LaTeX table only (natural-width columns, stacked headers -- see make_tables)."""
    if pred is None:
        _, _, gd, ga, pred = _summary()
    u = r"\\\hdu{(kg ha$^{-1}$)}"
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc}", r"\toprule",
             r"\textbf{Method} & \hd{Predicted\\gain" + u + r"} & \hd{DSSAT\\gain" + u
             + r"} & \hd{DSSAT\\beneficial} & \hd{APSIM\\gain" + u + r"} & \hd{APSIM\\beneficial}\\",
             r"\midrule"]
    for m in ORDER:
        lines.append(f"{DISPLAY.get(m, m)} & {pred[m]:.0f} & {gd.loc[m,'dssat']:.0f} & {100*gd.loc[m,'dben']:.0f}\\% & "
                     f"{ga.loc[m,'apsim']:.0f} & {100*ga.loc[m,'aben']:.0f}\\%\\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (C.TABLES / "tbl_crossmodel_multi.tex").write_text("\n".join(lines))


def run():
    dd, ap, gd, ga, pred = _summary()
    apsim_completion = float(ap.apsim_gain.notna().mean())
    rd = np.corrcoef(dd.dropna(subset=["wofost_gain", "dssat_gain"]).wofost_gain,
                     dd.dropna(subset=["wofost_gain", "dssat_gain"]).dssat_gain)[0, 1]
    ra = np.corrcoef(ap.dropna(subset=["wofost_gain", "apsim_gain"]).wofost_gain,
                     ap.dropna(subset=["wofost_gain", "apsim_gain"]).apsim_gain)[0, 1]
    # the two independent oracles against EACH OTHER (same counterfactuals)
    da = dd[["inst", "method", "dssat_gain"]].merge(
        ap[["inst", "method", "apsim_gain"]], on=["inst", "method"], how="inner").dropna(
        subset=["dssat_gain", "apsim_gain"])
    rda = np.corrcoef(da.dssat_gain, da.apsim_gain)[0, 1]

    write_table(pred, gd, ga)

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.4, 4.3), sharey=False)
    # panels (a,b): each independent oracle vs WOFOST; panel (c): the two oracles vs each other
    panels = [(a1, dd.wofost_gain, dd.dssat_gain, rd, "WOFOST", "DSSAT", dd.method),
              (a2, ap.wofost_gain, ap.apsim_gain, ra, "WOFOST", "APSIM", ap.method),
              (a3, da.dssat_gain, da.apsim_gain, rda, "DSSAT", "APSIM", da.method)]
    for (ax, xv, yv, r, xlab, ylab, meth), letter in zip(panels, "abc"):
        for m in ORDER:
            sel = (meth == m).values
            mk, _ = MARK.get(m, ("o", 30))
            ax.scatter(xv[sel]/1000, yv[sel]/1000, s=16, alpha=0.55, marker=mk,
                       color=MCOL[m], label=DISPLAY_FIG.get(m, m),
                       edgecolor=INK, linewidth=0.25)
        hi = float(np.nanmax([xv.max(), yv.max()]))/1000*1.05
        ax.plot([-0.5, hi], [-0.5, hi], ls="--", lw=0.8, color=INK)
        ax.axhline(0, color=INK, lw=0.5, alpha=0.4)
        ax.set_xlim(-0.5, hi); ax.set_ylim(min(-0.5, float(np.nanmin(yv))/1000), hi)
        ax.set_xlabel(f"{xlab} realised gain (t ha$^{{-1}}$)")
        ax.set_ylabel(f"{ylab} realised gain (t ha$^{{-1}}$)")
        ax.set_title(f"({letter}) {ylab} vs {xlab}  (r = {r:.2f})", fontsize=9.5)
    # one legend below the panels (it would hide points inside a panel); no title in the artwork
    hs, ls = a1.get_legend_handles_labels()
    fig.legend(hs, ls, fontsize=7.5, loc="lower center", ncol=len(ls), frameon=False,
               handletextpad=0.3, columnspacing=1.2, markerscale=1.6)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(C.FIGURES / "fig_crossmodel_multi.pdf")
    plt.close(fig)
    print(f"Saved combined cross-model outputs. DSSAT r={rd:.3f}, APSIM r={ra:.3f}, DSSAT-APSIM r={rda:.3f}")
    print(f"APSIM completion rate: {apsim_completion:.1%}")
    print("DSSAT:\n", gd.round(3).to_string())
    print("APSIM:\n", ga.round(3).to_string())


if __name__ == "__main__":
    run()
