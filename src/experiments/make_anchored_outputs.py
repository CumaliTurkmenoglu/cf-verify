"""
Outputs of E12 (anchored counterfactual recourse; calibration cohort):
  results/metrics/anchored_summary.json   every number used in the text
  results/tables/tbl_anchored.tex         level vs anchored margins
  results/figures/fig_factual.pdf         why recourse fails: the factual residual
  results/figures/fig_anchored.pdf        calibration, input use, per-season reliability

Confidence intervals: exact binomial (Clopper-Pearson) over instances, and a
season-cluster bootstrap (whole seasons resampled), because the surrogate's
errors are shared by all fields of a season and instances are therefore not
independent.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

from .. import config as C
from . import figstyle as FS
from .make_tables import _tab, TAB_END, UNIT_KG, _sg

FS.apply()
INK, MUT = FS.INK, FS.MUT
LEVELS = [0.5, 0.7, 0.8, 0.9]
GREY = "#8a8a8a"


def _cp(k, n):
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return float(ci.low), float(ci.high)


def _cluster_ci(d, col="valid_sim", B=5000, seed=C.SEED):
    """Percentile CI of the mean when whole seasons are resampled."""
    rng = np.random.default_rng(seed)
    ys = np.sort(d.year.unique())
    sums = np.array([d[d.year == y][col].sum() for y in ys], float)
    cnts = np.array([(d.year == y).sum() for y in ys], float)
    idx = rng.integers(0, len(ys), size=(B, len(ys)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _sel(a, mode, rel):
    d = a[a["mode"] == mode]
    return d[d.reliability.isna()] if rel is None else d[np.isclose(d.reliability, rel)]


def summary():
    a = pd.read_csv(C.METRICS / "cf_anchored.csv")
    oof = pd.read_csv(C.METRICS / "predictor_oof.csv")
    S = {"n": int(a.inst.nunique()), "n_seasons": int(a.year.nunique()), "n_sites": int(a.site.nunique())}

    # --- structure of the surrogate's out-of-season error (all rows of the dataset) ---
    e = oof.oof_pred - oof.observed
    off = e.groupby([oof.site, oof.year]).transform("mean")
    S["err_sd"] = float(e.std()); S["err_offset_sd"] = float(off.std())
    S["err_within_sd"] = float((e - off).std()); S["err_offset_share"] = float(off.var() / e.var())

    # --- level-based recourse without a margin: the factual residual decides ---
    b = _sel(a, "level", None)
    e1 = b.pred_yield - b.sim_yield
    S["corr_e0_e1"] = float(np.corrcoef(b.e0, e1)[0, 1])
    S["valsim_under"] = float(b.valid_sim[b.e0 < 0].mean()); S["n_under"] = int((b.e0 < 0).sum())
    S["valsim_over"] = float(b.valid_sim[b.e0 > 0].mean()); S["n_over"] = int((b.e0 > 0).sum())
    S["level_err_sd"] = float(e1.std()); S["gain_err_sd"] = float(b.verification_gap.std())

    # --- every (mode, level) ---
    for mode in ("level", "anchored"):
        for rel in [None] + LEVELS:
            d = _sel(a, mode, rel)
            key = f"{mode}_{'base' if rel is None else int(round(100 * rel))}"
            k, n = d.valid_sim.sum(), len(d)
            lo, hi = _cp(k, n); clo, chi = _cluster_ci(d)
            per_season = d.groupby("year").valid_sim.mean()
            per_site = d.groupby("site").valid_sim.mean()
            S[key] = dict(
                n=int(n), valsim=float(d.valid_sim.mean()), lo=lo, hi=hi, clo=clo, chi=chi,
                valtol=float(d.valid_sim_tol.mean()), margin=float(d.margin.mean()),
                dN=float(d.d_n.mean()), cost=float(d.cost.mean()), nsurp=float(d.n_surplus.mean()),
                prox=float(d.proximity.mean()), reached=float(d.reached_opt.mean()),
                absgap=float(d.verification_gap.abs().mean()),
                season_min=float(per_season.min()), season_min_year=int(per_season.idxmin()),
                season_sd=float(per_season.std()), site_min=float(per_site.min()),
                site_min_name=str(per_site.idxmin()), site_sd=float(per_site.std()),
                seasons_below=int((per_season < (rel or 0) - 0.10).sum()) if rel else 0)
    # paired comparison of the two bases (exact McNemar)
    lb = _sel(a, "level", None).set_index("inst").valid_sim
    ab = _sel(a, "anchored", None).set_index("inst").valid_sim.reindex(lb.index)
    n01, n10 = int(((lb == 0) & (ab == 1)).sum()), int(((lb == 1) & (ab == 0)).sum())
    S["base_mcnemar_p"] = float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    # nitrogen saved by anchoring at equal nominal reliability (paired, 90%)
    l9 = _sel(a, "level", 0.9).set_index("inst"); a9 = _sel(a, "anchored", 0.9).set_index("inst").reindex(l9.index)
    S["dN_saving_90"] = float((l9.d_n - a9.d_n).mean())
    S["margin_ratio_90"] = float(a9.margin.mean() / l9.margin.mean())
    json.dump(S, open(C.METRICS / "anchored_summary.json", "w"), indent=1)
    return a, S


def table(S):
    lines = [_tab("lcccccc"), r"\toprule",
             r"\textbf{Setting} & \hd{Margin\\" + UNIT_KG + r"} & \hd{val@\\sim} & \hd{95\% CI\\\hdu{(seasons)}}"
             r" & \hd{Lowest\\season} & \hd{$\Delta$N\\" + UNIT_KG + r"} & \hd{Cost\\\hdu{(\$)}}\\", r"\midrule"]
    for mode, title in [("level", r"Level-based recourse (factual yield not used)"),
                        ("anchored", r"Anchored recourse (factual yield used)")]:
        lines.append(r"\multicolumn{7}{l}{\emph{" + title + r"}}\\")
        for rel in [None] + LEVELS:
            r = S[f"{mode}_{'base' if rel is None else int(round(100 * rel))}"]
            lab = r"\quad no margin" if rel is None else r"\quad $1-\alpha=" + f"{100*rel:.0f}" + r"\%$"
            mg = "--" if rel is None else _sg(r["margin"])
            lines.append(f"{lab} & {mg} & {r['valsim']:.2f} & {r['clo']:.2f}--{r['chi']:.2f} & "
                         f"{r['season_min']:.2f} & {r['dN']:.0f} & {r['cost']:.0f}" + r"\\")
        if mode == "level":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", TAB_END]
    (C.TABLES / "tbl_anchored.tex").write_text("\n".join(lines))


def fig_factual(a, S):
    b = _sel(a, "level", None)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.8, 3.5))
    # (a) success rate against the factual residual, in equal-count bins
    q = pd.qcut(b.e0, 10)
    g = b.groupby(q, observed=True).agg(x=("e0", "mean"), v=("valid_sim", "mean"), k=("valid_sim", "sum"),
                                         n=("valid_sim", "size"))
    lo, hi = zip(*[_cp(k, n) for k, n in zip(g.k, g.n)])
    a1.errorbar(g.x / 1000, g.v, yerr=[g.v - np.array(lo), np.array(hi) - g.v], fmt="-o", ms=5,
                color=INK, lw=1.1, capsize=3)
    a1.axvline(0, color=MUT, lw=0.8, ls=":"); a1.axhline(0.5, color=MUT, lw=0.8, ls=":")
    a1.set_xlabel("Over-prediction of the factual yield, $e_0$ (t ha$^{-1}$)", fontsize=9)
    a1.set_ylabel("Simulator-verified validity", fontsize=9); a1.set_ylim(-0.03, 1.03)
    a1.set_title("(a) Success depends on the factual residual", fontsize=9.5)
    # (b) the error is carried from the factual to the recommended management
    e1 = (b.pred_yield - b.sim_yield) / 1000
    a2.scatter(b.e0 / 1000, e1, s=7, color=GREY, alpha=0.5, edgecolor="none")
    lim = [min(b.e0.min() / 1000, e1.min()), max(b.e0.max() / 1000, e1.max())]
    a2.plot(lim, lim, ls="--", lw=0.8, color=INK)
    a2.set_xlim(lim); a2.set_ylim(lim)
    a2.set_xlabel("Over-prediction at the factual management, $e_0$ (t ha$^{-1}$)", fontsize=9)
    a2.set_ylabel("Over-prediction at the recommendation (t ha$^{-1}$)", fontsize=9)
    a2.set_title(f"(b) The error carries over ($r={S['corr_e0_e1']:.2f}$)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig_factual.pdf"); plt.close(fig)


def fig_anchored(a, S):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(9.6, 3.2))     # drawn near print size
    style = {"level": dict(fmt="-s", color=GREY, mfc="white", label="level-based"),
             "anchored": dict(fmt="-o", color=INK, mfc=INK, label="anchored")}
    # (a) calibration with season-cluster CIs
    a1.plot([0.4, 1.0], [0.4, 1.0], ls="--", lw=0.8, color=INK, label="perfect calibration")
    for mode, off in [("level", -0.006), ("anchored", 0.006)]:
        v = np.array([S[f"{mode}_{int(100*r)}"]["valsim"] for r in LEVELS])
        lo = np.array([S[f"{mode}_{int(100*r)}"]["clo"] for r in LEVELS])
        hi = np.array([S[f"{mode}_{int(100*r)}"]["chi"] for r in LEVELS])
        st = style[mode]
        a1.errorbar(np.array(LEVELS) + off, v, yerr=[v - lo, hi - v], fmt=st["fmt"][1:], ms=5,
                    color=st["color"], mfc=st["mfc"], mec=INK, capsize=3, lw=0.9, label=st["label"])
    a1.set_xlim(0.4, 1.0); a1.set_ylim(0.3, 1.0)
    a1.set_xlabel(r"Nominal reliability $1-\alpha$", fontsize=9)
    a1.set_ylabel("Achieved validity@sim", fontsize=9)
    a1.set_title("(a) Calibration", fontsize=9.5); a1.legend(fontsize=7, frameon=False, loc="upper left")
    # (b) reliability against nitrogen added
    for mode in ("level", "anchored"):
        keys = [f"{mode}_base"] + [f"{mode}_{int(100*r)}" for r in LEVELS[1:]]
        x = [S[k]["dN"] for k in keys]; y = [S[k]["valsim"] for k in keys]
        st = style[mode]
        a2.plot(x, y, st["fmt"], color=st["color"], mfc=st["mfc"], mec=INK, ms=5, lw=1.1, label=st["label"])
        for k, xx, yy in zip(keys, x, y):
            lab = "none" if k.endswith("base") else k.split("_")[1] + "%"
            a2.annotate(lab, (xx, yy), textcoords="offset points",
                        xytext=(5, -10) if mode == "level" else (-6, 6),
                        ha="left" if mode == "level" else "right", fontsize=7, color=INK)
    x0, x1 = a2.get_xlim(); a2.set_xlim(x0 - 5, x1 + 3)       # room for the point labels
    a2.set_xlabel("Mean nitrogen added (kg ha$^{-1}$)", fontsize=9)
    a2.set_ylabel("Achieved validity@sim", fontsize=9); a2.set_ylim(0.3, 1.0)
    a2.set_title("(b) Reliability vs input use", fontsize=9.5); a2.legend(fontsize=7, frameon=False, loc="lower right")
    # (c) per-season reliability at a nominal 90%
    for mode, dx in [("level", -0.17), ("anchored", 0.17)]:
        d = _sel(a, mode, 0.9); ps = d.groupby("year").valid_sim.mean()
        st = style[mode]
        a3.plot(ps.index.values + dx, ps.values, st["fmt"][1:], color=st["color"], mfc=st["mfc"], mec=INK,
                ms=4.5, label=st["label"])
    a3.axhline(0.9, ls="--", lw=0.8, color=INK)
    a3.set_xticks(sorted(a.year.unique())[::2]); a3.tick_params(axis="x", labelrotation=45)
    a3.set_ylim(0.0, 1.05); a3.set_xlabel("Harvest season", fontsize=9)
    a3.set_ylabel("Achieved validity@sim", fontsize=9)
    a3.set_title("(c) Per season, nominal 90%", fontsize=9.5); a3.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig_anchored.pdf"); plt.close(fig)


def run():
    if not (C.METRICS / "cf_anchored.csv").exists():
        print("cf_anchored.csv missing -- run src.experiments.run_anchored first"); return
    a, S = summary()
    table(S); fig_factual(a, S); fig_anchored(a, S)
    print("E12 outputs written. Summary:")
    print(f"  error variance in the site-season offset: {S['err_offset_share']:.2f}; corr(e0, e') {S['corr_e0_e1']:.2f}")
    print(f"  level, no margin: val@sim {S['level_base']['valsim']:.3f} "
          f"(under-predicted factual {S['valsim_under']:.2f}, over-predicted {S['valsim_over']:.2f})")
    for mode in ("level", "anchored"):
        for k in ["base", "50", "70", "80", "90"]:
            r = S[f"{mode}_{k}"]
            print(f"  {mode:8s} {k:>4s}: margin {r['margin']:6.0f}  val@sim {r['valsim']:.3f} "
                  f"CP[{r['lo']:.3f},{r['hi']:.3f}] season-CI[{r['clo']:.3f},{r['chi']:.3f}]  "
                  f"min season {r['season_min']:.2f} ({r['season_min_year']})  dN {r['dN']:.0f}")


if __name__ == "__main__":
    run()
