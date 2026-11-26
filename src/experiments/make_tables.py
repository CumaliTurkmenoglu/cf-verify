"""
Emit LaTeX table bodies (booktabs, natural-width tabular*) from results/metrics/
into results/tables/*.tex, ready to \\input into the manuscript.
"""
from __future__ import annotations
import pandas as pd
from .. import config as C

T = C.TABLES
METHOD_ORDER = ["CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD",
                "MOC", "Wachter", "Random", "Ours-noPlaus", "Ours-noEnv"]
# Consistent publication display names (one CF-Verify family; ablations labelled
# by what they remove rather than a separate "Ours" brand).
DISPLAY = {"Ours-noPlaus": r"CF-Verify ($-$plaus)", "Ours-noEnv": r"CF-Verify ($-$env)"}


def _disp(m):
    return DISPLAY.get(m, m)

METRIC_LABEL = {
    "sim_gain": "Realised gain", "valid_sim": "Validity@sim",
    "proximity": "Proximity", "cost": "Cost", "n_surplus": "N surplus",
    "abs_ver_gap": "$|$Ver.\\ gap$|$",
}


def _esc(s):
    """Escape LaTeX-special underscores in free text (site/metric names)."""
    return str(s).replace("_", "\\_")


# Natural-width columns spread across the text width: unlike equal-width tabularx
# columns, a column is never narrower than its header, so labels cannot run into
# the neighbouring column. Long headers are stacked with \hd{...} (see preamble).
def _tab(spec):
    return r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + spec + "}"


TAB_END = r"\end{tabular*}"
UNIT_KG = r"\hdu{(kg ha$^{-1}$)}"
# stacked header labels for the mean-rank table
RANK_HD = {"abs_ver_gap": r"$|$Ver.\\gap$|$", "cost": "Cost", "n_surplus": r"N\\surplus",
           "proximity": "Proximity", "sim_gain": r"Realised\\gain", "valid_sim": r"Validity\\@sim"}


def _site(s):
    """'Novi_Sad_RS' -> 'Novi Sad, RS' for display."""
    name, cc = str(s).rsplit("_", 1)
    return f"{name.replace('_', ' ')}, {cc}"


def _mlabel(m):
    return METRIC_LABEL.get(m, _esc(m))


def _ms(series):
    return f"{series.mean():.2f} $\\pm$ {series.std():.2f}"


def tbl_predictor():
    p = C.METRICS / "predictor_cv.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    lines = [_tab("lcccc"), r"\toprule",
             r"\textbf{Model} & \textbf{CV} & \textbf{$R^2$} & \hd{RMSE\\" + UNIT_KG
             + r"} & \hd{MAE\\" + UNIT_KG + r"}\\",
             r"\midrule"]
    for _, r in d.iterrows():
        lines.append(f"{r['model']} & {r['cv']} & {r['R2']:.3f} & {r['RMSE']:.0f} & {r['MAE']:.0f}\\\\")
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_predictor.tex").write_text("\n".join(lines))


def tbl_cf():
    p = C.METRICS / "cf_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    order = [m for m in METHOD_ORDER if m in set(d.method)]
    lines = [_tab("lccccccc"), r"\toprule",
             r"\textbf{Method} & \hd{val@\\mod} & \hd{val@\\sim} & \hd{Sim.\\gain\\" + UNIT_KG
             + r"} & \textbf{Prox.} & \hd{Cost\\\hdu{(\$)}} & \hd{N-surp.\\" + UNIT_KG
             + r"} & \hd{Ver.\\gap\\" + UNIT_KG + r"}\\",
             r"\midrule"]
    for m in order:
        s = d[d.method == m]
        lines.append(
            f"{_disp(m)} & {s.valid_model.mean():.2f} & {s.valid_sim.mean():.2f} & "
            f"{s.sim_gain.mean():.0f} & {s.proximity.mean():.3f} & {s.cost.mean():.0f} & "
            f"{s.n_surplus.mean():.0f} & {_sg(s.verification_gap.mean())}\\\\")
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_cf.tex").write_text("\n".join(lines))


def tbl_friedman():
    p = C.METRICS / "friedman.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    lines = [_tab("lcccc"), r"\toprule",
             r"\textbf{Metric} & \textbf{$N$} & \textbf{$k$} & \hd{Friedman\\$\chi^2$} & \textbf{$p$-value}\\",
             r"\midrule"]
    for _, r in d.iterrows():
        pv = "$<$0.001" if r['pvalue'] < 1e-3 else f"{r['pvalue']:.3f}"
        lines.append(f"{_mlabel(r['metric'])} & {int(r['n_inst'])} & {int(r['n_methods'])} & {r['chi2']:.1f} & {pv}\\\\")
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_friedman.tex").write_text("\n".join(lines))


def tbl_ranks():
    import glob
    files = sorted(glob.glob(str(C.METRICS / "ranks_*.csv")))
    if not files: return
    cols = {}
    for f in files:
        metric = f.split("ranks_")[1].replace(".csv", "")
        cols[metric] = pd.read_csv(f, index_col=0)["mean_rank"]
    R = pd.DataFrame(cols)
    R = R.reindex([m for m in METHOD_ORDER if m in R.index])
    metrics = list(R.columns)
    lines = [_tab("l" + "c"*len(metrics)), r"\toprule",
             r"\textbf{Method} & " + " & ".join(f"\\hd{{{RANK_HD.get(m, _mlabel(m))}}}" for m in metrics) + r"\\",
             r"\midrule"]
    for m, row in R.iterrows():
        lines.append(f"{_disp(m)} & " + " & ".join(f"{row[c]:.2f}" for c in metrics) + r"\\")
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_ranks.tex").write_text("\n".join(lines))


def tbl_robust():
    p = C.METRICS / "robust_records.csv"
    if not p.exists(): return
    d = pd.read_csv(p)
    order = ["Nominal", "Robust-mean", "Robust-CVaR"]
    lines = [_tab("lcccccc"), r"\toprule",
             r"\textbf{Strategy} & \hd{Held-out\\season\\validity} & \hd{All-season\\reliability}"
             r" & \hd{Mean yield\\" + UNIT_KG + r"} & \hd{Worst yield\\" + UNIT_KG
             + r"} & \textbf{Prox.} & \hd{Cost\\\hdu{(\$)}}\\",
             r"\midrule"]
    for m in order:
        s = d[d.method == m]
        if len(s) == 0: continue
        lines.append(f"{m} & {s.heldout_valid.mean():.2f} & {s.robust_validity.mean():.2f} & "
                     f"{s.mean_yield.mean():.0f} & {s.worst_yield.mean():.0f} & "
                     f"{s.proximity.mean():.3f} & {s.cost.mean():.0f}\\\\")
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_robust.tex").write_text("\n".join(lines))


def _sg(x, fmt=".0f", plus=False):
    """Signed number in math mode, so negatives get a true minus sign (not a hyphen)."""
    s = format(x, ("+" if plus else "") + fmt)
    return "$" + s + "$"


def _fmt_delta(x, unit_eps=0.5):
    """Format a lever change; sub-threshold values render as an explicit near-zero
    so an unused lever reads as negligible rather than as a hard, ambiguous '0'."""
    return r"$\approx$0" if abs(x) < unit_eps else _sg(x, plus=True)


def tbl_cases():
    """Representative (not top-gain) simulator-verified NSGA-II recommendations,
    selected deterministically to span the decision space so the table shows every
    lever in action where site conditions make it decisive. Nitrogen is the primary
    lever (see the realised-gain correlations reported alongside the table); irrigation matters at
    the water-limited continental sites; sowing is the least-used lever. Selection
    reads only results/metrics/cf_records.csv -- no re-optimisation or re-simulation."""
    p = C.METRICS / "cf_records.csv"
    if not p.exists(): return
    df = pd.read_csv(p)
    v = df[(df.method == "CF-Verify-NSGA2") & (df.role == "main")
           & (df.valid_sim == 1) & (df.sim_gain > 0)].copy()
    if v.empty: return
    v["label"] = v.site.astype(str) + " (" + v.year.astype(int).astype(str) + ")"

    chosen, used_labels = [], set()

    def take(cand, by, archetype, ascending=False):
        cand = cand[~cand.label.isin(used_labels)].sort_values(
            [by, "site", "year"], ascending=[ascending, True, True])
        if len(cand):
            r = cand.iloc[0].copy(); r["archetype"] = archetype
            chosen.append(r); used_labels.add(r.label)

    # Archetypes, in an order that keeps the scarce sowing case from being consumed
    # by the irrigation rule (both peak at the same site-season).
    take(v[(v.d_irr.abs() < 0.5) & (v.d_sowing.abs() < 0.5)], "sim_gain", "nitrogen")      # N only
    take(v[(v.d_n > 50) & (v.d_irr >= 20)], "sim_gain", "nirrig")                # N + irrigation
    take(v[v.d_sowing.abs() >= 3], "sim_gain", "sowing")                          # sowing shift
    take(v[v.d_irr >= 20], "d_irr", "irrigation")                                 # irrigation-led
    take(v, "sim_gain", "breadth")                                                # next-best, new site-season
    sub = pd.DataFrame(chosen).sort_values("sim_gain", ascending=False)
    sub[["archetype", "inst", "site", "year", "d_sowing", "d_n", "d_irr", "y0_sim", "sim_yield",
         "sim_gain"]].to_csv(C.METRICS / "cases_selected.csv", index=False)   # feeds the text macros

    lines = [_tab("lccccc"), r"\toprule",
             r"\textbf{Site (season)} & \hd{$\Delta$sowing\\\hdu{(d)}} & \hd{$\Delta$N\\" + UNIT_KG
             + r"} & \hd{$\Delta$irrig.\\\hdu{(mm)}} & \hd{Baseline\\$\to$ new\\" + UNIT_KG
             + r"} & \hd{Realised\\gain\\" + UNIT_KG + r"}\\",
             r"\midrule"]
    for _, r in sub.iterrows():
        lines.append(
            f"{_site(r['site'])} ({int(r['year'])}) & {_fmt_delta(r['d_sowing'])} & "
            f"{_sg(r['d_n'], plus=True)} & {_fmt_delta(r['d_irr'])} & "
            f"{r['y0_sim']:.0f}$\\to${r['sim_yield']:.0f} & {_sg(r['sim_gain'], plus=True)}\\\\")
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_cases.tex").write_text("\n".join(lines))


def tbl_margin():
    """E9 + E11: fixed relative and uncertainty-calibrated safety margins for
    CF-Verify-NSGA2, against the main baselines (validity judged on the ORIGINAL target)."""
    p, pc = C.METRICS / "cf_margin.csv", C.METRICS / "cf_calibrated.csv"
    if not p.exists(): return
    m = pd.read_csv(p); rec = pd.read_csv(C.METRICS / "cf_records.csv")
    lines = [_tab("lccccccc"), r"\toprule",
             r"\textbf{Setting} & \hd{Margin\\" + UNIT_KG + r"} & \hd{val@\\sim} & \hd{Within\\2\%}"
             r" & \hd{$\Delta$N\\" + UNIT_KG + r"} & \hd{Cost\\\hdu{(\$)}} & \hd{N-surp.\\" + UNIT_KG
             + r"} & \textbf{Prox.}\\", r"\midrule"]

    def row(label, s, margin):
        mg = "--" if margin is None else _sg(margin)
        return (f"{label} & {mg} & {s.valid_sim.mean():.2f} & {s.valid_sim_tol.mean():.2f} & "
                f"{s.d_n.mean():.0f} & {s.cost.mean():.0f} & {s.n_surplus.mean():.0f} & "
                f"{s.proximity.mean():.3f}" + r"\\")
    lines.append(r"\multicolumn{8}{l}{\emph{Fixed relative margin (target raised by $\delta$)}}\\")
    for d_, g in m.groupby("delta"):
        lines.append(row(r"\quad $\delta=" + f"{100*d_:.0f}" + r"\%$", g, (g.y_opt - g.y_target).mean()))
    if pc.exists():
        cal = pd.read_csv(pc); cal = cal[cal["mode"] == "global"]
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{8}{l}{\emph{Calibrated margin (nominal reliability $1-\alpha$)}}\\")
        for rel, g in cal.groupby("reliability"):
            lines.append(row(r"\quad $1-\alpha=" + f"{100*rel:.0f}" + r"\%$", g, g.margin.mean()))
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\emph{Baselines (no margin)}}\\")
    for meth in ["MOC", "Random"]:
        lines.append(row(r"\quad " + _disp(meth), rec[rec.method == meth], None))
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_margin.tex").write_text("\n".join(lines))


def tbl_seeds():
    """E10: optimiser-seed stability (mean and seed-to-seed range per method)."""
    files = [C.METRICS / "cf_records.csv"] + [C.METRICS / f"cf_records_seed{k}.csv"
                                              for k in range(1, C.N_SEEDS)]
    files = [f for f in files if f.exists()]
    if len(files) < 2: return
    per_seed = [pd.read_csv(f).groupby("method")[["valid_sim", "verification_gap", "proximity"]].mean()
                for f in files]
    S = pd.concat(per_seed, keys=range(len(per_seed)), names=["seed", "method"])
    order = [m for m in METHOD_ORDER if m in S.index.get_level_values("method")]
    lines = [_tab("lccc"), r"\toprule",
             r"\textbf{Method} & \hd{val@sim\\\hdu{mean [min, max]}} & \hd{Ver.\ gap\\\hdu{mean [min, max]}}"
             r" & \hd{Prox.\\\hdu{mean [min, max]}}\\", r"\midrule"]
    for meth in order:
        g = S.xs(meth, level="method")
        cells = [f"{g[c].mean():.2f} [{g[c].min():.2f}, {g[c].max():.2f}]" if c != "verification_gap"
                 else f"{_sg(g[c].mean())} [{_sg(g[c].min())}, {_sg(g[c].max())}]"
                 for c in ["valid_sim", "verification_gap", "proximity"]]
        lines.append(f"{_disp(meth)} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", TAB_END]
    (T / "tbl_seeds.tex").write_text("\n".join(lines))


def run():
    failed = []
    for fn in [tbl_predictor, tbl_cf, tbl_friedman, tbl_ranks, tbl_robust, tbl_cases,
               tbl_margin, tbl_seeds]:
        try:
            fn(); print("  ok", fn.__name__)
        except Exception as e:
            print("  FAIL", fn.__name__, e); failed.append(fn.__name__)
    print("Tables done ->", T)
    if failed:
        raise RuntimeError(f"table generation failed: {failed}")


if __name__ == "__main__":
    run()
