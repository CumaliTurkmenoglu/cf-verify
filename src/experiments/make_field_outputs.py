"""
Outputs of E14 (check of the recourse findings against MEASURED yields):
  results/metrics/field_summary.json   every number used in the text
  results/tables/tbl_field.tex         reliability of certified advice, by target
  results/figures/fig_field.pdf        calibration on field data and the role of slack

A recommendation is "certified" when the predictor rates the (margin-raised)
target as reachable within the range of nitrogen rates of the experiment; its
reliability is the share of certified recommendations whose yield, read from the
measured response of the field-season, meets the target. Confidence intervals
resample whole blocks (seasons or site-years), because the predictor's errors
are shared by all plots of a block.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .. import config as C
from . import figstyle as FS
from .make_tables import _tab, TAB_END, UNIT_KG

FS.apply()
INK, MUT = FS.INK, FS.MUT
GREY = "#8a8a8a"
LEVELS = [0.5, 0.7, 0.8, 0.9]
NAMES = ["broadbalk", "ransom", "ransom_split"]
TITLE = {"broadbalk": "Winter wheat, Broadbalk", "ransom": "Maize, PRNT trials",
         "ransom_split": "Maize, PRNT trials (split application)"}


def _key(rel):
    return "base" if rel is None else str(int(round(100 * rel)))


def _ratio_ci(num, den, B=5000, seed=C.SEED):
    """Percentile CI of sum(num)/sum(den) when whole blocks are resampled."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    d = den[idx].sum(axis=1); ok = d > 0
    r = num[idx].sum(axis=1)[ok] / d[ok]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def _cell(d, groups):
    """d: all queries of one (target, mode, level)."""
    c = d[d.certified == 1]
    num = c.groupby("group").valid_field.sum().reindex(groups, fill_value=0.0)
    den = c.groupby("group").valid_field.size().reindex(groups, fill_value=0.0)
    lo, hi = _ratio_ci(num.values, den.values)
    return dict(n=int(len(d)), n_cert=int(len(c)), share=float(len(c) / len(d)),
                rel=float(c.valid_field.mean()) if len(c) else float("nan"), clo=lo, chi=hi,
                margin=float(d.margin.mean()), dN=float(c.d_n.mean()) if len(c) else float("nan"),
                nochange=float((c.d_n == 0).mean()) if len(c) else float("nan"))


def summarise(name):
    o = pd.read_csv(C.METRICS / f"field_{name}.csv")
    fit = json.load(open(C.METRICS / f"field_{name}_fit.json"))
    dc = pd.read_csv(C.METRICS / f"field_{name}_deccal.csv")
    info = fit["info"]; groups = np.sort(o.group.unique())
    S = dict(name=info["name"], crop=info["crop"], n_plots=info["n_rows"], n_units=info["n_units"],
             n_fit_units=info["n_fit_units"], n_groups=info["n_groups"], group_label=info["group_label"],
             rates=info["rates"], years=info["years"], r2=fit["r2"], rmse=fit["rmse"],
             r2_between=fit["r2_between"], r2_within=fit["r2_within"], y_mean=fit["y_mean"],
             err_offset_share=fit["err_offset_share"], fit_resid_sd=fit["fit_resid_sd"],
             targets=info["targets"], ample=info["targets"][1], replicated=fit["replicated"], T={})
    for referee, rules in (("fitted", info["targets"]), ("raw", ["q75"])):
        for rule in rules:
            t = o[(o.referee == referee) & (o.target_rule == rule)]
            if not len(t):
                continue
            R = dict(slack=float(t.slack.mean()), n=int(t[(t["mode"] == "level") & t.reliability.isna()].shape[0]),
                     rate=(None if rule == "q75" else int(rule[1:])))
            for mode in ("level", "anchored"):
                R[mode] = {}
                for rel in [None] + LEVELS:
                    d = t[t["mode"] == mode]
                    d = d[d.reliability.isna()] if rel is None else d[np.isclose(d.reliability, rel)]
                    R[mode][_key(rel)] = _cell(d, groups)
            # the factual residual decides (level-based, no margin, certified advice)
            b = t[(t["mode"] == "level") & t.reliability.isna() & (t.certified == 1)]
            R["under"] = float(b.valid_field[b.e0 < 0].mean()); R["over"] = float(b.valid_field[b.e0 > 0].mean())
            if referee == "fitted":
                R["dec"] = {}
                for mode in ("level", "anchored"):
                    R["dec"][mode] = {}
                    for rel in LEVELS:
                        d = dc[(dc.target_rule == rule) & (dc["mode"] == mode) & np.isclose(dc.reliability, rel)]
                        g = d.set_index("group").reindex(groups).fillna(0.0)
                        lo, hi = _ratio_ci(g.n_valid.values, g.n_certified.values)
                        nc = float(d.n_certified.sum())
                        R["dec"][mode][_key(rel)] = dict(
                            n=int(d.n.sum()), n_cert=int(nc), share=float(nc / d.n.sum()),
                            rel=float(d.n_valid.sum() / nc) if nc else float("nan"), clo=lo, chi=hi,
                            margin=float(d.margin.median()) if d.margin.notna().any() else float("nan"),
                            abstain=float(d.n[d.margin.isna()].sum() / d.n.sum()))
            S["T" if referee == "fitted" else "T_raw"] = {**S.get("T" if referee == "fitted" else "T_raw", {}), rule: R}
    return S


def _lab(rule):
    return "benchmark rule" if rule == "q75" else f"yield at {int(rule[1:])} kg N"


def table(S):
    def cell(r):
        if r["n_cert"] == 0:
            return "--"
        return f"{100 * r['rel']:.0f} ({100 * r['share']:.0f})"
    lines = [_tab("lrrlcccc"), r"\toprule",
             r"\textbf{Target} & \hd{Slack\\" + UNIT_KG + r"} & \hd{Queries} & \textbf{Recourse} & "
             r"\hd{No\\margin} & \multicolumn{3}{c}{\textbf{Nominal reliability}}\\",
             r"\cmidrule{6-8}",
             r" & & & & & \textbf{70\%} & \textbf{80\%} & \textbf{90\%}\\",
             r"\midrule"]
    for k, name in enumerate(["broadbalk", "ransom"]):
        D = S[name]
        n_plots = f"{D['n_plots']:,}".replace(",", "{,}")
        head = f"{TITLE[name]} ({n_plots} plots, {D['n_groups']} {D['group_label']}s)"
        if k:
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{8}{l}{\emph{" + head + r"}}\\")
        order = sorted(D["targets"], key=lambda r: -D["T"][r]["slack"])
        for rule in order:
            R = D["T"][rule]
            for mode, lab in (("level", "level"), ("anchored", "anchored")):
                first = (r"\quad " + _lab(rule) + f" & {R['slack']:.0f} & {R['n']}") if mode == "level" else " & & "
                lines.append(first + f" & {lab} & " + " & ".join(cell(R[mode][q]) for q in ("base", "70", "80", "90"))
                             + r"\\")
    lines += [r"\bottomrule", TAB_END]
    (C.TABLES / "tbl_field.tex").write_text("\n".join(lines))


def figure(S):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    lv = [0.7, 0.8, 0.9]
    for ax, name, tag in zip(axes[:2], ["broadbalk", "ransom"], "ab"):
        D = S[name]
        ax.plot([0.6, 1.0], [0.6, 1.0], ls="--", lw=0.8, color=INK)
        for rule, ls, with_ci in ((D["ample"], "-", True), ("q75", ":", False)):
            R = D["T"][rule]
            for mode, mk, col, mfc, off in (("level", "s", GREY, "white", -0.006), ("anchored", "o", INK, INK, 0.006)):
                v = np.array([R[mode][_key(r)]["rel"] for r in lv])
                x = np.array(lv) + off
                kind = "ample slack" if with_ci else "benchmark target"
                ax.plot(x, v, ls=ls, lw=1.0, color=col, marker=mk, ms=5, mfc=mfc if with_ci else "white", mec=col,
                        label=f"{'level-based' if mode == 'level' else 'anchored'}, {kind}")
                if with_ci:
                    lo = np.array([R[mode][_key(r)]["clo"] for r in lv]); hi = np.array([R[mode][_key(r)]["chi"] for r in lv])
                    ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor=col, capsize=3, lw=0.9)
        ax.set_xlim(0.65, 0.95); ax.set_ylim(0.0, 1.02); ax.set_xticks(lv)
        ax.set_xlabel(r"Nominal reliability $1-\alpha$", fontsize=9)
        ax.set_ylabel("Reliability of certified advice", fontsize=9)
        ax.set_title(f"({tag}) {TITLE[name].split(',')[0]} ({'Broadbalk' if name == 'broadbalk' else 'PRNT'})",
                     fontsize=9.5)
    axes[0].legend(fontsize=6.6, frameon=False, loc="lower left", handlelength=2.6)
    ax = axes[2]
    for name, mk in (("broadbalk", "o"), ("ransom", "^")):
        D = S[name]
        order = sorted(D["targets"], key=lambda r: D["T"][r]["slack"])
        x = [D["T"][r]["slack"] / 1000 for r in order]
        for mode, col, mfc, ls in (("level", GREY, "white", "--"), ("anchored", INK, INK, "-")):
            y = [D["T"][r][mode]["80"]["rel"] for r in order]
            ax.plot(x, y, ls=ls, lw=1.0, color=col, marker=mk, ms=5.5, mfc=mfc, mec=col,
                    label=f"{'wheat' if name == 'broadbalk' else 'maize'}, {'level-based' if mode == 'level' else 'anchored'}")
    ax.axhline(0.8, ls="--", lw=0.8, color=INK)
    ax.set_ylim(0.0, 1.02); ax.set_xlabel("Slack of the target (t ha$^{-1}$)", fontsize=9)
    ax.set_ylabel("Reliability of certified advice", fontsize=9)
    ax.set_title("(c) Nominal 80%, by slack", fontsize=9.5)
    ax.legend(fontsize=6.6, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig_field.pdf"); plt.close(fig)


def run():
    S = {}
    for name in NAMES:
        if (C.METRICS / f"field_{name}.csv").exists():
            S[name] = summarise(name)
    if "broadbalk" not in S or "ransom" not in S:
        print("field_*.csv missing -- run src.experiments.run_fieldcheck broadbalk / ransom first"); return
    json.dump(S, open(C.METRICS / "field_summary.json", "w"), indent=1)
    table(S); figure(S)
    print("E14 outputs written.")
    for name, D in S.items():
        print(f"== {D['name']}: {D['n_plots']} plots, {D['n_units']} field-seasons, {D['n_groups']} {D['group_label']}s; "
              f"R2 {D['r2']:.2f} (between {D['r2_between']:.2f}, within {D['r2_within']:.2f}), offset share "
              f"{D['err_offset_share']:.2f}")
        for rule in sorted(D["targets"], key=lambda r: -D["T"][r]["slack"]):
            R = D["T"][rule]
            for mode in ("level", "anchored"):
                s = "  ".join(f"{k}: {100*R[mode][k]['rel']:.0f}% [{100*R[mode][k]['clo']:.0f},{100*R[mode][k]['chi']:.0f}] "
                              f"({100*R[mode][k]['share']:.0f}%)" for k in ("base", "70", "80", "90"))
                dq = "  ".join(f"{k}: {100*R['dec'][mode][k]['rel']:.0f}% ({100*R['dec'][mode][k]['share']:.0f}%)"
                               for k in ("70", "80", "90"))
                print(f"  {rule:5s} slack {R['slack']:5.0f} {mode:8s} {s} | decision-level {dq}")
            print(f"        level, no margin: e0<0 {R['under']:.2f}, e0>0 {R['over']:.2f}")


if __name__ == "__main__":
    run()
