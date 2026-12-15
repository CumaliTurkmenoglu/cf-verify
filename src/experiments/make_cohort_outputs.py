"""
Outputs of E13 (method comparison replicated on the 1000-instance cohort):
  results/metrics/cohort_summary.json   every number used in the text
  results/tables/tbl_cohort.tex         per-method reliability with intervals
  results/tables/tbl_cohort_full.tex    the further metrics (Supplementary Material)

Per method: model- and simulator-validity, exact-binomial and season-cluster
intervals, mean verification gap with a season-cluster interval, and the paired
difference in simulator-validity from CF-Verify-NSGA-II (season-cluster interval
and exact McNemar test, Holm-adjusted). Friedman/Nemenyi ranks on validity@sim.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from scipy.stats import binomtest, friedmanchisquare

from .. import config as C
from . import stats as ST
from .make_tables import _tab, TAB_END, UNIT_KG, _disp, _sg, METHOD_ORDER

REF = "CF-Verify-NSGA2"
GUIDED = ["CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD", "MOC", "Wachter",
          "Ours-noPlaus", "Ours-noEnv"]
CONVERGED = [m for m in GUIDED if m != "CF-Verify-NSGA3"]


def _cp(k, n):
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return float(ci.low), float(ci.high)


def _cluster_ci_mean(values, years, B=5000, seed=C.SEED):
    """Percentile interval of a mean when whole seasons are resampled."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float); y = np.asarray(years)
    ys = np.unique(y)
    sums = np.array([v[y == k].sum() for k in ys]); cnts = np.array([(y == k).sum() for k in ys], float)
    idx = rng.integers(0, len(ys), size=(B, len(ys)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summary():
    rec = pd.read_csv(C.METRICS / "cf_cohort_records.csv")
    rec["abs_gap"] = rec.verification_gap.abs()
    S = {"n": int(rec.inst.nunique())}
    piv = rec.pivot_table(index="inst", columns="method", values="valid_sim")
    years = rec.drop_duplicates("inst").set_index("inst").year.reindex(piv.index).values
    pvals, order = [], []
    for meth in METHOD_ORDER:
        d = rec[rec.method == meth]
        if d.empty:
            continue
        lo, hi = _cp(d.valid_sim.sum(), len(d)); clo, chi = _cluster_ci_mean(d.valid_sim, d.year)
        glo, ghi = _cluster_ci_mean(d.verification_gap, d.year)
        r = dict(n=int(len(d)), valmod=float(d.valid_model.mean()), valsim=float(d.valid_sim.mean()),
                 lo=lo, hi=hi, clo=clo, chi=chi, valtol=float(d.valid_sim_tol.mean()),
                 gain=float(d.sim_gain.mean()), prox=float(d.proximity.mean()), cost=float(d.cost.mean()),
                 nsurp=float(d.n_surplus.mean()), dN=float(d.d_n.mean()),
                 gap=float(d.verification_gap.mean()), gap_lo=glo, gap_hi=ghi,
                 absgap=float(d.abs_gap.mean()), plausviol=float(d.plaus_viol.mean()),
                 over_med=float((d.pred_yield - d.y_target).median()))
        fail = d[d.valid_sim == 0]            # how narrowly do the failed recommendations miss?
        r.update(miss_med=float((fail.y_target - fail.sim_yield).median()) if len(fail) else float("nan"),
                 fail_tol=float(fail.valid_sim_tol.mean()) if len(fail) else float("nan"))
        if meth != REF:
            diff = (piv[meth] - piv[REF]).values
            dlo, dhi = _cluster_ci_mean(diff, years)
            _, _, p = ST.mcnemar_exact(piv[meth].values > 0.5, piv[REF].values > 0.5)
            r.update(diff=float(diff.mean()), diff_lo=dlo, diff_hi=dhi, p_raw=float(p))
            pvals.append(p); order.append(meth)
        S[meth] = r
    for meth, ph in zip(order, ST.holm(pvals)):
        S[meth]["p_holm"] = float(ph)
    # ranks on validity@sim
    full = piv.dropna()
    ranks = ST.mean_ranks(full, True)
    S["ranks"] = {k: float(v) for k, v in ranks.items()}
    S["cd"] = float(ST.critical_difference(full.shape[1], full.shape[0]))
    S["friedman_p"] = float(friedmanchisquare(*[full[c].values for c in full.columns]).pvalue)
    g = [S[m]["valsim"] for m in GUIDED if m in S]
    S["valsim_min_guided"], S["valsim_max_guided"] = float(min(g)), float(max(g))
    S["valmod_min_conv"] = float(min(S[m]["valmod"] for m in CONVERGED + ["Random"] if m in S))
    allv = [S[m]["valsim"] for m in METHOD_ORDER if m in S]
    S["valsim_min_all"], S["valsim_max_all"] = float(min(allv)), float(max(allv))
    S["random_gap_guided"] = float(S["Random"]["valsim"] - S["valsim_max_guided"])
    S["max_abs_diff_guided"] = float(max(abs(S[m]["diff"]) for m in GUIDED if m in S and m != REF))
    S["gap_min_guided"] = float(min(S[m]["gap"] for m in GUIDED if m in S))
    S["gap_max_guided"] = float(max(S[m]["gap"] for m in GUIDED if m in S))
    S["absgap_min_guided"] = float(min(S[m]["absgap"] for m in GUIDED if m in S))
    S["absgap_max_guided"] = float(max(S[m]["absgap"] for m in GUIDED if m in S))
    json.dump(S, open(C.METRICS / "cohort_summary.json", "w"), indent=1)
    return rec, S


def table(S):
    lines = [_tab("lcccccc"), r"\toprule",
             r"\textbf{Method} & \hd{val@\\mod} & \hd{val@\\sim} & \hd{95\% CI\\\hdu{(seasons)}}"
             r" & \hd{$\Delta$ val@sim\\\hdu{(points; 95\% CI)}} & \hd{Over-\\shoot\\" + UNIT_KG
             + r"} & \hd{$\Delta$N\\" + UNIT_KG + r"}\\", r"\midrule"]
    for meth in METHOD_ORDER:
        if meth not in S:
            continue
        r = S[meth]
        if meth == REF:
            dcol = "--"
        else:
            star = r"$^{*}$" if r["p_holm"] < 0.05 else ""
            dcol = f"${100*r['diff']:+.1f}${star} (${100*r['diff_lo']:+.1f}$, ${100*r['diff_hi']:+.1f}$)"
        lines.append(f"{_disp(meth)} & {r['valmod']:.2f} & {r['valsim']:.2f} & {r['clo']:.2f}--{r['chi']:.2f} & "
                     f"{dcol} & {_sg(r['over_med'])} & {r['dN']:.0f}" + r"\\")
    lines += [r"\bottomrule", TAB_END]
    (C.TABLES / "tbl_cohort.tex").write_text("\n".join(lines))


def table_full(S):
    """Further metrics of the cohort comparison (same columns as the table of the second set)."""
    lines = [_tab("lcccccccc"), r"\toprule",
             r"\textbf{Method} & \hd{Sim.\\gain\\" + UNIT_KG + r"} & \textbf{Prox.} & \hd{Cost\\\hdu{(\$)}}"
             r" & \hd{N-surp.\\" + UNIT_KG + r"} & \hd{Ver.\\gap\\" + UNIT_KG + r"} & \hd{$|$Ver.\\gap$|$\\"
             + UNIT_KG + r"} & \hd{Within\\2\%} & \hd{Outside\\plaus.}\\", r"\midrule"]
    for meth in METHOD_ORDER:
        if meth not in S:
            continue
        r = S[meth]
        lines.append(f"{_disp(meth)} & {r['gain']:.0f} & {r['prox']:.3f} & {r['cost']:.0f} & {r['nsurp']:.0f} & "
                     f"{_sg(r['gap'])} & {r['absgap']:.0f} & {r['valtol']:.2f} & {r['plausviol']:.2f}" + r"\\")
    lines += [r"\bottomrule", TAB_END]
    (C.TABLES / "tbl_cohort_full.tex").write_text("\n".join(lines))


def run():
    if not (C.METRICS / "cf_cohort_records.csv").exists():
        print("cf_cohort_records.csv missing -- run src.experiments.run_cohort_methods first"); return
    rec, S = summary(); table(S); table_full(S)
    print(f"E13 outputs written (n={S['n']}). CD={S['cd']:.3f}, Friedman p={S['friedman_p']:.2g}")
    for meth in METHOD_ORDER:
        if meth not in S: continue
        r = S[meth]
        extra = "" if meth == REF else (f"  diff {100*r['diff']:+.1f} [{100*r['diff_lo']:+.1f},{100*r['diff_hi']:+.1f}] "
                                        f"p_holm {r['p_holm']:.3g}")
        print(f"  {meth:18s} val@mod {r['valmod']:.2f} val@sim {r['valsim']:.3f} season-CI[{r['clo']:.3f},{r['chi']:.3f}] "
              f"rank {S['ranks'].get(meth, float('nan')):.2f} gap {r['gap']:+.0f} [{r['gap_lo']:+.0f},{r['gap_hi']:+.0f}] "
              f"dN {r['dN']:.0f}{extra}")


if __name__ == "__main__":
    run()
