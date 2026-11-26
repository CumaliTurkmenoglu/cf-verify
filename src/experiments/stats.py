"""
E3 -- Statistical comparison of methods over query instances (paired design).

* Friedman omnibus test + Nemenyi post-hoc (critical-difference diagram) per metric.
* Planned paired comparisons of CF-Verify-NSGA2 against every other method,
  covering every comparison the manuscript makes:
    binary validity@sim   -> exact McNemar test (discordant pairs, binomial)
    continuous metrics    -> Wilcoxon signed-rank
  with Holm step-down correction within each metric family.
* Percentile-bootstrap 95% CIs of every method's mean (instances resampled).
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, binomtest
import scikit_posthocs as sph

from .. import config as C

# metric -> higher_is_better
METRICS = {
    "sim_gain": True,
    "valid_sim": True,
    "proximity": False,
    "cost": False,
    "n_surplus": False,
    "abs_ver_gap": False,
}
REF = "CF-Verify-NSGA2"
PAIRED = ["valid_sim", "valid_sim_tol", "verification_gap", "abs_ver_gap",
          "sim_gain", "proximity", "cost", "n_surplus"]
CI_METRICS = ["valid_model", "valid_sim", "valid_sim_tol", "verification_gap",
              "sim_gain", "proximity", "cost", "n_surplus"]


def _with_derived(rec):
    return rec.assign(abs_ver_gap=rec["verification_gap"].abs())


def _pivot(rec, metric):
    piv = _with_derived(rec).pivot_table(index="inst", columns="method", values=metric, aggfunc="mean")
    return piv.dropna(axis=0, how="any")


def mean_ranks(piv, higher_better):
    r = piv.rank(axis=1, ascending=not higher_better)       # rank 1 = best
    return r.mean(axis=0).sort_values()


def critical_difference(n_methods, n_instances, alpha=0.05):
    # Nemenyi CD = q_alpha * sqrt(k(k+1)/(6N)); q_0.05 from Demsar (2006)
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    return q[n_methods] * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_instances))


def holm(pvals):
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvals, float); k = len(p)
    out = np.full(k, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    running = 0.0
    m = ok.sum()
    for rank, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def mcnemar_exact(a, b):
    """Exact McNemar on paired binary outcomes; returns (n_a_only, n_b_only, p)."""
    a = np.asarray(a).astype(bool); b = np.asarray(b).astype(bool)
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(n01, n, 0.5).pvalue
    return n01, n10, p


def bootstrap_ci(x, n_boot=5000, seed=C.SEED):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_comparisons(rec):
    rec = _with_derived(rec)
    rows = []
    for metric in PAIRED:
        if metric not in rec:
            continue
        piv = rec.pivot_table(index="inst", columns="method", values=metric).dropna()
        others = [m for m in piv.columns if m != REF]
        block = []
        for m in others:
            a, b = piv[REF].values, piv[m].values
            if metric.startswith("valid"):
                n01, n10, p = mcnemar_exact(a, b)
                block.append(dict(metric=metric, ref=REF, vs=m, test="McNemar-exact",
                                  ref_mean=a.mean(), vs_mean=b.mean(),
                                  ref_only=n01, vs_only=n10, p=p))
            else:
                try:
                    p = wilcoxon(a, b).pvalue
                except ValueError:
                    p = 1.0
                block.append(dict(metric=metric, ref=REF, vs=m, test="Wilcoxon",
                                  ref_mean=a.mean(), vs_mean=b.mean(),
                                  ref_median=np.median(a), vs_median=np.median(b), p=p))
        for r, ph in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = ph; r["sig_0.05"] = bool(ph < 0.05)
        rows.extend(block)
    return pd.DataFrame(rows)


def method_cis(rec):
    rows = []
    for m, g in rec.groupby("method"):
        for metric in CI_METRICS:
            if metric in g:
                mu, lo, hi = bootstrap_ci(g[metric].values)
                rows.append(dict(method=m, metric=metric, mean=mu, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def run():
    rec = pd.read_csv(C.METRICS / "cf_records.csv")
    friedman_rows = []
    for metric, hib in METRICS.items():
        piv = _pivot(rec, metric)
        if piv.shape[0] < 5 or piv.shape[1] < 3:
            continue
        stat, p = friedmanchisquare(*[piv[c].values for c in piv.columns])
        friedman_rows.append(dict(metric=metric, n_inst=piv.shape[0],
                                  n_methods=piv.shape[1], chi2=stat, pvalue=p,
                                  CD=critical_difference(piv.shape[1], piv.shape[0])))
        mean_ranks(piv, hib).round(3).to_csv(C.METRICS / f"ranks_{metric}.csv", header=["mean_rank"])
        nem = sph.posthoc_nemenyi_friedman(piv.values)
        nem.index = piv.columns; nem.columns = piv.columns
        nem.round(4).to_csv(C.METRICS / f"nemenyi_{metric}.csv")
    pd.DataFrame(friedman_rows).to_csv(C.METRICS / "friedman.csv", index=False)

    pc = paired_comparisons(rec)
    pc.to_csv(C.METRICS / "paired_tests.csv", index=False)
    method_cis(rec).to_csv(C.METRICS / "method_ci.csv", index=False)

    print("E3 done. Friedman:\n", pd.DataFrame(friedman_rows).round(4).to_string())
    print("\nPaired tests vs", REF, "(Holm):\n",
          pc[["metric", "vs", "test", "ref_mean", "vs_mean", "p_holm"]].round(4).to_string())
    return friedman_rows


if __name__ == "__main__":
    run()
