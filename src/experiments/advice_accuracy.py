"""
Accuracy of the yield predictions behind the pre-season nitrogen advice (E15/E16, unseen year).
Descriptive addition of 2026-12-27: same models, settings, inputs and folds as run_promise.part_cd; nothing re-tuned.
Also: how far failed counterfactual advice missed its target, and success by the sign of the model's error at the plot.
  python -m src.experiments.advice_accuracy [n_jobs | quick]
Outputs: results/metrics/advice_accuracy.csv, advice_misses.csv, advice_nitrogen.csv, results/tables/tbl_accuracy.tex
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed

from .. import config as C
from .run_agronomic import boot, load
from .run_promise import make

KINDS = {"LightGBM": "LightGBM", "XGBoost": "XGBoost", "RandomForest": "Random forest", "MLP": "Neural network", "Ridge": "Ridge regression"}


def fold(kind, tr, te, feats):
    m = make(kind, feats); m.fit(tr[feats + ["n"]].values, tr.y.values)
    return m.predict(te[feats + ["n"]].values)


def score(y, p, u):
    d = pd.DataFrame(dict(y=y, p=p, u=u)); g = d.groupby("u"); my, mp = g.y.transform("mean"), g.p.transform("mean")
    r2 = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    e = d.p - d.y; off = (mp - my)
    return dict(r2=r2(d.y, d.p), rmse=np.sqrt((e ** 2).mean()), bias=e.mean(), r2_response=r2(d.y - my, d.p - mp),
                r2_level=r2(g.y.mean(), g.p.mean()), offset_share=off.var() / e.var())


def accuracy(n_jobs):
    jobs, meta, D = [], [], {}
    for name in ("wheat", "maize"):
        df, ctx, wx, _ = load(name); df = df.reset_index(drop=True); D[name] = df
        for t in np.unique(df.year):
            a, b = df.year.values != t, df.year.values == t
            for k in KINDS:
                jobs.append(delayed(fold)(k, df[a], df[b], ctx)); meta.append((name, k, b))
            jobs.append(delayed(fold)("LightGBM", df[a], df[b], ctx + wx)); meta.append((name, "LightGBM+weather", b))
    out = Parallel(n_jobs=n_jobs)(jobs); P = {}
    for (name, k, b), p in zip(meta, out):
        P.setdefault((name, k), np.full(len(D[name]), np.nan))[b] = p
    S = pd.DataFrame([dict(data=n, model=k, plots=len(p), **score(D[n].y.values, p, D[n].dec.values)) for (n, k), p in P.items()])
    S.to_csv(C.METRICS / "advice_accuracy.csv", index=False); print(S.round(3).to_string(index=False))
    m = lambda v, f: format(v, f).replace("-", "$-$")
    L = []
    for i, (n, head) in enumerate((("wheat", "Wheat"), ("maize", "Maize"))):
        L += ([r"\midrule"] if i else []) + [rf"\multicolumn{{5}}{{l}}{{\emph{{{head}, unseen year}}}}\\"]
        s = S[S.data == n].set_index("model")
        for k, lab in {**KINDS, "LightGBM+weather": "LightGBM with the season's weather"}.items():
            r = s.loc[k]; L.append(rf"\quad {lab} & {m(r.r2, '.2f')} & {r.rmse / 1000:.1f} & {m(r.r2_response, '.2f')} & {m(r.r2_level, '.2f')}\\")
    (C.METRICS.parent / "tables" / "tbl_accuracy.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def misses():
    c = pd.read_csv(C.METRICS / "promise_cf_trials.csv"); c = c[~c.margin80].copy()
    c["short"] = c.target - c.field_yield; c["under"] = c.y0_pred < c.y0
    R = []
    for (crop, mode, rule), g in c.groupby(["crop", "mode", "target_rule"]):
        f = g[g.valid_field == 0]
        R.append(dict(crop=crop, mode=mode, target=rule, n=len(g), slack=g.slack.mean(), met=g.valid_field.mean(), median_short=f.short.median(),
                      within5=(g.field_yield >= .95 * g.target).mean(), met_if_under=g[g.under].valid_field.mean(), met_if_over=g[~g.under].valid_field.mean()))
    for (crop, mode), g in c.groupby(["crop", "mode"]):
        f = g[g.valid_field == 0]
        R.append(dict(crop=crop, mode=mode, target="all", n=len(g), slack=g.slack.mean(), met=g.valid_field.mean(), median_short=f.short.median(),
                      within5=(g.field_yield >= .95 * g.target).mean(), met_if_under=g[g.under].valid_field.mean(), met_if_over=g[~g.under].valid_field.mean()))
    R = pd.DataFrame(R); R.to_csv(C.METRICS / "advice_misses.csv", index=False); print(R.round(3).to_string(index=False))


def nitrogen():
    """N rate and N above the optimum of the advice relative to the fixed rate (secondary outcome of E15)."""
    R = []
    for name in ("wheat_year", "wheat_past", "maize_year", "maize_siteyear"):
        a = pd.read_csv(C.METRICS / f"agronomic_{name}.csv"); a = a[a.price == "base"]; x = a[a.method == "fixed"].set_index("dec")
        ex = lambda t: np.maximum(t.n - t.n_opt, 0)
        for m in ("ml", "rf_eonr", "ml_sel80"):
            g = a[a.method == m].set_index("dec"); y = x.loc[g.index]; cl = g.cluster.values
            d, e = (g.n - y.n).values, (ex(g) - ex(y)).values
            dl, dh = boot(d, cl, np.random.default_rng(C.SEED)); el, eh = boot(e, cl, np.random.default_rng(C.SEED))
            R.append(dict(data=name, method=m, d_n=d.mean(), d_n_lo=dl, d_n_hi=dh, excess=ex(g).mean(), excess_fixed=ex(y).mean(),
                          d_excess=e.mean(), d_excess_lo=el, d_excess_hi=eh))
    R = pd.DataFrame(R); R.to_csv(C.METRICS / "advice_nitrogen.csv", index=False); print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 230)
    misses(); nitrogen()
    if sys.argv[1:] != ["quick"]:
        accuracy(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
