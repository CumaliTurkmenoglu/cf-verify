"""
E11 -- Uncertainty-calibrated (conformal-style) safety margin.

A recommendation succeeds when the TRUE yield at the recommended management,
y = yhat - e (e = over-prediction of the surrogate), reaches the target y*.
Requiring  yhat >= y* + q_{1-alpha},  where q_{1-alpha} is the (1-alpha) quantile of
the surrogate's over-prediction on UNSEEN seasons, makes success probable with
nominal reliability 1-alpha for an exchangeable test point (split-conformal logic).

Calibration set for a query in season t: the leave-one-year-out (out-of-season)
residuals of every OTHER season (predictor_oof.csv, the same tuned model family
as the recourse surrogate); season t itself is excluded, so the margin uses no
information from the season being advised on (jackknife-style). Two variants:
  global : residuals of all sites
  site   : residuals of the query's own site only (site-conditional)
The quantile uses the finite-sample rank ceil((n+1)(1-alpha)).

Because the optimiser deliberately searches for managements that the surrogate
rates just above the raised threshold, it may preferentially land where the
surrogate over-predicts (the optimiser's curse), so the achieved reliability is
measured, not assumed, by WOFOST verification.
"""
from __future__ import annotations
import math, time
import numpy as np, pandas as pd

from .. import config as C
from .. import predictor as P
from ..counterfactual import nsga as N, metrics as MET
from . import common as CM


def conformal_margin(oof, year, site, alpha, mode):
    d = oof[oof.year != year]
    if mode == "site":
        d = d[d.site == site]
    over = np.sort((d.oof_pred - d.observed).values)
    n = len(over)
    k = min(n, math.ceil((n + 1) * (1.0 - alpha)))
    return float(over[k - 1])


def _process(i, qrow, feat_names, model, plaus, specs, pop, ngen, seed):
    CM.silence_worker()
    model = P.single_thread(model)
    q = pd.Series(qrow); year = int(q.year)
    m0 = q[C.LEVER_NAMES].values.astype(float)
    pred = N.Predictor(model, feat_names, q[feat_names].values.astype(float))
    y0_pred = float(pred.predict(m0[None, :])[0]); y0_sim = float(q.yield_kgha)
    y_target = float(q.y_target)
    out = []
    for mode, alpha, margin in specs:
        y_opt = y_target + margin
        res = N.generate(pred, m0, y_opt, plaus, method="nsga2", objective_set="ours",
                         use_plaus=True, pop=pop, ngen=ngen, seed=seed)
        cf = N.select_cf(pred, res, m0, y_opt)
        d = MET.cf_descriptors(pred, m0, cf, y0_pred, y_target)
        sy = CM.wofost(q.site, year, cf)
        v, v_tol = CM.validity(sy, y_target)
        out.append(dict(
            inst=i, site=q.site, year=year, mode=mode, alpha=alpha, reliability=1 - alpha,
            margin=margin, y_target=y_target, y_opt=y_opt, y0_sim=y0_sim,
            pred_yield=d["pred_yield"], sim_yield=sy, pred_gain=d["pred_gain"],
            sim_gain=sy - y0_sim, valid_model_opt=float(d["pred_yield"] >= y_opt),
            valid_sim=v, valid_sim_tol=v_tol, verification_gap=d["pred_gain"] - (sy - y0_sim),
            proximity=d["proximity"], cost=d["cost"], n_surplus=d["n_surplus"],
            d_sowing=d["d_sowing"], d_n=d["d_n"], d_irr=d["d_irr"]))
    return out


def run(pilot=False):
    df = CM.master(pilot)
    q = CM.queries()
    oof = pd.read_csv(C.METRICS / "predictor_oof.csv")
    models, plaus = CM.setup(df, q)
    pop = 24 if pilot else C.POP_SIZE
    ngen = 20 if pilot else C.N_GEN
    seed = C.OPT_SEEDS[0]
    print(f"E11 calibrated margin: instances={len(q)} reliabilities={[1 - a for a in C.CONFORMAL_ALPHAS]}",
          flush=True)
    jobs = []
    for _, r in q.iterrows():
        specs = [(mode, a, conformal_margin(oof, int(r.year), r.site, a, mode))
                 for mode in ("global", "site") for a in C.CONFORMAL_ALPHAS]
        jobs.append((int(r.inst), r.to_dict(), models[int(r.year)], plaus[int(r.year)], specs))
    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=1 if pilot else -1, backend="loky", verbose=5)(
        delayed(_process)(i, row, P.FEATURES, mdl, pl, specs, pop, ngen, seed)
        for i, row, mdl, pl, specs in jobs)
    out = pd.DataFrame([x for b in res for x in b])
    out.to_csv(C.METRICS / "cf_calibrated.csv", index=False)
    summ = out.groupby(["mode", "reliability"]).agg(
        margin=("margin", "mean"), achieved=("valid_sim", "mean"), dN=("d_n", "mean"),
        cost=("cost", "mean")).round(3)
    print(f"E11 done in {time.time()-t0:.0f}s\n{summ.to_string()}")
    return out


if __name__ == "__main__":
    import sys
    run(pilot="--pilot" in sys.argv)
