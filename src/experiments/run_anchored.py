"""
E12 -- Anchored (abduction-based) counterfactual recourse, and calibration at scale.

The recourse of E2/E11 is *interventional*: it asks whether the surrogate's LEVEL
prediction f(c, m') reaches the target and ignores that the field's yield under
its actual management, y0, has been observed. A counterfactual in the strict
sense conditions on that factual outcome (abduction - action - prediction): with
an additive error, the yield the field WOULD have had under m' is

    y_cf(m') = y0 + f(c, m') - f(c, m0)            (anchored prediction)

i.e. the surrogate is asked only for the GAIN, and its error at the factual
point, e0 = f(c, m0) - y0, is carried over to the counterfactual point. Because
f_anchored = f - e0, anchored recourse towards y* is ordinary recourse towards
the shifted threshold y* + e0, so the generators are reused unchanged.

Safety margins (nominal reliability 1 - alpha), both from OTHER seasons only:
  level    : conformal quantile of the out-of-season LEVEL over-prediction
             (identical to E11, global calibration set);
  anchored : conformal quantile of the out-of-season GAIN over-prediction,
             (f(b) - f(a)) - (y_b - y_a), over pairs of fields (a, b) of the same
             site-season, a being query-like (same eligibility rule as the
             queries) and b any other field of that site-season.

Evaluated on an independent cohort of query instances (default 1000) so that the
achieved reliabilities have tight confidence intervals and can be broken down by
season and site. Results are appended in batches; an interrupted run resumes.

  python -m src.experiments.run_anchored            # full cohort
  python -m src.experiments.run_anchored --n 24     # quick check (separate file)
"""
from __future__ import annotations
import math, sys, time
import numpy as np, pandas as pd

from .. import config as C
from .. import predictor as P
from ..counterfactual import nsga as N, metrics as MET
from . import common as CM
from .run_calibrated import conformal_margin

N_COHORT = 1000
COHORT_SEED = C.SEED + 12
ALPHAS = C.CONFORMAL_ALPHAS            # [0.5, 0.3, 0.2, 0.1]
BATCH = 96


def cohort(df, n):
    """Query instances drawn by the same rule as the main queries, excluding the
    main queries themselves (an independent cohort)."""
    cand = CM.select_queries(df, 10**9, seed=COHORT_SEED)
    main = pd.read_csv(C.METRICS / "cf_queries.csv")
    key = lambda d: (d.site.astype(str) + "|" + d.year.astype(int).astype(str) + "|"
                     + d.sowing_doy.round(3).astype(str) + "|" + d.n_total.round(3).astype(str)
                     + "|" + d.irrig_total.round(3).astype(str))
    cand = cand[~key(cand).isin(set(key(main)))].reset_index(drop=True)
    q = cand.iloc[:min(n, len(cand))].copy().reset_index(drop=True)
    q["inst"] = np.arange(len(q))
    return q


def gain_scores(df, oof):
    """Out-of-season GAIN over-predictions for pairs (a, b) of the same
    site-season: a query-like, b any other field. Returns (year, score) arrays."""
    d = df[["site", "year", "yield_kgha"]].copy()
    d["pred"] = oof.oof_pred.values
    years, scores = [], []
    for (_, y), g in d.groupby(["site", "year"], sort=False):
        obs = g.yield_kgha.values; pr = g.pred.values
        q75 = np.quantile(obs, C.CF_TARGET_QUANTILE); med = np.median(obs)
        a = np.where((obs < med) & (q75 - obs > 300))[0]
        if len(a) == 0:
            continue
        ge = (pr[None, :] - pr[a, None]) - (obs[None, :] - obs[a, None])   # (n_a, n_b)
        mask = np.ones_like(ge, bool); mask[np.arange(len(a)), a] = False   # b != a
        s = ge[mask]
        scores.append(s); years.append(np.full(len(s), int(y)))
    return np.concatenate(years), np.concatenate(scores)


def gain_margins(gy, gs, years, alphas):
    """{year: {alpha: margin}} with the finite-sample conformal rank, the query
    year's own pairs excluded."""
    out = {}
    for y in years:
        s = np.sort(gs[gy != y]); n = len(s)
        out[int(y)] = {a: float(s[min(n, math.ceil((n + 1) * (1.0 - a))) - 1]) for a in alphas}
    return out


def _process(i, qrow, feat_names, model, plaus, specs, pop, ngen, seed):
    CM.silence_worker()
    model = P.single_thread(model)
    q = pd.Series(qrow); year = int(q.year)
    m0 = q[C.LEVER_NAMES].values.astype(float)
    pred = N.Predictor(model, feat_names, q[feat_names].values.astype(float))
    y0_pred = float(pred.predict(m0[None, :])[0]); y0_sim = float(q.yield_kgha)
    y_target = float(q.y_target)
    e0 = y0_pred - y0_sim                       # factual over-prediction (observable)
    out, cache = [], {}
    for mode, alpha, margin in specs:
        y_opt = y_target + margin + (e0 if mode == "anchored" else 0.0)
        res = N.generate(pred, m0, y_opt, plaus, method="nsga2", objective_set="ours",
                         use_plaus=True, pop=pop, ngen=ngen, seed=seed)
        cf = N.select_cf(pred, res, m0, y_opt)
        d = MET.cf_descriptors(pred, m0, cf, y0_pred, y_target)
        key = (int(round(cf[0])), round(float(cf[1]), 6), round(float(cf[2]), 6))
        if key not in cache:
            cache[key] = CM.wofost(q.site, year, cf)
        sy = cache[key]
        v, v_tol = CM.validity(sy, y_target)
        out.append(dict(
            inst=i, site=q.site, year=year, mode=mode,
            reliability=(np.nan if alpha is None else 1 - alpha), margin=margin, e0=e0,
            y_target=y_target, y_opt=y_opt, y0_sim=y0_sim, y0_pred=y0_pred,
            pred_yield=d["pred_yield"], sim_yield=sy, pred_gain=d["pred_gain"],
            sim_gain=sy - y0_sim, reached_opt=float(d["pred_yield"] >= y_opt),
            valid_sim=v, valid_sim_tol=v_tol,
            verification_gap=d["pred_gain"] - (sy - y0_sim),
            proximity=d["proximity"], cost=d["cost"], n_surplus=d["n_surplus"],
            d_sowing=d["d_sowing"], d_n=d["d_n"], d_irr=d["d_irr"]))
    return out


def run(n=N_COHORT, out_name="cf_anchored.csv", n_jobs=-1):
    df = CM.master(False)
    oof = pd.read_csv(C.METRICS / "predictor_oof.csv")
    assert np.allclose(oof.observed.values, df.yield_kgha.values), "oof not aligned with master"
    q = cohort(df, n)
    models, plaus = CM.setup(df, q, n_jobs=4)
    gy, gs = gain_scores(df, oof)
    gm = gain_margins(gy, gs, sorted(q.year.unique()), ALPHAS)
    seed = C.OPT_SEEDS[0]
    path = C.METRICS / out_name
    done = set(pd.read_csv(path).inst.unique()) if path.exists() else set()
    todo = q[~q.inst.isin(done)]
    print(f"E12 anchored recourse: cohort={len(q)} (done {len(done)}, to do {len(todo)}); "
          f"gain-calibration pairs={len(gs)}; reliabilities={[1 - a for a in ALPHAS]}", flush=True)

    def specs_for(r):
        y = int(r.year)
        s = [("level", None, 0.0), ("anchored", None, 0.0)]
        s += [("level", a, conformal_margin(oof, y, r.site, a, "global")) for a in ALPHAS]
        s += [("anchored", a, gm[y][a]) for a in ALPHAS]
        return s

    from joblib import Parallel, delayed
    t0 = time.time()
    rows = list(todo.iterrows())
    for b0 in range(0, len(rows), BATCH):
        chunk = rows[b0:b0 + BATCH]
        res = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_process)(int(r.inst), r.to_dict(), P.FEATURES, models[int(r.year)],
                              plaus[int(r.year)], specs_for(r), C.POP_SIZE, C.N_GEN, seed)
            for _, r in chunk)
        part = pd.DataFrame([x for b in res for x in b])
        part.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"  {min(b0 + BATCH, len(rows))}/{len(rows)} instances, {time.time()-t0:.0f}s", flush=True)

    out = pd.read_csv(path)
    out["rel"] = out.reliability.fillna(0.0)
    summ = out.groupby(["mode", "rel"]).agg(
        n=("valid_sim", "size"), margin=("margin", "mean"), achieved=("valid_sim", "mean"),
        dN=("d_n", "mean"), cost=("cost", "mean"), reached=("reached_opt", "mean")).round(3)
    print(f"E12 done in {time.time()-t0:.0f}s\n{summ.to_string()}")
    return out


if __name__ == "__main__":
    # Call through the imported module so that the worker function is pickled by
    # reference (as when run_all drives the stage), not by value from __main__.
    from src.experiments import run_anchored as _self
    a = sys.argv[1:]
    if "--n" in a:
        k = int(a[a.index("--n") + 1])
        _self.run(n=k, out_name=f"cf_anchored_check{k}.csv")
    else:
        _self.run()
