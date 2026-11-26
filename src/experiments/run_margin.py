"""
E9 -- Safety-margin sensitivity.

Minimal-change recourse lands on the yield-target boundary, so small model errors
flip it below target in the binary validity@sim metric. CF-Verify-NSGA2 is re-run
on the SAME instances, surrogates, plausibility models and seed, but optimised
towards an inflated target  y_target * (1 + delta).  Validity is still judged
against the ORIGINAL target, so delta is purely a safety buffer.
delta = 0 reproduces the CF-Verify-NSGA2 rows of cf_records.csv (checked).
"""
from __future__ import annotations
import time
import numpy as np, pandas as pd

from .. import config as C
from .. import predictor as P
from ..counterfactual import nsga as N, metrics as MET
from . import common as CM


def _process(i, qrow, feat_names, model, plaus, deltas, pop, ngen, seed):
    CM.silence_worker()
    model = P.single_thread(model)
    q = pd.Series(qrow); year = int(q.year)
    m0 = q[C.LEVER_NAMES].values.astype(float)
    pred = N.Predictor(model, feat_names, q[feat_names].values.astype(float))
    y0_pred = float(pred.predict(m0[None, :])[0]); y0_sim = float(q.yield_kgha)
    y_target = float(q.y_target)
    out = []
    for delta in deltas:
        y_opt = y_target * (1.0 + delta)
        res = N.generate(pred, m0, y_opt, plaus, method="nsga2", objective_set="ours",
                         use_plaus=True, pop=pop, ngen=ngen, seed=seed)
        cf = N.select_cf(pred, res, m0, y_opt)
        d = MET.cf_descriptors(pred, m0, cf, y0_pred, y_target)
        sy = CM.wofost(q.site, year, cf)
        v, v_tol = CM.validity(sy, y_target)
        out.append(dict(
            inst=i, site=q.site, year=year, delta=delta, y_target=y_target, y_opt=y_opt,
            y0_sim=y0_sim, pred_yield=d["pred_yield"], sim_yield=sy,
            pred_gain=d["pred_gain"], sim_gain=sy - y0_sim,
            valid_model_opt=float(d["pred_yield"] >= y_opt),
            valid_sim=v, valid_sim_tol=v_tol,
            verification_gap=d["pred_gain"] - (sy - y0_sim),
            proximity=d["proximity"], sparsity=d["sparsity"], cost=d["cost"],
            n_surplus=d["n_surplus"], d_sowing=d["d_sowing"], d_n=d["d_n"],
            d_irr=d["d_irr"]))
    return out


def run(pilot=False):
    df = CM.master(pilot)
    q = CM.queries()
    models, plaus = CM.setup(df, q)
    deltas = C.MARGIN_DELTAS
    pop = 24 if pilot else C.POP_SIZE
    ngen = 20 if pilot else C.N_GEN
    seed = C.OPT_SEEDS[0]
    print(f"E9 margin: instances={len(q)} deltas={deltas}", flush=True)
    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=1 if pilot else -1, backend="loky", verbose=5)(
        delayed(_process)(int(r.inst), r.to_dict(), P.FEATURES, models[int(r.year)],
                          plaus[int(r.year)], deltas, pop, ngen, seed)
        for _, r in q.iterrows())
    out = pd.DataFrame([x for b in res for x in b])
    out.to_csv(C.METRICS / "cf_margin.csv", index=False)
    # consistency check against the main experiment
    rec = pd.read_csv(C.METRICS / "cf_records.csv")
    a = out[out.delta == 0].set_index("inst").sim_yield.sort_index()
    b = rec[rec.method == "CF-Verify-NSGA2"].set_index("inst").sim_yield.sort_index()
    ok = len(a) == len(b) and np.allclose(a.values, b.values)
    print(f"E9 done in {time.time()-t0:.0f}s; delta=0 reproduces main NSGA2: {ok}")
    if not ok:
        raise RuntimeError("E9 delta=0 does not reproduce cf_records -- nondeterminism")
    return out


if __name__ == "__main__":
    import sys
    run(pilot="--pilot" in sys.argv)
