"""
E7 -- Predictor-robustness check: does the verification-gap finding hold no
matter which ML model guides recourse? We swap the predictor (LightGBM, XGBoost,
MLP) and re-run recourse + WOFOST verification for the key methods on the same
query instances. Every predictor is out-of-sample for the query season, exactly
like the main experiment; the WOFOST oracle is predictor-independent.
"""
from __future__ import annotations
import time
import pandas as pd

from .. import config as C
from .. import predictor as P
from ..counterfactual import nsga as N, metrics as MET
from . import common as CM

METHODS = {
    "CF-Verify-NSGA2": ("nsga2", "ours", True),
    "MOC":             ("nsga2", "moc", False),
    "Wachter":         ("wachter", "wachter", False),
    "Random":          ("random", "ours", False),
}
PREDICTORS = ["LightGBM", "XGBoost", "MLP"]


def _worker(qrow, feat, model, plaus, pop, ngen, seed):
    CM.silence_worker()
    model = P.single_thread(model)
    q = pd.Series(qrow); year = int(q.year)
    m0 = q[C.LEVER_NAMES].values.astype(float)
    pred = N.Predictor(model, feat, q[feat].values.astype(float))
    y0p = float(pred.predict(m0[None, :])[0]); y0s = float(q.yield_kgha); yt = float(q.y_target)
    out = []
    for lab, (meth, oset, up) in METHODS.items():
        res = N.generate(pred, m0, yt, plaus, method=meth, objective_set=oset,
                         use_plaus=up, pop=pop, ngen=ngen, seed=seed)
        cf = N.select_cf(pred, res, m0, yt); d = MET.cf_descriptors(pred, m0, cf, y0p, yt)
        sy = CM.wofost(q.site, year, cf)
        v, v_tol = CM.validity(sy, yt)
        out.append(dict(inst=int(q.inst), method=lab, valid_model=d["valid_model"],
                        valid_sim=v, valid_sim_tol=v_tol,
                        verification_gap=d["pred_gain"] - (sy - y0s),
                        proximity=d["proximity"], cost=d["cost"]))
    return out


def run(pilot=False):
    from joblib import Parallel, delayed
    df = CM.master(pilot)
    q = CM.queries()
    pop = 24 if pilot else C.POP_SIZE
    ngen = 20 if pilot else C.N_GEN
    seed = C.OPT_SEEDS[0]
    _, plaus = CM.setup(df, q)
    rows = []
    for kind in PREDICTORS:
        t = time.time()
        models = P.recourse_models(df, q.year.unique(), kind=kind, n_jobs=1 if pilot else 6)
        res = Parallel(n_jobs=1 if pilot else -1, backend="loky", verbose=0)(
            delayed(_worker)(r.to_dict(), P.FEATURES, models[int(r.year)], plaus[int(r.year)],
                             pop, ngen, seed)
            for _, r in q.iterrows())
        for sub in res:
            for r in sub:
                r["predictor"] = kind; rows.append(r)
        print(f"  {kind}: done in {time.time()-t:.0f}s", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(C.METRICS / "predictor_robustness.csv", index=False)
    g = out.groupby(["predictor", "method"]).agg(
        valmod=("valid_model", "mean"), valsim=("valid_sim", "mean"),
        vergap=("verification_gap", "mean")).round(3)
    print(g.to_string())
    return out


if __name__ == "__main__":
    import sys
    run(pilot="--pilot" in sys.argv)
