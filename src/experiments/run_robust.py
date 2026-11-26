"""
E5 -- Robust recourse under climate uncertainty.

NOMINAL recourse is optimised for the query season's realised weather (it
"knows" the season: an ex-post / hindsight recommendation). ROBUST recourse is
what a grower can compute BEFORE the season: it optimises an ensemble objective
(mean or CVaR of the yield shortfall) over the site's OTHER seasons only -- the
query season is held out, and the surrogate never saw it either (loyo).

All recommendations are verified in WOFOST in every season of the site:
  heldout_valid    : target met in the held-out query season (out-of-sample)
  robust_validity  : fraction of ALL seasons meeting the target
  other_validity   : fraction of the non-query seasons meeting the target
"""
from __future__ import annotations
import time
import numpy as np, pandas as pd

from .. import config as C
from .. import predictor as P
from ..counterfactual import nsga as N, objectives as O
from . import common as CM

CTX = P.CONTEXT_FEATURES


class RobustPredictor:
    """Holds several context rows (one per season) for one site."""
    def __init__(self, model, feature_names, context_rows):
        self.model = model
        self.fn = list(feature_names)
        self.lever_pos = [self.fn.index(k) for k in C.LEVER_NAMES]
        self.bases = np.asarray(context_rows, float)  # (n_ctx, n_feat)

    def predict_matrix(self, M):
        M = np.atleast_2d(M).copy()
        M[:, O._IDX["sowing_doy"]] = np.round(M[:, O._IDX["sowing_doy"]])
        n, k = len(M), len(self.bases)
        X = np.repeat(self.bases, n, axis=0)                    # (k*n, n_feat)
        for j, pos in enumerate(self.lever_pos):
            X[:, pos] = np.tile(M[:, j], k)
        return self.model.predict(X).reshape(k, n)              # (n_ctx, n_M)


def _robust_problem(rp, m0, y_target, plaus, mode, alpha):
    from pymoo.core.problem import Problem

    class RP(Problem):
        def __init__(self):
            super().__init__(n_var=3, n_obj=5, n_ieq_constr=1,
                             xl=O._LO.copy(), xu=O._HI.copy())

        def _evaluate(self, X, out, *a, **k):
            Y = rp.predict_matrix(X)                    # (n_ctx, n_M)
            short = np.maximum(0.0, y_target - Y)        # per season
            if mode == "cvar":
                ks = max(1, int(np.ceil(alpha * Y.shape[0])))
                f1 = np.sort(short, axis=0)[-ks:].mean(axis=0)   # worst seasons
            else:
                f1 = short.mean(axis=0)
            ymean = Y.mean(axis=0)
            out["F"] = np.column_stack([f1, O.f_sparsity(X, m0), O.f_proximity(X, m0),
                                        O.f_cost(X, m0), O.f_nsurplus(X, ymean)])
            out["G"] = plaus.violation(X).reshape(-1, 1)
    return RP()


def _gen_robust(rp, m0, y_target, plaus, mode, pop, ngen, seed):
    from pymoo.optimize import minimize
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.sampling.lhs import LHS
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    prob = _robust_problem(rp, m0, y_target, plaus, mode, C.ROBUST_CVAR_ALPHA)
    algo = NSGA2(pop_size=pop, sampling=LHS(), crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20))
    res = minimize(prob, algo, ("n_gen", ngen), seed=seed, verbose=False)
    X = np.atleast_2d(res.X) if res.X is not None else m0[None, :].copy()
    # select: among ensemble-mean-valid, smallest proximity
    Y = rp.predict_matrix(X).mean(axis=0)
    valid = Y >= y_target
    if valid.any():
        cand = np.where(valid)[0]
        return X[cand][np.argmin(O.f_proximity(X[cand], m0))]
    return X[np.argmin(np.abs(Y - y_target))]


def _worker(qrow, model, plaus, site_ctx, site_years, pop, ngen, seed):
    CM.silence_worker()
    model = P.single_thread(model)
    q = pd.Series(qrow); sname = q.site; qyear = int(q.year)
    m0 = q[C.LEVER_NAMES].values.astype(float); y_target = float(q.y_target)

    # nominal (hindsight): the query season's own context
    pred = N.Predictor(model, P.FEATURES, q[P.FEATURES].values.astype(float))
    res = N.generate(pred, m0, y_target, plaus, method="nsga2", objective_set="ours",
                     use_plaus=True, pop=pop, ngen=ngen, seed=seed)
    cf_nom = N.select_cf(pred, res, m0, y_target)

    # robust (ex-ante): ensemble of the site's OTHER seasons
    keep = [k for k, y in enumerate(site_years) if y != qyear]
    rp = RobustPredictor(model, P.FEATURES, site_ctx[keep])
    cf_mean = _gen_robust(rp, m0, y_target, plaus, "mean", pop, ngen, seed)
    cf_cvar = _gen_robust(rp, m0, y_target, plaus, "cvar", pop, ngen, seed)

    rows = []
    for label, cf in [("Nominal", cf_nom), ("Robust-mean", cf_mean), ("Robust-CVaR", cf_cvar)]:
        sims = np.array([CM.wofost(sname, yr, cf) for yr in site_years])
        is_q = np.array([yr == qyear for yr in site_years])
        k = max(1, int(C.ROBUST_CVAR_ALPHA * len(sims)))
        rows.append(dict(inst=int(q.inst), site=sname, year=qyear, method=label,
                         heldout_valid=float(sims[is_q][0] >= y_target),
                         heldout_yield=float(sims[is_q][0]),
                         robust_validity=float((sims >= y_target).mean()),
                         other_validity=float((sims[~is_q] >= y_target).mean()),
                         mean_yield=float(sims.mean()), worst_yield=float(np.nanmin(sims)),
                         cvar_yield=float(np.sort(sims)[:k].mean()),
                         sow=float(cf[0]), n=float(cf[1]), irr=float(cf[2]),
                         d_n=float(cf[1] - m0[1]),
                         proximity=float(O.f_proximity(cf[None, :], m0)[0]),
                         cost=float(O.f_cost(cf[None, :], m0)[0])))
    return rows


def run(pilot=False):
    df = CM.master(pilot)
    # full-width feature rows per (site, year): context filled, lever columns 0
    # placeholders (RobustPredictor overwrites them)
    ctx_by_site, yrs_by_site = {}, {}
    for s, g in df.groupby("site"):
        t = g.groupby("year")[CTX].first()
        ctx_by_site[s] = np.hstack([t.values, np.zeros((len(t), len(C.LEVER_NAMES)))])
        yrs_by_site[s] = [int(y) for y in t.index]

    q = CM.queries()
    nsub = 6 if pilot else C.ROBUST_SUBSET
    q = q.sample(min(nsub, len(q)), random_state=C.SEED).reset_index(drop=True)
    models, plaus = CM.setup(df, q)
    pop = 24 if pilot else C.POP_SIZE
    ngen = 20 if pilot else C.N_GEN
    seed = C.OPT_SEEDS[0]
    print(f"E5 robust: {len(q)} instances", flush=True)
    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=1 if pilot else -1, backend="loky", verbose=5)(
        delayed(_worker)(r.to_dict(), models[int(r.year)], plaus[int(r.year)],
                         ctx_by_site[r.site], yrs_by_site[r.site], pop, ngen, seed)
        for _, r in q.iterrows())
    out = pd.DataFrame([x for b in res for x in b])
    out.to_csv(C.METRICS / "robust_records.csv", index=False)
    print(f"E5 done in {time.time()-t0:.0f}s:",
          out.groupby("method")[["heldout_valid", "robust_validity", "worst_yield", "cost"]].mean().round(3).to_dict())
    return out


if __name__ == "__main__":
    import sys
    run(pilot="--pilot" in sys.argv)
