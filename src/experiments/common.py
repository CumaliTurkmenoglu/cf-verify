"""
Shared plumbing for every recourse experiment, so all of them use exactly the
same data, query instances, out-of-sample surrogates, plausibility models,
optimiser seeds and WOFOST verification.
"""
from __future__ import annotations
import numpy as np, pandas as pd

from .. import config as C
from .. import predictor as P
from .. import simulate as S
from ..counterfactual import nsga as N

SITE_LOOKUP = {s[0]: s for s in C.SITES}


def master(pilot=False):
    return pd.read_csv(C.DATA_PROC / ("master_pilot.csv" if pilot else "master.csv"))


def master_any():
    """The full dataset if it exists, else the pilot one (reporting stages)."""
    full = C.DATA_PROC / "master.csv"
    return pd.read_csv(full if full.exists() else C.DATA_PROC / "master_pilot.csv")


def select_queries(df, n, seed=C.SEED):
    """Low-yielding field-seasons (below their site-season median) that need a
    meaningful (> 300 kg/ha) gain to reach the context-conditional target, the
    75th-percentile yield of the management samples simulated for that exact
    site-season."""
    g = df.groupby(["site", "year"])["yield_kgha"]
    q75 = g.transform(lambda s: s.quantile(C.CF_TARGET_QUANTILE))
    med = g.transform("median")
    cand = df[(df.yield_kgha < med)].copy()
    cand["y_target"] = q75[cand.index]
    cand = cand[cand.y_target - cand.yield_kgha > 300]
    return cand.sample(min(n, len(cand)), random_state=seed).reset_index(drop=True)


def queries():
    q = pd.read_csv(C.METRICS / "cf_queries.csv")
    q["inst"] = np.arange(len(q))
    return q


def plausibility_models(df, years):
    """{year: Plausibility} fitted on the management of the seasons the year's
    surrogate was trained on (all seasons except y under PREDICTOR_MODE='loyo')."""
    out = {}
    for y in sorted({int(v) for v in years}):
        d = df[df.year != y] if C.PREDICTOR_MODE == "loyo" else df
        out[y] = N.Plausibility(d[C.LEVER_NAMES].values)
    return out


def setup(df, q, kind="LightGBM", n_jobs=1):
    """Models + plausibility per query year (trained once, cached on disk)."""
    years = q.year.unique()
    return P.recourse_models(df, years, kind=kind, n_jobs=n_jobs), plausibility_models(df, years)


def wofost(site_name, year, cf):
    r = S.simulate_yield(SITE_LOOKUP[site_name], int(year),
                         dict(sowing_doy=int(round(cf[0])), n_total=float(cf[1]),
                              irrig_total=float(cf[2])))
    return float(r["yield_kgha"])


def validity(sim_yield, y_target):
    """Binary validity and the secondary within-tolerance validity."""
    return (float(sim_yield >= y_target),
            float(sim_yield >= (1.0 - C.VALID_TOLERANCE) * y_target))


def silence_worker():
    """Call at the top of every parallel worker."""
    import logging, warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("pcse").setLevel(logging.ERROR)
