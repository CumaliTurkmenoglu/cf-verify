"""
E15 -- pre-season nitrogen advice against agronomic baselines, on measured yields.
Protocol fixed before any outcome was computed: results/E15_PROTOCOL.md.
Outputs: results/metrics/agronomic_<name>_<scheme>.csv, agronomic_summary.csv
"""
from __future__ import annotations
import math
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from .. import config as C, predictor as P, fielddata as FD
from .run_fieldcheck import LGB_PARAMS, fit_response

PRICES = {"maize": (0.158, 0.88), "wheat": (0.20, 1.00)}
ALPHAS = [0.5, 0.3, 0.2, 0.1]
B = 5000


def load(name):
    if name == "maize":
        df, _, info = FD.load_ransom("planting")
        df["dec"] = df.fit_unit
        df["year"] = df.Year.astype(int)
        ctx, wx, rot = list(FD.CORN_SITE), list(FD.CORN_WEATHER), "prev_soybean"
        h = pd.read_excel(FD.RANSOM_DIR / "3.SiteHistoryandManagement_SI.xlsx",
                          sheet_name="History_Management", na_values=["."]).set_index("Trial#")

        def rate(v):
            if pd.isna(v):
                return np.nan
            return float(np.mean([float(s) for s in str(v).split("-")]))
        df["farmer"] = df.group.map(h.FarmNR.map(rate))
        df["cluster"] = df.group
    else:
        df, _, info = FD.load_broadbalk()
        df["dec"] = df.unit
        df["year"] = df.group.astype(int)
        ctx = ["sow_days", "first_wheat", "wheat_run", "cultivar_code", "section_code"]
        wx, rot = list(FD.WEATHER), "first_wheat"
        df["farmer"] = np.nan
        df["cluster"] = df.year
    return df, ctx, wx, rot


def units_of(df, ctx, wx, rot, grid):
    """One row per decision unit, plus its measured response on the rate grid."""
    U, Y = [], []
    for d, g in df.groupby("dec", sort=False):
        f, kind = fit_response(g.n.values, g.y.values)
        r = g.iloc[0]
        U.append(dict(dec=d, year=int(r.year), cluster=r.cluster, rot=float(r[rot]), farmer=r.farmer,
                      **{k: float(r[k]) for k in ctx + wx}))
        Y.append(f(grid))
    return pd.DataFrame(U), np.array(Y)


def predict_curves(tr, te_units, feats, rates, grid):
    m = P.lgbm(**{**LGB_PARAMS, "n_jobs": 1}); m.fit(tr[feats + ["n"]].values, tr.y.values)
    R = len(rates)
    X = np.repeat(te_units[feats].values, R, axis=0)
    p = m.predict(np.column_stack([X, np.tile(rates, len(te_units))])).reshape(-1, R)
    return np.array([fit_response(rates, row)[0](grid) for row in p])


def best(curves, grid, pg, pn):
    return np.argmax(pg * curves - pn * grid, axis=1)


def fold(df, U, Y, tr_u, te_u, ctx, wx, rates, grid, prices, crop):
    """Advice for the units te_u from the units tr_u. Predictions do not depend on prices."""
    dec = df.dec.values
    trd = df[np.isin(dec, U.dec.values[tr_u])]
    cur = predict_curves(trd, U.iloc[te_u], ctx, rates, grid)
    hind = predict_curves(trd, U.iloc[te_u], ctx + wx, rates, grid)
    # inner predictions, for the calibration of the gain error
    groups = U.cluster.values[tr_u]
    inner = list(GroupKFold(min(8, len(np.unique(groups)))).split(tr_u, groups=groups))
    icur = np.zeros((len(tr_u), len(grid)))
    for a, b in inner:
        itr = df[np.isin(dec, U.dec.values[tr_u[a]])]
        icur[b] = predict_curves(itr, U.iloc[tr_u[b]], ctx, rates, grid)
    med = U[ctx].iloc[tr_u].median()
    XF, XT = U[ctx].iloc[tr_u].fillna(med).values, U[ctx].iloc[te_u].fillna(med).values
    out = []
    for lab, (pg, pn) in prices.items():
        prof = pg * Y - pn * grid
        jf = int(np.argmax(prof[tr_u].mean(0)))
        jr = np.full(len(te_u), jf)
        for v in np.unique(U.rot.values[te_u]):
            s = tr_u[U.rot.values[tr_u] == v]
            if len(s) >= 5:
                jr[U.rot.values[te_u] == v] = int(np.argmax(prof[s].mean(0)))
        jm, jh = best(cur, grid, pg, pn), best(hind, grid, pg, pn)
        rf = RandomForestRegressor(500, min_samples_leaf=3, random_state=C.SEED, n_jobs=1)
        rf.fit(XF, grid[np.argmax(prof[tr_u], axis=1)])
        je = np.rint(rf.predict(XT) - grid[0]).astype(int)
        # calibration: predicted minus realised profit gain of ML over the fixed rate
        s = np.zeros(len(tr_u)); ip = pg * icur - pn * grid
        for a, b in inner:
            f0 = int(np.argmax(prof[tr_u[a]].mean(0)))
            k = np.argmax(ip[b], axis=1); r = np.arange(len(b))
            s[b] = (ip[b][r, k] - ip[b][:, f0]) - (prof[tr_u[b]][r, k] - prof[tr_u[b]][:, f0])
        s = np.sort(s); n = len(s)
        pp = pg * cur - pn * grid; r = np.arange(len(te_u))
        gain = pp[r, jm] - pp[:, jf]
        J = {"fixed": np.full(len(te_u), jf), "fixed_rot": jr, "ml": jm, "rf_eonr": je, "ml_hindsight": jh}
        for al in ALPHAS:
            q = s[min(n, math.ceil((n + 1) * (1 - al))) - 1]
            J[f"ml_sel{round(100 * (1 - al))}"] = np.where(gain > q, jm, jf)
        if crop == "maize":
            t = U.iloc[te_u]
            yg = 0.0214 * t.expect_yield.values - 45.0 * (t.prev_soybean.values == 1)
            J["yield_goal"] = np.rint(np.clip(yg, grid[0], grid[-1]) - grid[0]).astype(int)
            fr = t.farmer.values
            J["farmer"] = np.where(np.isnan(fr), -1, np.rint(np.clip(np.nan_to_num(fr), 0, grid[-1]))).astype(int)
        pt = prof[te_u]; jo = np.argmax(pt, axis=1)
        for meth, j in J.items():
            ok = j >= 0
            out.append(pd.DataFrame(dict(
                price=lab, dec=U.dec.values[te_u][ok], year=U.year.values[te_u][ok],
                cluster=U.cluster.values[te_u][ok], method=meth, n=grid[j[ok]], n_opt=grid[jo[ok]],
                regret=(pt[r, jo] - pt[r, np.maximum(j, 0)])[ok], y=Y[te_u][r, np.maximum(j, 0)][ok],
                followed=(j != jf)[ok], pred_gain=gain[ok])))
    return pd.concat(out)


def run(name, scheme):
    df, ctx, wx, rot = load(name)
    rates = np.sort(df.n.unique()).astype(float)
    grid = np.arange(rates[0], rates[-1] + 1.0)
    U, Y = units_of(df, ctx, wx, rot, grid)
    pg, pn = PRICES[name]
    prices = {"base": (pg, pn), "N_half": (pg, pn / 2), "N_double": (pg, 2 * pn)}
    yr = U.year.values; idx = np.arange(len(U))
    if scheme == "year":
        folds = [(idx[yr != t], idx[yr == t]) for t in np.unique(yr)]
    elif scheme == "siteyear":
        folds = [(idx[idx != i], idx[idx == i]) for i in idx]
    else:                                                    # past years only
        folds = [(idx[yr < t], idx[yr == t]) for t in np.unique(yr) if t >= 2000]
    res = Parallel(n_jobs=12)(delayed(fold)(df, U, Y, a, b, ctx, wx, rates, grid, prices, name) for a, b in folds)
    out = pd.concat(res, ignore_index=True)
    out.insert(0, "scheme", scheme); out.insert(0, "data", name)
    out.to_csv(C.METRICS / f"agronomic_{name}_{scheme}.csv", index=False)
    return out


def boot(d, cl, rng):
    """Cluster bootstrap interval of a mean."""
    g = pd.DataFrame(dict(d=d, c=cl)).groupby("c").d.agg(["sum", "size"]).values
    k = rng.integers(0, len(g), (B, len(g)))
    return np.percentile(g[k, 0].sum(1) / g[k, 1].sum(1), [2.5, 97.5])


def summarise(out):
    rows = []
    for (data, scheme, price), o in out.groupby(["data", "scheme", "price"], sort=False):
        fx = o[o.method == "fixed"].set_index("dec")
        for m, g in o.groupby("method", sort=False):
            g = g.set_index("dec"); f = fx.loc[g.index]
            d = (g.regret - f.regret).values
            lo, hi = boot(d, g.cluster.values, np.random.default_rng(C.SEED))
            fol = g.followed.values
            rows.append(dict(data=data, scheme=scheme, price=price, method=m, units=len(g),
                             regret=g.regret.mean(), diff=d.mean(), lo=lo, hi=hi, n=g.n.mean(), n_opt=g.n_opt.mean(),
                             excess=np.maximum(g.n - g.n_opt, 0).mean(), within25=(g.regret <= 25).mean(),
                             followed=fol.mean(), paid=(d[fol] < 0).mean() if fol.any() else np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    from src.experiments import run_agronomic as _self
    jobs = [a.split(":") for a in sys.argv[1:]] or [("maize", "year"), ("maize", "siteyear"),
                                                    ("wheat", "year"), ("wheat", "past")]
    S = _self.summarise(pd.concat([_self.run(*j) for j in jobs], ignore_index=True))
    S.to_csv(C.METRICS / "agronomic_summary.csv", index=False)
    pd.set_option("display.width", 220)
    for k, s in S[S.price == "base"].groupby(["data", "scheme"], sort=False):
        print("\n==", k); print(s.drop(columns=["data", "scheme", "price"]).round(2).to_string(index=False))
    print("\n== N price sensitivity"); s = S[(S.price != "base") & S.method.isin(["fixed", "ml", "ml_sel80"])]
    print(s[["data", "scheme", "price", "method", "regret", "diff", "lo", "hi", "followed"]].round(2).to_string(index=False))
