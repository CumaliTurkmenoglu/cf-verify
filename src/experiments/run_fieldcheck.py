"""
E14 -- Check of the recourse findings against MEASURED yields.

In a multi-rate nitrogen experiment the same field-season is observed under
several nitrogen rates, so the yield that a nitrogen recommendation would have
produced can be read from the measured response instead of being simulated.
The protocol mirrors the simulated benchmark as closely as the data allow:

  data      : "broadbalk"  -- Broadbalk winter wheat (Rothamsted), 7 rates, one
                              unreplicated strip per rate, blocks = seasons
              "ransom"     -- PRNT maize trials (US Midwest), 8 rates applied at
                              planting, 4 replicate blocks, blocks = site-years
              "ransom_split" -- the same trials, split application (sensitivity)
  predictor : LightGBM, trained WITHOUT the block (season or site-year) it
              advises on; its response between the experiment's rates is the
              linear interpolation of its predictions at those rates
  referee   : the measured response. Plot yields are noisy, so, as is standard
              for nitrogen-rate trials, a quadratic-plateau response function is
              fitted to the measured yields (per field-season on Broadbalk; per
              site-year, over the replicates, in the maize trials) and the yield
              at any rate is read from it ("fitted" referee). The raw piecewise-
              linear interpolation of the plot yields is kept as a sensitivity
              analysis where a field-season has no replicates ("raw" referee,
              benchmark target only).
  targets   : "q75"  -- the rule of the simulated benchmark: 75th percentile of
                        the referee's yields at the experiment's rates; queries
                        are plots below the median and > 300 kg/ha below it
              "rNN"  -- the yield the field-season reached at NN kg N/ha (the
                        third, fourth and fifth rate of the experiment); queries
                        are plots > 300 kg/ha below.
              The four targets differ in their SLACK, the distance between the
              target and the highest yield the field-season can reach.
  recourse  : the smallest change of the nitrogen rate that the predictor rates
              as sufficient (one lever, so the search is exact: 1 kg/ha grid)
              -- level-based, or anchored on the plot's MEASURED yield
  margin    : conformal quantile of the out-of-season level errors (level-based)
              or of the out-of-season gain errors between plots of a field-season
              (anchored), both against measured yields; the query's own season is
              excluded
  certified : a recommendation is certified when the predictor rates the raised
              threshold as reachable within the range of rates; otherwise no
              recommendation with that reliability exists for the field

Outputs: results/metrics/field_<name>.csv, field_<name>_fit.json
"""
from __future__ import annotations
import json, math, warnings
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

from .. import config as C
from .. import predictor as P
from .. import fielddata as FD

ALPHAS = C.CONFORMAL_ALPHAS
MIN_GAP = 300.0
TOL = 1e-6
DEC_GRID = np.arange(0.0, 6001.0, 50.0)      # margins tried by the decision-level calibration (kg/ha)
DEC_MIN_CERT = 30                            # certified recommendations needed to accept a margin
LGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=8,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8)   # fixed a priori, same for all data sets
LOADERS = {"broadbalk": FD.load_broadbalk,
           "ransom": lambda: FD.load_ransom("planting"),
           "ransom_split": lambda: FD.load_ransom("split")}


def oof_predictions(df, feats):
    """Every row is predicted by a model that did not see its block."""
    X = df[feats].values; y = df.y.values; g = df.group.values
    oof = np.zeros(len(df))
    for blk in np.unique(g):
        tr = g != blk
        m = P.lgbm(**LGB_PARAMS); m.fit(X[tr], y[tr])
        oof[~tr] = m.predict(X[~tr])
    return oof


def _qp(x, a, b, c):
    """Quadratic-plateau response: a + b x + c x^2 up to the vertex, flat beyond."""
    xs = -b / (2.0 * c)
    xx = np.minimum(x, xs)
    return a + b * xx + c * xx ** 2


def fit_response(n, y):
    """Quadratic-plateau fit of one field-season; returns (callable, kind). Falls
    back to a monotone (isotonic) interpolation if the fit does not converge."""
    n = np.asarray(n, float); y = np.asarray(y, float)
    try:
        c2, c1, c0 = np.polyfit(n, y, 2)
        p0 = [c0, max(c1, 1.0), min(c2, -1e-3)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(_qp, n, y, p0=p0, bounds=([-np.inf, 0.0, -np.inf], [np.inf, np.inf, -1e-7]),
                             maxfev=20000)
        return (lambda x, p=p: _qp(np.asarray(x, float), *p)), "qp"
    except Exception:
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(increasing=True).fit(n, y)
        yy = iso.predict(n)
        return (lambda x: np.interp(np.asarray(x, float), n, yy)), "isotonic"


def _q(sorted_scores, alpha):
    k = len(sorted_scores)
    return float(sorted_scores[min(k, math.ceil((k + 1) * (1.0 - alpha))) - 1])


def _target_and_queries(rule, f, rates, yr):
    if rule == "q75":
        t = float(np.quantile(yr, C.CF_TARGET_QUANTILE))
        q = np.where((yr < np.median(yr)) & (t - yr > MIN_GAP))[0]
    else:
        t = float(f(float(rule[1:])))
        q = np.where(t - yr > MIN_GAP)[0]
    return t, q


def decision_calibration(dec, blocks):
    """Decision-level calibration (exploratory). The conformal margins above are calibrated
    on PREDICTION errors. Here the margin is chosen from the measured outcome of the ADVICE in
    the other blocks: the smallest margin on DEC_GRID at which at least 1-alpha of the certified
    recommendations of the other seasons (site-years) met the target, with at least DEC_MIN_CERT
    certified recommendations; if no margin qualifies, no advice is given for the block.
    Returns one row per (target, mode, reliability, block)."""
    rule = np.array([d[0] for d in dec]); mode = np.array([d[1] for d in dec])
    grp = np.array([d[2] for d in dec])
    CE = np.array([d[3] for d in dec]); VA = np.array([d[4] for d in dec]) & CE
    rows = []
    for r in pd.unique(rule):
        for m in ("level", "anchored"):
            sel = (rule == r) & (mode == m)
            for a in ALPHAS:
                for b in blocks:
                    te = sel & (grp == b)
                    if not te.any():
                        continue
                    cal = sel & (grp != b)
                    c = CE[cal].sum(0); rel = VA[cal].sum(0) / np.maximum(c, 1)
                    ok = (rel >= 1.0 - a) & (c >= DEC_MIN_CERT)
                    if ok.any():
                        k = int(np.argmax(ok))
                        rows.append(dict(target_rule=r, mode=m, reliability=1 - a, group=b, margin=DEC_GRID[k],
                                         n=int(te.sum()), n_certified=int(CE[te][:, k].sum()),
                                         n_valid=int(VA[te][:, k].sum())))
                    else:
                        rows.append(dict(target_rule=r, mode=m, reliability=1 - a, group=b, margin=np.nan,
                                         n=int(te.sum()), n_certified=0, n_valid=0))
    return pd.DataFrame(rows)


def run(name="broadbalk"):
    df, feats, info = LOADERS[name]()
    df = df.copy()
    df["pred"] = oof_predictions(df, feats)
    df["err"] = df.pred - df.y
    r2 = float(r2_score(df.y, df.pred)); rmse = float(np.sqrt((df.err ** 2).mean()))
    off = df.groupby("unit").err.transform("mean")
    units = {u: g.sort_values("n") for u, g in df.groupby("unit", sort=False)}
    blocks = np.unique(df.group.values)
    lev_m = {b: {a: _q(np.sort(df.err.values[df.group.values != b]), a) for a in ALPHAS} for b in blocks}

    # measured response: one quadratic-plateau fit per fit_unit (the field-season itself, or
    # the site-year when a field-season is one replicate block of a site-year)
    fits, kinds, resid = {}, [], []
    for fu, g in df.groupby("fit_unit", sort=False):
        f, kind = fit_response(g.n.values, g.y.values)
        fits[fu] = f; kinds.append(kind); resid.extend(list(g.y.values - f(g.n.values.astype(float))))
    fitted = {u: fits[g.fit_unit.iloc[0]] for u, g in units.items()}
    replicated = bool(df.fit_unit.nunique() < df.unit.nunique())

    rows, dec = [], []
    for referee, rules in (("fitted", info["targets"]), ("raw", [] if replicated else ["q75"])):
        for rule in rules:
            ref = {}
            for u, g in units.items():
                rates, yo = g.n.values.astype(float), g.y.values
                f = fitted[u] if referee == "fitted" else (
                    lambda x, r=rates, v=yo: np.interp(np.asarray(x, float), r, v))
                t, q = _target_and_queries(rule, f, rates, f(rates))
                ref[u] = (f, t, q)
            # out-of-season gain errors (against measured yields) between a query plot and
            # every other plot of its field-season
            gy, gs = [], []
            for u, g in units.items():
                a = ref[u][2]
                if len(a) == 0:
                    continue
                yo, yp = g.y.values, g.pred.values
                ge = (yp[None, :] - yp[a, None]) - (yo[None, :] - yo[a, None])
                mask = np.ones_like(ge, bool); mask[np.arange(len(a)), a] = False
                gs.append(ge[mask]); gy.append(np.full(mask.sum(), g.group.iloc[0]))
            gy, gs = np.concatenate(gy), np.concatenate(gs)
            gain_m = {b: {a: _q(np.sort(gs[gy != b]), a) for a in ALPHAS} for b in blocks}

            for u, g in units.items():
                rates, yo, yp = g.n.values.astype(float), g.y.values, g.pred.values
                blk = g.group.iloc[0]
                f, target, idx = ref[u]
                grid = np.arange(rates.min(), rates.max() + 1.0)
                pc = np.interp(grid, rates, yp)             # predicted response
                fc = f(grid)                                # referee response
                slack = float(fc.max() - target)
                for i in idx:
                    n0, y0, p0 = rates[i], yo[i], yp[i]
                    e0 = p0 - y0                            # factual over-prediction (observable)
                    for mode in ("level", "anchored"):
                        curve = pc if mode == "level" else pc - e0
                        if referee == "fitted":             # outcome of the advice for every margin
                            cert = np.zeros(len(DEC_GRID), bool); val = np.zeros(len(DEC_GRID), bool)
                            for k, lam in enumerate(DEC_GRID):
                                okk = np.where(curve >= target + lam - TOL)[0]
                                if len(okk):
                                    jj = okk[np.argmin(np.abs(grid[okk] - n0))]
                                    cert[k] = True; val[k] = fc[jj] >= target - TOL
                            dec.append((rule, mode, blk, cert, val))
                        for alpha in [None] + ALPHAS:
                            margin = 0.0 if alpha is None else (lev_m if mode == "level" else gain_m)[blk][alpha]
                            ok = curve >= target + margin - TOL
                            if ok.any():
                                k = np.where(ok)[0]; j = k[np.argmin(np.abs(grid[k] - n0))]
                            else:
                                j = int(np.argmax(curve))
                            rows.append(dict(
                                referee=referee, target_rule=rule, unit=u, group=blk, mode=mode,
                                reliability=(np.nan if alpha is None else 1 - alpha), margin=margin,
                                n0=n0, y0=y0, y0_pred=p0, e0=e0, target=target, slack=slack,
                                n_rec=grid[j], d_n=grid[j] - n0, pred_yield=float(curve[j]),
                                field_yield=float(fc[j]), certified=float(ok.any()),
                                valid_field=float(fc[j] >= target - TOL),
                                valid_field_tol=float(fc[j] >= (1 - C.VALID_TOLERANCE) * target)))
    out = pd.DataFrame(rows)
    out.to_csv(C.METRICS / f"field_{name}.csv", index=False)
    dc = decision_calibration(dec, blocks)
    dc.to_csv(C.METRICS / f"field_{name}_deccal.csv", index=False)

    # how much of the yield variance is explained WITHIN field-seasons (the nitrogen response)
    # and BETWEEN them (the level of the field-season)
    um = df.groupby("unit")[["y", "pred"]].transform("mean")
    r2_between = float(r2_score(um.y, um.pred))
    r2_within = float(r2_score(df.y - um.y, df.pred - um.pred))
    S = dict(info=info, r2=r2, rmse=rmse, err_sd=float(df.err.std()),
             r2_between=r2_between, r2_within=r2_within, y_mean=float(df.y.mean()), y_sd=float(df.y.std()),
             err_offset_share=float(off.var() / df.err.var()), replicated=replicated,
             fit_kinds={k: kinds.count(k) for k in set(kinds)}, fit_resid_sd=float(np.std(resid)),
             mean_yield_by_rate={int(k): float(v) for k, v in df.groupby("n").y.mean().items()})
    json.dump(S, open(C.METRICS / f"field_{name}_fit.json", "w"), indent=1, default=str)
    # the out-of-season predictions, for the figure
    df[["unit", "fit_unit", "group", "n", "y", "pred"]].to_csv(C.METRICS / f"field_{name}_oof.csv", index=False)
    print(f"E14 {info['name']}: {info['n_rows']} plots, {info['n_units']} field-seasons, {info['n_groups']} "
          f"{info['group_label']}s; out-of-season R2={r2:.3f}, RMSE={rmse:.0f} kg/ha; offset share "
          f"{S['err_offset_share']:.2f}; response fits {S['fit_kinds']}, residual SD {S['fit_resid_sd']:.0f} kg/ha")
    out["rel"] = out.reliability.fillna(0.0)
    for (r, rule), o in out.groupby(["referee", "target_rule"], sort=False):
        t = o.groupby(["mode", "rel"]).agg(n=("valid_field", "size"), margin=("margin", "mean"),
                                           certified=("certified", "mean"), val_all=("valid_field", "mean"))
        c = o[o.certified == 1]
        t["val_certified"] = c.groupby(["mode", "rel"]).valid_field.mean()
        t["dN_certified"] = c.groupby(["mode", "rel"]).d_n.mean()
        print(f"--- referee {r}, target {rule}, mean slack {o.slack.mean():.0f} kg/ha ---")
        print(t.round(3).to_string())
    d = dc.groupby(["target_rule", "mode", "reliability"], sort=False).agg(
        n=("n", "sum"), cert=("n_certified", "sum"), valid=("n_valid", "sum"), margin=("margin", "median"))
    d["certified"] = d.cert / d.n; d["val_certified"] = d.valid / d.cert.clip(lower=1)
    print("--- decision-level calibration (exploratory) ---")
    print(d.round(3).to_string())
    return out


if __name__ == "__main__":
    import sys
    from src.experiments import run_fieldcheck as _self
    _self.run(sys.argv[1] if len(sys.argv) > 1 else "broadbalk")
