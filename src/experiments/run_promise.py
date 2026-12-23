"""
E16 -- promised versus realised gain of counterfactual and best-profit advice.
Protocol: results/E16_PROTOCOL.md.
  python -m src.experiments.run_promise A|B|CD [n_jobs]
Outputs: results/metrics/promise_{cf_trials,levers,learners,decomp}.csv and *_summary.csv
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed

from .. import config as C, predictor as P, fielddata as FD
from .run_fieldcheck import LGB_PARAMS, fit_response
from .run_agronomic import PRICES, boot, load, units_of, best

PI = 0.10                                     # $ per mm of irrigation
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)


def stats(d, cl, prom, real, tag):
    f = lambda v: (np.mean(v), *boot(np.asarray(v, float), np.asarray(cl), np.random.default_rng(C.SEED)))
    p, r, o = f(d[prom]), f(d[real]), f(d[prom] - d[real])
    return {f"{tag}_prom": p[0], f"{tag}_real": r[0], f"{tag}_real_lo": r[1], f"{tag}_real_hi": r[2],
            f"{tag}_over": o[0], f"{tag}_over_lo": o[1], f"{tag}_over_hi": o[2]}


# ---------------------------------------------------------------- A
def part_a():
    rec, S = [], []
    for name, crop in (("broadbalk", "wheat"), ("ransom", "maize")):
        df, _, _ = FD.load_broadbalk() if name == "broadbalk" else FD.load_ransom("planting")
        fits = {u: fit_response(g.n.values, g.y.values)[0] for u, g in df.groupby("fit_unit", sort=False)}
        fu = df.drop_duplicates("unit").set_index("unit").fit_unit
        d = pd.read_csv(C.METRICS / f"field_{name}.csv")
        d = d[(d.referee == "fitted") & (d.certified == 1) & (d.reliability.isna() | np.isclose(d.reliability, .8))].copy()
        pg, pn = PRICES[crop]
        d["crop"] = crop
        base = np.where(d["mode"] == "level", d.y0_pred, d.y0)
        d["prom_y"] = d.pred_yield - base
        f0 = np.array([float(fits[fu[u]](n)) for u, n in zip(d.unit, d.n0)])
        f1 = np.array([float(fits[fu[u]](n)) for u, n in zip(d.unit, d.n_rec)])
        assert np.allclose(f1, d.field_yield, atol=1e-3)
        d["real_y"] = f1 - f0
        d["prom_d"] = pg * d.prom_y - pn * d.d_n; d["real_d"] = pg * d.real_y - pn * d.d_n
        d["margin80"] = d.reliability.notna()
        rec.append(d)
        for (m80, rule, mode), g in d.groupby(["margin80", "target_rule", "mode"], sort=False):
            S.append(dict(crop=crop, margin80=m80, target=rule, mode=mode, n=len(g), slack=g.slack.mean(), d_n=g.d_n.mean(),
                          met=g.valid_field.mean(), **stats(g, g.group, "prom_y", "real_y", "y"),
                          **stats(g, g.group, "prom_d", "real_d", "usd")))
    pd.concat(rec).to_csv(C.METRICS / "promise_cf_trials.csv", index=False)
    S = pd.DataFrame(S); S.to_csv(C.METRICS / "promise_cf_trials_summary.csv", index=False)
    print(S.round(2).to_string(index=False))


# ---------------------------------------------------------------- B
def grid_predict(trees, ctx, axes):
    """Exact prediction of a LightGBM model on a lever grid for one fixed context: every tree is walked
    once and each leaf value is added to the block of the grid that reaches it."""
    out = np.zeros([len(a) for a in axes]); k = len(ctx)

    def walk(nd, box):
        while "leaf_value" not in nd:
            f, th = nd["split_feature"], nd["threshold"]
            if f < k:
                nd = nd["left_child"] if ctx[f] <= th else nd["right_child"]; continue
            a = f - k; s, e = box[a]; c = min(max(int(np.searchsorted(axes[a], th, side="right")), s), e)
            if c > s and c < e:
                b2 = list(box); b2[a] = (s, c); walk(nd["left_child"], b2)
            if c < e:
                nd = nd["right_child"]; box = list(box); box[a] = (max(c, s), e)
            else:
                nd = nd["left_child"]
        out[tuple(slice(*b) for b in box)] += nd["leaf_value"]
    for tr in trees:
        walk(tr["tree_structure"], [(0, len(a)) for a in axes])
    return out


def _sims(ix, u):
    from . import common as CM
    from .. import simulate as S
    CM.silence_worker(); W = {}
    out = []
    for a in u.itertuples():
        w = W.setdefault(a.site, None) or W.__setitem__(a.site, S.get_weather(CM.SITE_LOOKUP[a.site])) or W[a.site]
        out.append(float(S.simulate_yield(CM.SITE_LOOKUP[a.site], int(a.year), dict(
            sowing_doy=int(round(a.s)), n_total=float(a.n), irrig_total=float(a.i)), w)["yield_kgha"]))
    return ix, out


def part_b(n_jobs, n=300):
    from . import common as CM
    from .run_anchored import cohort, N_COHORT
    df = CM.master(False); q = cohort(df, N_COHORT).iloc[:n]
    models = P.recourse_models(df, q.year.unique())
    pg, pn = PRICES["wheat"]
    price = np.array([0.0, pn, PI]); L = C.LEVER_NAMES
    lo = [C.LEVERS[k]["low"] for k in L]; hi = [C.LEVERS[k]["high"] for k in L]
    axes = [np.arange(lo[0], hi[0] + 1.0), np.arange(0, hi[1] + 1, 5.0), np.arange(0, hi[2] + 1, 10.0)]
    full = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    trees = {y: m.booster_.dump_model()["tree_info"] for y, m in models.items()}
    surf = {}; rng = np.random.default_rng(0); worst = 0.0
    rows = []
    for _, r in q.iterrows():
        m = models[int(r.year)]; ctx = r[P.CONTEXT_FEATURES].values.astype(float); m0 = r[L].values.astype(float)
        pr = lambda M: m.predict(np.column_stack([np.tile(ctx, (len(M), 1)), M]))
        p0 = float(pr(m0[None])[0])
        key = (r.site, int(r.year))
        if key not in surf:
            p = grid_predict(trees[int(r.year)], ctx, axes).ravel()
            z = rng.integers(0, len(full), 40); worst = max(worst, float(np.abs(pr(full[z]) - p[z]).max()))
            j = int(np.argmax(pg * p - full @ price)); surf[key] = (full[j], float(p[j]))
        cand = [("all", "best", surf[key][0], surf[key][1])]
        for k, nm in enumerate(["sowing", "nitrogen", "irrigation"]):
            v = np.arange(lo[k], hi[k] + 1.0); M = np.tile(m0, (len(v), 1)); M[:, k] = v
            M = np.vstack([m0[None], M]); p = pr(M)
            j = int(np.argmax(pg * p - M @ price)); cand.append((nm, "best", M[j], float(p[j])))
            ok = np.where(p >= r.y_target)[0]
            if len(ok):
                j = ok[np.argmin(np.abs(M[ok, k] - m0[k]))]; cand.append((nm, "cf", M[j], float(p[j])))
        for nm, rule, x, p in cand:
            rows.append(dict(inst=int(r.inst), site=r.site, year=int(r.year), levers=nm, rule=rule, y0=r.yield_kgha,
                             target=r.y_target, s0=m0[0], n0=m0[1], i0=m0[2], s=x[0], n=x[1], i=x[2], prom_y=p - p0))
    print("fast grid versus model.predict, largest difference: %.2e kg/ha" % worst); assert worst < 1e-3
    d = pd.DataFrame(rows)
    u = d[["site", "year", "s", "n", "i"]].drop_duplicates().reset_index(drop=True)
    print("simulations:", len(u), flush=True)
    u = u.sort_values(["site", "year"]).reset_index(drop=True)
    parts = np.array_split(np.arange(len(u)), max(1, len(u) // 20))
    done = []
    for c, (ix, v) in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_sims)(ix, u.iloc[ix]) for ix in parts)):
        done.append(pd.Series(v, index=ix))
        if (c + 1) % 12 == 0:
            print(f"  {c + 1}/{len(parts)} batches", flush=True)
    u["sim"] = pd.concat(done).sort_index()
    d = d.merge(u, on=["site", "year", "s", "n", "i"])
    # stored three-lever CF advice
    z = pd.read_csv(C.METRICS / "cf_cohort_records.csv")
    z = z[(z.method == "CF-Verify-NSGA2") & z.inst.isin(q.inst) & (z.valid_model == 1)]
    zz = pd.DataFrame(dict(inst=z.inst, site=z.site, year=z.year, levers="all", rule="cf", y0=z.y0_sim, target=z.y_target,
                           s0=0., n0=0., i0=0., s=z.d_sowing, n=z.d_n, i=z.d_irr, prom_y=z.pred_gain, sim=z.sim_yield))
    d = pd.concat([d, zz], ignore_index=True)
    assert d.sim.notna().all()
    chk = d.merge(q[["inst", "yield_kgha"]], on="inst"); assert np.allclose(chk.y0, chk.yield_kgha, atol=1e-3)
    cost = pn * (d.n - d.n0) + PI * (d.i - d.i0)
    d["real_y"] = d.sim - d.y0; d["prom_d"] = pg * d.prom_y - cost; d["real_d"] = pg * d.real_y - cost
    d["met"] = (d.sim >= d.target).astype(float); d["pmet"] = (d.prom_y > 0).astype(float)
    d.to_csv(C.METRICS / "promise_levers.csv", index=False)
    S = []
    for (rule, lv), g in d.groupby(["rule", "levers"], sort=False):
        S.append(dict(rule=rule, levers=lv, advised=len(g) / len(q), d_sow=(g.s - g.s0).mean(), d_n=(g.n - g.n0).mean(),
                      d_i=(g.i - g.i0).mean(), met=g.met.mean(), loss=(g.real_d < 0).mean(),
                      corr=np.corrcoef(g.prom_d, g.real_d)[0, 1] if len(g) > 2 else np.nan,
                      **stats(g, g.year, "prom_y", "real_y", "y"), **stats(g, g.year, "prom_d", "real_d", "usd")))
    S = pd.DataFrame(S); S.to_csv(C.METRICS / "promise_levers_summary.csv", index=False)
    print(S.round(2).to_string(index=False))


# ---------------------------------------------------------------- C, D
def make(kind, ctx):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, FunctionTransformer
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.linear_model import RidgeCV
    if kind == "LightGBM":
        return P.lgbm(**{**LGB_PARAMS, "n_jobs": 1})
    if kind == "Ridge":
        k = len(ctx)
        inter = lambda X: np.column_stack([X, X[:, [k]] ** 2, X[:, :k] * X[:, [k]]])
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), FunctionTransformer(inter),
                             StandardScaler(), RidgeCV(np.logspace(-2, 4, 25)))
    m = P.model_factories()[kind]()
    if "n_jobs" in m.get_params():
        m.set_params(n_jobs=1)
    if kind == "MLP":
        m = TransformedTargetRegressor(m, transformer=StandardScaler())
    return make_pipeline(SimpleImputer(strategy="median"), m)


def cd_fold(kind, trd, teu, ctx, rates, grid):
    m = make(kind, ctx); m.fit(trd[ctx + ["n"]].values, trd.y.values)
    X = np.repeat(teu[ctx].values, len(rates), axis=0)
    p = m.predict(np.column_stack([X, np.tile(rates, len(teu))])).reshape(-1, len(rates))
    return np.array([fit_response(rates, r)[0](grid) for r in p])


def part_cd(n_jobs):
    kinds = ["LightGBM", "XGBoost", "RandomForest", "MLP", "Ridge"]
    jobs, meta = [], []
    D = {}
    for name in ("maize", "wheat"):
        df, ctx, wx, rot = load(name)
        rates = np.sort(df.n.unique()).astype(float); grid = np.arange(rates[0], rates[-1] + 1.0)
        U, Y = units_of(df, ctx, wx, rot, grid); yr = U.year.values; idx = np.arange(len(U))
        D[name] = (U, Y, grid)
        F = {"year": [(idx[yr != t], idx[yr == t]) for t in np.unique(yr)]}
        if name == "maize":
            F["siteyear"] = [(idx[idx != i], idx[idx == i]) for i in idx]
        else:
            F["past"] = [(idx[yr < t], idx[yr == t]) for t in np.unique(yr) if t >= 2000]
        for sch, folds in F.items():
            for a, b in folds:
                trd = df[np.isin(df.dec.values, U.dec.values[a])]
                for k in kinds:
                    jobs.append(delayed(cd_fold)(k, trd, U.iloc[b], ctx, rates, grid)); meta.append((name, sch, k, a, b))
    # long jobs first keeps the pool busy
    order = sorted(range(len(jobs)), key=lambda i: {"RandomForest": 0, "MLP": 1}.get(meta[i][2], 2))
    out = Parallel(n_jobs=n_jobs)(jobs[i] for i in order)
    curves = dict(zip(order, out))
    rec = {}
    for i, (name, sch, k, a, b) in enumerate(meta):
        U, Y, grid = D[name]; pg, pn = PRICES[name]
        prof = pg * Y - pn * grid; jf = int(np.argmax(prof[a].mean(0)))
        pp = pg * curves[i] - pn * grid
        P_ = pp - pp[:, [jf]]; R_ = prof[b] - prof[b][:, [jf]]
        rec.setdefault((name, sch, k), []).append((b, best(curves[i], grid, pg, pn), P_, R_))
    S, rows = [], []
    for (name, sch, k), L in rec.items():
        U = D[name][0]
        b = np.concatenate([x[0] for x in L]); j = np.concatenate([x[1] for x in L])
        PG = np.vstack([x[2] for x in L]); RG = np.vstack([x[3] for x in L]); n = len(b); i = np.arange(n)
        oth = lambda G: (G[:, j].sum(1) - G[i, j]) / (n - 1)          # mean over the rates advised to the others
        E = PG - RG
        d = pd.DataFrame(dict(data=name, scheme=sch, learner=k, dec=U.dec.values[b], cluster=U.cluster.values[b],
                              n=D[name][2][j], prom=PG[i, j], real=RG[i, j], over=E[i, j], shape=oth(E), real_oth=oth(RG)))
        d["selection"] = d.over - d["shape"]; d["tailoring"] = d.real - d.real_oth
        rows.append(d)
        r = dict(data=name, scheme=sch, learner=k, units=n, prom_pos=(d.prom > 0).mean(), real_pos=(d.real > 0).mean(),
                 corr=np.corrcoef(d.prom, d.real)[0, 1])
        for c in ["prom", "real", "over", "shape", "selection", "tailoring"]:
            lo, hi = boot(d[c].values, d.cluster.values, np.random.default_rng(C.SEED))
            r[c] = d[c].mean(); r[c + "_lo"] = lo; r[c + "_hi"] = hi
        S.append(r)
    pd.concat(rows).to_csv(C.METRICS / "promise_learners.csv", index=False)
    S = pd.DataFrame(S); S.to_csv(C.METRICS / "promise_learners_summary.csv", index=False)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    from src.experiments import run_promise as _self
    nj = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    {"A": _self.part_a, "B": lambda: _self.part_b(nj), "CD": lambda: _self.part_cd(nj)}[sys.argv[1]]()
