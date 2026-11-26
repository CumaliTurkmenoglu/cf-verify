"""
Build the master (context, management -> yield) table by running WOFOST over
sites x years x sampled management (config.MGMT_SAMPLING: observational-style
"practice" sampling by default, or a space-filling Latin Hypercube).

Context (IMMUTABLE) features are weather summaries computed over a FIXED calendar
window per (site, year) plus soil/latitude -- deliberately independent of the
management levers, so counterfactuals can hold context truly fixed.
"""
from __future__ import annotations
import argparse, datetime as dt, time
import numpy as np, pandas as pd
from scipy.stats import qmc

from . import config as C
from . import simulate as S

# Fixed CONTEXT weather window for the winter-wheat season envelope:
# from ~1 Oct of (harvest_year-1) to ~1 Aug of harvest_year. Independent of the
# sowing-date lever so that context stays truly immutable.
CTX_START_PREV_DOY = 274   # ~1 Oct of year-1
CTX_END_DOY = 213          # ~1 Aug of harvest year


def weather_features(site, year, wdp):
    name, lat, lon, region = site
    d0 = dt.date(year - 1, 1, 1) + dt.timedelta(days=CTX_START_PREV_DOY - 1)
    d1 = dt.date(year, 1, 1) + dt.timedelta(days=CTX_END_DOY - 1)
    days = (d1 - d0).days
    tmax=[]; tmin=[]; tmean=[]; rain=[]; irrad=[]
    for k in range(days):
        d = d0 + dt.timedelta(days=k)
        try:
            w = wdp(d)
        except Exception:
            continue
        tmax.append(w.TMAX); tmin.append(w.TMIN); tmean.append(w.TEMP)
        rain.append(w.RAIN * 10.0)          # cm -> mm
        irrad.append(w.IRRAD / 1e6)         # J -> MJ
    tmax=np.array(tmax); tmin=np.array(tmin); tmean=np.array(tmean)
    rain=np.array(rain); irrad=np.array(irrad)
    gdd = np.clip((tmax + tmin) / 2.0 - C.TBASE, 0, None).sum()
    et_proxy = 0.0023 * (tmean + 17.8) * np.sqrt(np.clip(tmax - tmin, 0, None)) * (irrad * 0.408)
    aridity = rain.sum() / (et_proxy.sum() + 1e-6)
    return dict(
        lat=lat,
        ctx_gdd=float(gdd),
        ctx_rain_mm=float(rain.sum()),
        ctx_irrad_MJ=float(irrad.sum()),
        ctx_tmax_mean=float(tmax.mean()),
        ctx_tmin_mean=float(tmin.mean()),
        ctx_hotdays=float((tmax > 28).sum()),
        ctx_aridity=float(aridity),
    )


def _to_mgmt(X):
    out = []
    for row in X:
        out.append({k: (int(round(v)) if C.LEVERS[k]["integer"] else float(v))
                    for k, v in zip(C.LEVER_NAMES, row)})
    return out


def lhs_management(n, seed):
    lo = np.array([C.LEVERS[k]["low"] for k in C.LEVER_NAMES])
    hi = np.array([C.LEVERS[k]["high"] for k in C.LEVER_NAMES])
    sampler = qmc.LatinHypercube(d=len(C.LEVER_NAMES), seed=seed)
    return _to_mgmt(qmc.scale(sampler.random(n), lo, hi))


def _trunc_normal(rng, mean, sd, lo, hi, n):
    """Exact truncated normal by inverse-CDF sampling (no rejection loops)."""
    from scipy.stats import truncnorm
    a, b = (lo - mean) / sd, (hi - mean) / sd
    return truncnorm.ppf(rng.random(n), a, b, loc=mean, scale=sd)


def practice_management(n, seed):
    """Observational-style management: most fields follow common practice
    (config.PRACTICE), a minority (explore_frac) is spread uniformly over the
    whole lever box, so extremes are sparsely -- not never -- observed."""
    rng = np.random.default_rng(seed)
    P = C.PRACTICE; L = C.LEVERS
    n_exp = int(round(P["explore_frac"] * n)); n_pr = n - n_exp
    sow = _trunc_normal(rng, P["sowing_doy"]["mean"], P["sowing_doy"]["sd"],
                        L["sowing_doy"]["low"], L["sowing_doy"]["high"], n_pr)
    nit = _trunc_normal(rng, P["n_total"]["mean"], P["n_total"]["sd"],
                        L["n_total"]["low"], L["n_total"]["high"], n_pr)
    irr = _trunc_normal(rng, P["irrig_total"]["mean"], P["irrig_total"]["sd"],
                        L["irrig_total"]["low"], L["irrig_total"]["high"], n_pr)
    irr[rng.random(n_pr) < P["irrig_zero_prob"]] = 0.0
    X_pr = np.column_stack([sow, nit, irr])
    lo = np.array([L[k]["low"] for k in C.LEVER_NAMES]); hi = np.array([L[k]["high"] for k in C.LEVER_NAMES])
    X_ex = lo + rng.random((n_exp, 3)) * (hi - lo)
    X = np.vstack([X_pr, X_ex])[rng.permutation(n)]
    return _to_mgmt(X)


def sample_management(n, seed):
    if C.MGMT_SAMPLING == "lhs":
        return lhs_management(n, seed)
    if C.MGMT_SAMPLING == "practice":
        return practice_management(n, seed)
    raise ValueError(C.MGMT_SAMPLING)


def _build_siteyear(site, year, n_lhs, seed):
    """Worker: one (site, year) -> list of row dicts. Robust to sim errors."""
    try:
        wdp = S.get_weather(site)
        wf = weather_features(site, year, wdp)
        rows = []
        for m in sample_management(n_lhs, seed):
            r = S.simulate_yield(site, year, m, wdp)
            if r["ok"]:
                rows.append({**wf, "site": site[0], "region": site[3],
                             "year": year, **m, "yield_kgha": r["yield_kgha"],
                             "lai_max": r["lai_max"]})
        return rows
    except Exception as e:
        print(f"  [skip] {site[0]} {year}: {str(e)[:120]}", flush=True)
        return []


def build(sites, years, n_lhs, out_path, n_jobs=-1, verbose=True):
    from joblib import Parallel, delayed
    rng = np.random.default_rng(C.SEED)
    # pre-fetch all weather serially (avoids parallel cache-write races)
    for site in sites:
        try:
            S.get_weather(site)
        except Exception as e:
            print(f"  [weather skip] {site[0]}: {str(e)[:120]}", flush=True)
    tasks = [(site, year, n_lhs, int(rng.integers(1e9)))
             for site in sites for year in years]
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(_build_siteyear)(*t) for t in tasks)
    rows = [r for sub in results for r in sub]
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"SAVED {out_path} {df.shape} in {time.time()-t0:.0f}s")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    if args.pilot:
        sites = C.SITES[: C.PILOT["sites"]]
        years = C.YEARS[: C.PILOT["years"]]
        n = C.PILOT["lhs"]
        out = C.DATA_PROC / "master_pilot.csv"
    else:
        sites, years, n = C.SITES, C.YEARS, C.N_LHS_PER_SITEYEAR
        out = C.DATA_PROC / "master.csv"
    build(sites, years, n, out)
