"""
E8a -- Cross-model verification with DSSAT CERES-Wheat (mechanistic nitrogen):
re-run the saved counterfactuals (cf_selected) and each query's baseline
management in a fully independent crop model, under the SAME field
specification, sowing date, split-N schedule and irrigation events as WOFOST
and APSIM. No re-optimisation. Serial (DSSAT uses a shared temp home per
process).
"""
from __future__ import annotations
import time
import numpy as np, pandas as pd

from .. import config as C
from .. import simulate as S
from ..dssat_oracle import dssat_yield
from . import common as CM

ORDER = ["CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD", "MOC",
         "Wachter", "Random", "Ours-noPlaus", "Ours-noEnv"]


def run(pilot=False):
    sel = pd.read_csv(C.METRICS / "cf_selected.csv")
    q = CM.queries()
    rec = pd.read_csv(C.METRICS / "cf_records.csv")
    if pilot:
        q = q.head(4)
    rows = []
    t0 = time.time()
    for k, r in enumerate(q.itertuples()):
        site = CM.SITE_LOOKUP[r.site]; wdp = S.get_weather(site)
        m0 = dict(sowing_doy=float(r.sowing_doy), n_total=float(r.n_total),
                  irrig_total=float(r.irrig_total))
        d_m0 = dssat_yield(site, int(r.year), m0, wdp)
        for s in sel[sel.inst == r.inst].itertuples():
            d_cf = dssat_yield(site, int(r.year), dict(sowing_doy=s.sow, n_total=s.n,
                                                       irrig_total=s.irr), wdp)
            rows.append(dict(inst=int(r.inst), method=s.method, dssat_m0=d_m0,
                             dssat_cf=d_cf, dssat_gain=d_cf - d_m0))
        if (k + 1) % 10 == 0:
            print(f"  {k+1}/{len(q)} instances, {time.time()-t0:.0f}s", flush=True)

    ac = pd.DataFrame(rows)
    m = rec[["inst", "method", "pred_gain", "sim_gain", "y0_pred", "y_target"]].rename(
        columns={"sim_gain": "wofost_gain"})
    df = ac.merge(m, on=["inst", "method"], how="left")
    df["required_gap"] = df["y_target"] - df["y0_pred"]
    df["xmodel_gap"] = df["pred_gain"] - df["dssat_gain"]
    df["dssat_beneficial"] = (df["dssat_gain"] > 0).astype(float)
    df.loc[df.dssat_gain.isna(), "dssat_beneficial"] = np.nan
    df.to_csv(C.METRICS / "cf_crossmodel_dssat.csv", index=False)

    g = df.groupby("method").agg(
        pred_gain=("pred_gain", "mean"), wofost_gain=("wofost_gain", "mean"),
        dssat_gain=("dssat_gain", "mean"), xmodel_gap=("xmodel_gap", "mean"),
        dssat_beneficial=("dssat_beneficial", "mean")).reindex(ORDER).round(2)
    dd = df.dropna(subset=["wofost_gain", "dssat_gain"])
    r_all = np.corrcoef(dd.wofost_gain, dd.dssat_gain)[0, 1] if len(dd) > 2 else np.nan
    print("\n== Cross-model (DSSAT) summary ==")
    print(g.to_string())
    print(f"\nWOFOST vs DSSAT realised-gain correlation: r = {r_all:.3f}")
    print(f"completed runs: {1 - df.dssat_gain.isna().mean():.1%}")
    return df


if __name__ == "__main__":
    import sys
    run(pilot="--pilot" in sys.argv)
