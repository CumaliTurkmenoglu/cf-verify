"""
E8b -- Cross-model verification with APSIM Next Gen Wheat (third independent
oracle, mechanistic N). Re-simulates the saved counterfactuals (cf_selected) and
each query's baseline management under the SAME field specification, sowing
date, split-N schedule and irrigation events as WOFOST and DSSAT. All runs of a
site are executed as one APSIM batch.
"""
from __future__ import annotations
import time
import numpy as np, pandas as pd

from .. import config as C
from ..apsim_oracle import apsim_batch
from . import common as CM

ORDER = ["CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD", "MOC",
         "Wachter", "Random", "Ours-noPlaus", "Ours-noEnv"]


def run(pilot=False):
    sel = pd.read_csv(C.METRICS / "cf_selected.csv")
    q = CM.queries()
    rec = pd.read_csv(C.METRICS / "cf_records.csv")
    if pilot:
        q = q.head(4); sel = sel[sel.inst.isin(q.inst)]
    t0 = time.time()
    rows = []
    for sname, qs in q.groupby("site"):
        runs = []
        for r in qs.itertuples():
            runs.append(((int(r.inst), "m0"), int(r.year),
                         dict(sowing_doy=float(r.sowing_doy), n_total=float(r.n_total),
                              irrig_total=float(r.irrig_total))))
            for s in sel[sel.inst == r.inst].itertuples():
                runs.append(((int(r.inst), s.method), int(r.year),
                             dict(sowing_doy=float(s.sow), n_total=float(s.n), irrig_total=float(s.irr))))
        ys = apsim_batch(CM.SITE_LOOKUP[sname], runs)
        for r in qs.itertuples():
            m0y = ys[(int(r.inst), "m0")]
            for s in sel[sel.inst == r.inst].itertuples():
                cfy = ys[(int(r.inst), s.method)]
                rows.append(dict(inst=int(r.inst), method=s.method, apsim_m0=m0y,
                                 apsim_cf=cfy, apsim_gain=cfy - m0y))
        print(f"  {sname}: {len(runs)} runs, {time.time()-t0:.0f}s", flush=True)

    ac = pd.DataFrame(rows)
    m = rec[["inst", "method", "pred_gain", "sim_gain", "y0_pred", "y_target"]].rename(
        columns={"sim_gain": "wofost_gain"})
    df = ac.merge(m, on=["inst", "method"], how="left")
    df["xmodel_gap"] = df["pred_gain"] - df["apsim_gain"]
    df["apsim_beneficial"] = (df["apsim_gain"] > 0).astype(float)
    df.loc[df.apsim_gain.isna(), "apsim_beneficial"] = np.nan
    df.to_csv(C.METRICS / "cf_crossmodel_apsim.csv", index=False)

    g = df.groupby("method").agg(
        pred_gain=("pred_gain", "mean"), wofost_gain=("wofost_gain", "mean"),
        apsim_gain=("apsim_gain", "mean"), apsim_beneficial=("apsim_beneficial", "mean")
    ).reindex(ORDER).round(2)
    dd = df.dropna(subset=["wofost_gain", "apsim_gain"])
    r_all = np.corrcoef(dd.wofost_gain, dd.apsim_gain)[0, 1] if len(dd) > 2 else np.nan
    print("\n== Cross-model (APSIM) summary ==")
    print(g.to_string())
    print(f"\nWOFOST vs APSIM realised-gain correlation: r = {r_all:.3f}")
    print(f"completed runs: {1 - df.apsim_gain.isna().mean():.1%}")
    return df


if __name__ == "__main__":
    import sys
    run(pilot="--pilot" in sys.argv)
