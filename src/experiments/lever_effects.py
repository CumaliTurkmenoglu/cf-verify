"""Strength of the three levers in the simulated wheat data: quadratic response surface per site-season,
evaluated around 22 October (day 295), 140 kg N/ha, no irrigation. Output: results/metrics/lever_effects.csv"""
import numpy as np, pandas as pd
from .. import config as C


def terms(s, n, i):
    return np.column_stack([np.ones_like(s), s, n, i, s * s, n * n, i * i, s * n, s * i, n * i])


def main():
    d = pd.read_csv(C.ROOT / "data" / "processed" / "master.csv")
    R = []
    for (site, year), g in d.groupby(["site", "year"]):
        X = terms((g.sowing_doy.values - 295) / 10., g.n_total.values / 100., g.irrig_total.values / 100.)
        b = np.linalg.lstsq(X, g.yield_kgha.values, rcond=None)[0]
        y = lambda s, n, i: float((terms(*(np.array([float(v)]) for v in (s, n, i))) @ b)[0])
        R.append(dict(site=site, year=year, n_90_190=y(0, 1.9, 0) - y(0, .9, 0), irrigation_0_100=y(0, 1.4, 1) - y(0, 1.4, 0),
                      sow_10d_earlier=y(-1, 1.4, 0) - y(0, 1.4, 0), sow_10d_later=y(1, 1.4, 0) - y(0, 1.4, 0)))
    R = pd.DataFrame(R); R.to_csv(C.METRICS / "lever_effects.csv", index=False)
    E = R.iloc[:, 2:]
    print(pd.DataFrame({"mean": E.mean().round(0), "share_abs>300": (E.abs() > 300).mean().round(3)}))


if __name__ == "__main__":
    main()
