"""E15 follow-up (post hoc, defined after the primary E15 result): promised versus realised profit
gain of ML advice over the fixed rate, nitrogen differences, and a check of the fitted optimum."""
import numpy as np, pandas as pd
from src import config as C, fielddata as FD
from src.experiments.run_agronomic import boot

ci = lambda d, c: "%7.1f [%6.1f, %6.1f]" % (np.mean(d), *boot(np.asarray(d, float), c, np.random.default_rng(C.SEED)))
for f in ["maize_year", "maize_siteyear", "wheat_year", "wheat_past"]:
    o = pd.read_csv(C.METRICS / f"agronomic_{f}.csv"); o = o[o.price == "base"]
    fx = o[o.method == "fixed"].set_index("dec")
    print("\n==", f)
    m = o[o.method == "ml"].set_index("dec"); r = fx.loc[m.index].regret - m.regret; c = m.cluster.values
    print("promised gain $/ha", ci(m.pred_gain, c), "| realised", ci(r, c), "| over-promise", ci(m.pred_gain - r, c))
    print("share promised >0: %.2f, realised >0: %.2f, realised loss >25$: %.2f; corr %.2f"
          % ((m.pred_gain > 0).mean(), (r > 0).mean(), (r < -25).mean(), np.corrcoef(m.pred_gain, r)[0, 1]))
    for k in ["ml", "rf_eonr", "ml_sel80"]:
        g = o[o.method == k].set_index("dec"); h = fx.loc[g.index]; c = g.cluster.values
        ex = np.maximum(g.n - g.n_opt, 0) - np.maximum(h.n - h.n_opt, 0)
        print(f"{k:9s} N rate diff {ci(g.n - h.n, c)} | excess N diff {ci(ex, c)} | yield diff {ci(g.y - h.y, c)}")
e = pd.read_excel(FD.RANSOM_DIR / "9.EONR_by_site-year.xlsx", sheet_name="EONR", na_values=["."])
e = e[e.NTime == 1].set_index("Trial#").EONR_SI.astype(float)
o = pd.read_csv(C.METRICS / "agronomic_maize_year.csv")
u = o[(o.price == "base") & (o.method == "fixed")].set_index("dec").n_opt
d = (u - e.reindex(u.index)).dropna()
print("\nfitted optimum vs published EONR: n=%d, r=%.3f, median |diff|=%.1f, within 10 kg: %.2f" %
      (len(d), np.corrcoef(u[d.index], e[d.index])[0, 1], d.abs().median(), (d.abs() <= 10).mean()))
print(d[d.abs() > 10].round(0).to_dict())
