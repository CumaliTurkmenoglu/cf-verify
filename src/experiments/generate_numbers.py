"""
Emit manuscript/numbers.tex: one \\newcommand per number the manuscript reports,
computed from results/metrics/, so the text can never drift from the results.
Also writes results/metrics/numbers.json (same values, machine-readable; used by
check_claims.py).

Macro names are letters only (LaTeX). Per-method macros use the stems below,
e.g. \\NSGAvalsim, \\Wachtervergap, \\Randomnsurp.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from .. import config as C
from . import common as CM

OUT = C.ROOT / "manuscript" / "numbers.tex"
STEM = {"CF-Verify-NSGA2": "NSGA", "CF-Verify-NSGA3": "NSGAthree", "CF-Verify-MOEAD": "MOEAD",
        "MOC": "MOC", "Wachter": "Wachter", "Random": "Random",
        "Ours-noPlaus": "NoPlaus", "Ours-noEnv": "NoEnv"}
# every model-guided method (all but Random): the set the text calls "model-guided"
CONSTRAINED = ["CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD", "MOC", "Wachter",
               "Ours-noPlaus", "Ours-noEnv"]
WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]


def pct(x):
    return f"{100*x:.0f}\\%" if x == x else "n/a"


def f0(x): return f"{x:.0f}" if x == x else "n/a"
def sg1(x):
    """Signed with one decimal for math mode: +1.2, -0.7, 0.0."""
    if x != x: return "n/a"
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}"
def f1(x): return f"{x:.1f}" if x == x else "n/a"
def f2(x): return f"{x:.2f}" if x == x else "n/a"
def f3(x): return f"{x:.3f}" if x == x else "n/a"


def pval(p):
    if p != p: return "n/a"
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def run(out=None):
    out = OUT if out is None else out
    m, raw = {}, {}

    def put(name, value, fmt):
        raw[name] = None if value is None or (isinstance(value, float) and value != value) else float(value)
        m[name] = fmt(value)

    df = CM.master_any()
    rec = pd.read_csv(C.METRICS / "cf_records.csv")
    cv = pd.read_csv(C.METRICS / "predictor_cv.csv")
    fri = pd.read_csv(C.METRICS / "friedman.csv").set_index("metric")

    # ---- design ----
    m["NROWS"] = f"{len(df):,}".replace(",", "{,}")
    m["NSITES"] = str(df.site.nunique()); m["NYEARS"] = str(df.year.nunique())
    m["NLHS"] = str(C.N_LHS_PER_SITEYEAR); m["NQUERY"] = str(rec.inst.nunique())
    m["NROBUST"] = str(C.ROBUST_SUBSET); m["NSEEDS"] = str(C.N_SEEDS)
    m["POPSIZE"] = str(C.POP_SIZE); m["NGEN"] = str(C.N_GEN)
    m["RandomNsamples"] = f"{C.POP_SIZE * C.N_GEN:,}".replace(",", "{,}")     # draws of Random search
    m["CotwoPPM"] = f"{C.CO2_PPM:.0f}"; m["InitNOthree"] = f"{C.INIT_NO3_KGHA:.0f}"
    m["ExploreFrac"] = pct(C.PRACTICE["explore_frac"]); m["IrrigZeroProb"] = pct(C.PRACTICE["irrig_zero_prob"])
    m["ValidTol"] = pct(C.VALID_TOLERANCE)

    # ---- design constants (so Methods can never drift from config) ----
    L = C.LEVERS; PR = C.PRACTICE
    m["SowLo"] = str(L["sowing_doy"]["low"]); m["SowHi"] = str(L["sowing_doy"]["high"])
    m["NHi"] = f"{L['n_total']['high']:.0f}"; m["IrrHi"] = f"{L['irrig_total']['high']:.0f}"
    m["PriceN"] = f"{L['n_total']['price']:.2f}"; m["PriceIrr"] = f"{L['irrig_total']['price']:.2f}"
    m["RhoN"] = f"{C.N_UPTAKE_PER_TON:.0f}"; m["TargetQ"] = f"{100*C.CF_TARGET_QUANTILE:.0f}"
    m["CVaRAlpha"] = pct(C.ROBUST_CVAR_ALPHA); m["NOtherSeasons"] = str(len(C.YEARS) - 1)
    m["NsplitDayA"], m["NsplitDayB"] = str(C.N_SPLIT[0][0]), str(C.N_SPLIT[1][0])
    m["NsplitFracA"], m["NsplitFracB"] = pct(C.N_SPLIT[0][1]), pct(C.N_SPLIT[1][1])
    m["IrrDayA"], m["IrrDayB"], m["IrrDayC"] = (str(d) for d in C.IRRIG_DAYS)
    m["SimStartDays"] = str(C.SIM_START_BEFORE_SOWING_D); m["PlantPop"] = f"{C.PLANT_POP_M2:.0f}"
    m["RootDepth"] = f"{C.ROOT_DEPTH_CM:.0f}"; m["PAWcm"] = f"{C.paw_total_cm():.1f}"
    m["InitPAWMin"] = f"{min(C.INIT_PAW_FRAC.values()):.2f}"; m["InitPAWMax"] = f"{max(C.INIT_PAW_FRAC.values()):.2f}"
    m["PracSowMean"] = f"{PR['sowing_doy']['mean']:.0f}"; m["PracSowSD"] = f"{PR['sowing_doy']['sd']:.0f}"
    m["PracNMean"] = f"{PR['n_total']['mean']:.0f}"; m["PracNSD"] = f"{PR['n_total']['sd']:.0f}"
    m["PracIrrMean"] = f"{PR['irrig_total']['mean']:.0f}"; m["PracIrrSD"] = f"{PR['irrig_total']['sd']:.0f}"
    m["MarginDeltaMax"] = pct(max(C.MARGIN_DELTAS))

    # ---- predictor ----
    def cvv(model, fold, col):
        s = cv[(cv.model == model) & (cv.cv == fold)][col]
        return float(s.iloc[0]) if len(s) else np.nan
    put("RtwoLOYO", cvv("LightGBM-tuned", "LOYO", "R2"), f3)
    put("RMSELOYO", cvv("LightGBM-tuned", "LOYO", "RMSE"), f0)
    put("RtwoLOSO", cvv("LightGBM", "LOSO", "R2"), f3)
    # what the (non-nested) hyperparameter tuning bought under LOYO
    put("RtwoTuneGain", cvv("LightGBM-tuned", "LOYO", "R2") - cvv("LightGBM", "LOYO", "R2"), f3)
    best = cv[cv.cv == "LOYO"].sort_values("R2", ascending=False).iloc[0]
    m["BestLOYOModel"] = str(best.model); put("BestLOYORtwo", best.R2, f3)

    # ---- main comparison, per method ----
    for meth, stem in STEM.items():
        s = rec[rec.method == meth]
        if s.empty: continue
        put(stem + "valmod", s.valid_model.mean(), pct)
        put(stem + "valsim", s.valid_sim.mean(), pct)
        put(stem + "valtol", s.valid_sim_tol.mean(), pct)
        put(stem + "vergap", s.verification_gap.mean(), f0)
        put(stem + "absgap", s.verification_gap.abs().mean(), f0)
        put(stem + "prox", s.proximity.mean(), f3)
        put(stem + "cost", s.cost.mean(), f0)
        put(stem + "nsurp", s.n_surplus.mean(), f0)
        put(stem + "gain", s.sim_gain.mean(), f0)
        put(stem + "predgain", s.pred_gain.mean(), f0)
        put(stem + "dN", s.d_n.mean(), f0)
        put(stem + "runtime", s.runtime.mean(), f1)
        put(stem + "plausviol", s.plaus_viol.mean(), pct)
        put(stem + "over", (s.pred_yield - s.y_target).median(), f0)      # median predicted overshoot
    hvp = C.METRICS / "cf_hypervolume.csv"
    if hvp.exists():                       # Pareto-front quality (5-objective methods)
        hv = pd.read_csv(hvp).groupby("method").hypervolume.mean()
        for meth, v in hv.items():
            put(STEM[meth] + "hv", v, f3)
    opt = rec[rec.method != "CF-Verify-NSGA3"]
    vs = rec.groupby("method").valid_sim.mean()
    put("ValsimMin", vs.min(), pct); put("ValsimMax", vs.max(), pct)
    guided = [mm for mm in vs.index if mm != "Random"]           # every model-guided method
    put("ValsimMinGuided", vs[guided].min(), pct); put("ValsimMaxGuided", vs[guided].max(), pct)
    vt = rec.groupby("method").valid_sim_tol.mean()
    put("ValtolMinGuided", vt[guided].min(), pct); put("ValtolMaxGuided", vt[guided].max(), pct)
    ag = rec.assign(a=rec.verification_gap.abs()).groupby("method").a.mean()
    put("AbsGapMinGuided", ag[guided].min(), f0); put("AbsGapMaxGuided", ag[guided].max(), f0)
    sg = rec.groupby("method").verification_gap.mean()
    put("GapMinGuided", sg[guided].min(), f0); put("GapMaxGuided", sg[guided].max(), f0)
    ci = pd.read_csv(C.METRICS / "method_ci.csv")
    gci = ci[ci.metric == "verification_gap"].set_index("method")
    for meth, stem in STEM.items():
        if meth in gci.index:
            put(stem + "gapLo", gci.loc[meth, "ci_lo"], f0); put(stem + "gapHi", gci.loc[meth, "ci_hi"], f0)
    m["GapCIZeroAllGuided"] = "yes" if all(gci.loc[g_, "ci_lo"] <= 0 <= gci.loc[g_, "ci_hi"] for g_ in guided) else "no"
    # how narrowly do failed recommendations miss? (NSGA2)
    f_ = rec[(rec.method == "CF-Verify-NSGA2") & (rec.valid_sim == 0)]
    put("NSGAmissMed", (f_.y_target - f_.sim_yield).median(), f0)
    put("NSGAfailTolShare", f_.valid_sim_tol.mean(), pct)
    vci = ci[ci.metric == "valid_sim"].set_index("method")
    for meth, stem in STEM.items():
        if meth in vci.index:
            put(stem + "valsimLo", vci.loc[meth, "ci_lo"], pct); put(stem + "valsimHi", vci.loc[meth, "ci_hi"], pct)
    # mean ranks and Nemenyi CD on simulator-verified validity
    rk = pd.read_csv(C.METRICS / "ranks_valid_sim.csv", index_col=0)["mean_rank"]
    put("RankRandom", rk.get("Random", np.nan), f2)
    put("RankGuidedMin", rk[[g_ for g_ in guided if g_ in rk.index]].min(), f2)
    put("RankGuidedMax", rk[[g_ for g_ in guided if g_ in rk.index]].max(), f2)
    put("CDvalsim", fri.loc["valid_sim", "CD"], f2)
    for metric, tag in [("valid_sim", "Valsim"), ("abs_ver_gap", "AbsGap"), ("sim_gain", "Simgain"),
                        ("proximity", "Prox"), ("cost", "Cost"), ("n_surplus", "Nsurp")]:
        if metric in fri.index:
            put("Fried" + tag + "Chi", fri.loc[metric, "chi2"], f1)
    put("ValmodMinOpt", opt.groupby("method").valid_model.mean().min(), pct)
    put("PsimgainPval", fri.loc["sim_gain", "pvalue"] if "sim_gain" in fri.index else np.nan, pval)
    m["PsimgainPval"] = pval(raw["PsimgainPval"])

    # ---- paired tests (Holm) ----
    pt = pd.read_csv(C.METRICS / "paired_tests.csv")
    for vs_m in STEM:
        if vs_m == "CF-Verify-NSGA2": continue
        for metric, tag in [("valid_sim", "Valid"), ("verification_gap", "Gap"),
                            ("abs_ver_gap", "AbsGap"), ("n_surplus", "Nsurp"), ("cost", "Cost")]:
            r = pt[(pt.metric == metric) & (pt.vs == vs_m)]
            if len(r):
                name = f"P{tag}{STEM[vs_m]}"
                raw[name] = float(r.p_holm.iloc[0]); m[name] = pval(raw[name])

    # smallest Holm-adjusted p among the validity comparisons of NSGA2 with the other
    # model-guided methods (all large => no significant reliability difference)
    pv = pt[(pt.metric == "valid_sim") & (pt.vs != "Random")].p_holm
    put("PValidGuidedMin", pv.min(), lambda x: f"{x:.2f}")

    # ---- WOFOST nitrogen response in the training data (diminishing returns) ----
    lo_, hi_ = df[df.n_total < 80], df[df.n_total > 200]
    put("NslopeLow", np.polyfit(lo_.n_total, lo_.yield_kgha, 1)[0], f1)
    put("NslopeHigh", np.polyfit(hi_.n_total, hi_.yield_kgha, 1)[0], f1)

    # ---- lever activity (all selected recommendations) ----
    put("SowShiftPct", (rec.d_sowing.abs() >= 3).mean(), lambda x: f"{100*x:.1f}\\%")
    put("SowShiftMaxDays", rec.d_sowing.abs().max(), f0)
    put("RgainN", np.corrcoef(rec.d_n.abs(), rec.sim_gain)[0, 1], f2)
    put("RgainSow", np.corrcoef(rec.d_sowing.abs(), rec.sim_gain)[0, 1], f2)
    put("RgainIrr", np.corrcoef(rec.d_irr.abs(), rec.sim_gain)[0, 1], f2)
    sow_by = rec.groupby("method").d_sowing.apply(lambda s: (s.abs() >= 3).mean())
    for meth, stem in STEM.items():
        if meth in sow_by: put(stem + "sowpct", sow_by[meth], pct)
    irr_site = rec.groupby("site").d_irr.mean().sort_values(ascending=False)
    m["IrrTopSite"] = irr_site.index[0].split("_")[0]; put("IrrTopMM", irr_site.iloc[0], f0)
    m["IrrSecondSite"] = irr_site.index[1].split("_")[0]; put("IrrSecondMM", irr_site.iloc[1], f0)
    put("IrrRestMaxMM", irr_site.iloc[2:].max(), f0)

    # ---- Table 8 cases (so the text names exactly the rows in the table) ----
    p = C.METRICS / "cases_selected.csv"
    if p.exists():
        cs = pd.read_csv(p).set_index("archetype")
        for a, tag in [("nitrogen", "CaseN"), ("nirrig", "CaseNI"), ("sowing", "CaseSow"),
                       ("irrigation", "CaseIrr"), ("breadth", "CaseB")]:
            if a in cs.index:
                r = cs.loc[a]
                name, cc = str(r.site).rsplit("_", 1)
                m[tag + "Site"] = f"{name.replace('_', ' ')}, {cc} ({int(r.year)})"
                put(tag + "dSow", r.d_sowing, f0); put(tag + "dN", r.d_n, f0)
                put(tag + "dIrr", r.d_irr, f0); put(tag + "Gain", r.sim_gain, f0)

    # ---- nitrogen-price shock (+50%), recommendations held fixed ----
    mb = rec[rec.role.isin(["main", "baseline"])]
    pn, pi = C.LEVERS["n_total"]["price"], C.LEVERS["irrig_total"]["price"]
    dn, di = mb.d_n.clip(lower=0), mb.d_irr.clip(lower=0)
    base = (pn * dn + pi * di).groupby(mb.method).mean()
    shock = (1.5 * pn * dn + pi * di).groupby(mb.method).mean()
    put("PriceGapBase", base["Random"] - base["CF-Verify-NSGA2"], f0)
    put("PriceGapShock", shock["Random"] - shock["CF-Verify-NSGA2"], f0)
    put("PriceRatio", shock["Random"] / shock["CF-Verify-NSGA2"], f1)
    m["PriceOrderSame"] = "yes" if list(base.sort_values().index) == list(shock.sort_values().index) else "no"
    put("PriceNShareMin", ((pn * dn).groupby(mb.method).mean() / base).min(), pct)   # nitrogen's share of the cost
    rt = rec[rec.method == "CF-Verify-NSGA2"].runtime.mean()
    # from the runtime as printed (one decimal), so the two numbers in the text agree
    put("CoreHoursHundredK", round(rt, 1) * 100_000 / 3600.0, f0)

    # ---- climate robustness (E5) ----
    p = C.METRICS / "robust_records.csv"
    if p.exists():
        rob = pd.read_csv(p).groupby("method")
        for meth, stem in [("Nominal", "Nominal"), ("Robust-mean", "Mean"), ("Robust-CVaR", "CVaR")]:
            g = rob.get_group(meth)
            put("Rob" + stem, g.robust_validity.mean(), pct)          # all-season reliability
            put("Rob" + stem + "Held", g.heldout_valid.mean(), pct)   # held-out query season
            put("Rob" + stem + "Worst", g.worst_yield.mean(), f0)
            put("Rob" + stem + "Cost", g.cost.mean(), f0)
            put("Rob" + stem + "dN", g.d_n.mean(), f0)
        # paired held-out-season comparison, CVaR vs nominal (exact McNemar)
        from .stats import mcnemar_exact
        rr = pd.read_csv(p).pivot_table(index="inst", columns="method", values="heldout_valid")
        put("RobHeldP", mcnemar_exact(rr["Robust-CVaR"], rr["Nominal"])[2], pval)

    # ---- predictor robustness (E7) ----
    p = C.METRICS / "predictor_robustness.csv"
    if p.exists():
        pr = pd.read_csv(p)
        g = pr.groupby(["predictor", "method"])[["valid_model", "valid_sim", "verification_gap"]].mean()
        put("PRvalmodMin", g.valid_model.min(), pct)          # percentages, like the rest of the text
        for meth, stem in [("CF-Verify-NSGA2", "NSGA"), ("Wachter", "Wachter")]:
            gg = g.xs(meth, level="method")
            put("PR" + stem + "ValsimMin", gg.valid_sim.min(), pct)
            put("PR" + stem + "ValsimMax", gg.valid_sim.max(), pct)
        wachter_last = all(g.xs(pp, level="predictor").valid_sim.idxmin() == "Wachter"
                           for pp in pr.predictor.unique())
        m["PRWachterLeastEverywhere"] = "yes" if wachter_last else "no"

    # ---- cross-model (E8) ----
    pd_, pa_ = C.METRICS / "cf_crossmodel_dssat.csv", C.METRICS / "cf_crossmodel_apsim.csv"
    if pd_.exists() and pa_.exists():
        dd, ap = pd.read_csv(pd_), pd.read_csv(pa_)
        a = dd.dropna(subset=["wofost_gain", "dssat_gain"]); b = ap.dropna(subset=["wofost_gain", "apsim_gain"])
        put("RxDSSAT", np.corrcoef(a.wofost_gain, a.dssat_gain)[0, 1], f2)
        put("RxAPSIM", np.corrcoef(b.wofost_gain, b.apsim_gain)[0, 1], f2)
        da = dd[["inst", "method", "dssat_gain"]].merge(ap[["inst", "method", "apsim_gain"]],
                                                        on=["inst", "method"]).dropna()
        put("RxDA", np.corrcoef(da.dssat_gain, da.apsim_gain)[0, 1], f2)
        put("DSSATcompleted", 1 - dd.dssat_gain.isna().mean(), pct)
        put("APSIMcompleted", 1 - ap.apsim_gain.isna().mean(), pct)
        for tag, x, col in [("DSSAT", dd, "dssat"), ("APSIM", ap, "apsim")]:
            ben = x.groupby("method")[f"{col}_beneficial"].mean()
            put(tag + "benefMinC", ben.reindex(CONSTRAINED).min(), pct)
            put(tag + "benefMaxC", ben.reindex(CONSTRAINED).max(), pct)
            put(tag + "benefRandom", ben.get("Random", np.nan), pct)
            gain = x.groupby("method")[f"{col}_gain"].mean()
            put(tag + "gainNSGA", gain.get("CF-Verify-NSGA2", np.nan) / 1000, f2)
            put(tag + "gainRandom", gain.get("Random", np.nan) / 1000, f2)
        pg = dd.groupby("method").pred_gain.mean()
        put("XPredNSGA", pg.get("CF-Verify-NSGA2", np.nan) / 1000, f2)
        put("XPredRandom", pg.get("Random", np.nan) / 1000, f2)
        dg = dd.groupby("method").dssat_gain.mean(); agm = ap.groupby("method").apsim_gain.mean()
        m["XAllExceed"] = "yes" if all(dg[mm] > pg[mm] and agm[mm] > pg[mm] for mm in pg.index) else "no"
        # sowing date and the cross-model gains: recommendations that sow at least three
        # days earlier against those that leave the sowing date unchanged (all methods)
        put("DSSATgainMOEAD", dg.get("CF-Verify-MOEAD", np.nan) / 1000, f2)
        put("DSSATgainOthersMin", dg.drop("CF-Verify-MOEAD").min() / 1000, f2)
        put("DSSATgainOthersMax", dg.drop("CF-Verify-MOEAD").max() / 1000, f2)
        xs_ = (dd[["inst", "method", "dssat_gain", "wofost_gain"]]
               .merge(ap[["inst", "method", "apsim_gain"]], on=["inst", "method"])
               .merge(rec[["inst", "method", "d_sowing"]], on=["inst", "method"]).dropna())
        early, same = xs_[xs_.d_sowing <= -3], xs_[xs_.d_sowing.abs() < 3]
        put("XEarlyN", len(early), lambda v: f"{int(v)}")
        put("XSameN", len(same), lambda v: f"{int(v)}")
        for tag, col in [("DSSAT", "dssat_gain"), ("WOFOST", "wofost_gain"), ("APSIM", "apsim_gain")]:
            put("XEarly" + tag, early[col].mean() / 1000, f2)
            put("XSame" + tag, same[col].mean() / 1000, f2)
        put("MOEADearlypct", (rec[rec.method == "CF-Verify-MOEAD"].d_sowing <= -3).mean(), pct)
        put("OthersEarlyMaxpct", rec[rec.method != "CF-Verify-MOEAD"].groupby("method").d_sowing
            .apply(lambda s: (s <= -3).mean()).max(), pct)

    # ---- safety margin (E9) ----
    p = C.METRICS / "cf_margin.csv"
    if p.exists():
        mg = pd.read_csv(p).groupby("delta")
        rv = rec[rec.method == "Random"].valid_sim.mean()
        match = None
        for d_, g in mg:
            w = WORDS[int(round(100 * d_))] if int(round(100 * d_)) < len(WORDS) else f"P{int(round(100*d_))}"
            put("Margin" + w + "valsim", g.valid_sim.mean(), pct)
            put("Margin" + w + "valtol", g.valid_sim_tol.mean(), pct)
            put("Margin" + w + "dN", g.d_n.mean(), f0)
            put("Margin" + w + "cost", g.cost.mean(), f0)
            put("Margin" + w + "nsurp", g.n_surplus.mean(), f0)
            if match is None and g.valid_sim.mean() >= rv:
                match = d_
        m["MarginMatchRandom"] = (f"{100*match:.0f}\\%" if match is not None else "none")
        raw["MarginMatchRandom"] = None if match is None else float(match)

    # ---- uncertainty-calibrated margin (E11) ----
    p = C.METRICS / "cf_calibrated.csv"
    if p.exists():
        from scipy.stats import binomtest
        cal = pd.read_csv(p)
        RELW = {50: "Fifty", 70: "Seventy", 80: "Eighty", 90: "Ninety"}
        short = []
        for (mode, rel), g in cal.groupby(["mode", "reliability"]):
            w = "Cal" + mode.capitalize() + RELW[int(round(100 * rel))]
            k, n = int(g.valid_sim.sum()), len(g)
            ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
            put(w + "valsim", g.valid_sim.mean(), pct)
            put(w + "lo", ci.low, pct); put(w + "hi", ci.high, pct)
            put(w + "valtol", g.valid_sim_tol.mean(), pct)
            put(w + "margin", g.margin.mean(), f0)
            put(w + "dN", g.d_n.mean(), f0); put(w + "cost", g.cost.mean(), f0)
            put(w + "nsurp", g.n_surplus.mean(), f0); put(w + "prox", g.proximity.mean(), f3)
            if mode == "global":
                short.append(rel - g.valid_sim.mean())
            inside = ci.low <= rel <= ci.high
            raw[w + "covered"] = float(inside)
        put("CalMaxShortfall", max(short), pct)
        m["CalAllCovered"] = "yes" if all(raw[k] == 1.0 for k in raw if k.endswith("covered")) else "no"

    # ---- anchored recourse + calibration cohort (E12) ----
    p = C.METRICS / "anchored_summary.json"
    if p.exists():
        S = json.load(open(p))
        m["NCOHORT"] = f"{S['n']:,}".replace(",", "{,}")
        put("ErrOffsetShare", S["err_offset_share"], pct)
        put("ErrSD", S["err_sd"], f0); put("ErrOffsetSD", S["err_offset_sd"], f0)
        put("ErrWithinSD", S["err_within_sd"], f0)
        put("CorrFactual", S["corr_e0_e1"], f2)
        put("ValsimUnder", S["valsim_under"], pct); put("ValsimOver", S["valsim_over"], pct)
        put("CohLevelErrSD", S["level_err_sd"], f0); put("CohGainErrSD", S["gain_err_sd"], f0)
        for mode, tag in [("level", "Level"), ("anchored", "Anch")]:
            for k, w in [("base", "Base"), ("50", "Fifty"), ("70", "Seventy"), ("80", "Eighty"), ("90", "Ninety")]:
                r = S[f"{mode}_{k}"]; stem = "Coh" + tag + w
                put(stem + "valsim", r["valsim"], pct)
                put(stem + "lo", r["lo"], pct); put(stem + "hi", r["hi"], pct)        # exact binomial
                put(stem + "clo", r["clo"], pct); put(stem + "chi", r["chi"], pct)    # season-cluster
                put(stem + "margin", r["margin"], f0); put(stem + "dN", r["dN"], f0)
                put(stem + "cost", r["cost"], f0); put(stem + "absgap", r["absgap"], f0)
                put(stem + "seasonmin", r["season_min"], pct); put(stem + "seasonsd", r["season_sd"], pct)
                put(stem + "seasonsdPts", 100 * r["season_sd"], f0)       # in percentage points
                put(stem + "reached", r["reached"], pct)
                m[stem + "seasonminyear"] = str(r["season_min_year"])
                raw[stem + "seasonminyear"] = float(r["season_min_year"])
                put(stem + "sitemin", r["site_min"], pct)
                m[stem + "siteminname"] = r["site_min_name"].rsplit("_", 1)[0].replace("_", " ")
            dev = [100 * (S[f"{mode}_{k}"]["valsim"] - int(k) / 100) for k in ("70", "80", "90")]
            put("Coh" + tag + "MaxDev", max(abs(d_) for d_ in dev), f0)
            put("Coh" + tag + "NinetyExtraN", S[f"{mode}_90"]["dN"] - S[f"{mode}_base"]["dN"], f0)
        # share of instances in which the (raised) threshold could be reached, lowest over all settings
        put("CohReachedMin", min(S[f"{mo}_{k}"]["reached"] for mo in ("level", "anchored")
                                 for k in ("base", "50", "70", "80", "90")), pct)
        put("AnchdNSavingNinety", S["dN_saving_90"], f0)
        put("AnchMarginRatioNinety", S["margin_ratio_90"], f2)
        put("CohBaseP", S["base_mcnemar_p"], pval)

    # ---- how the error of a predicted GAIN grows with the size of the change ----
    # the out-of-season calibration pairs of anchored recourse (run_anchored.gain_scores),
    # binned by the proximity f3 between the two managements of a pair
    p = C.METRICS / "predictor_oof.csv"
    if p.exists():
        oof = pd.read_csv(p)
        dm = CM.master(False)
        if len(oof) == len(dm) and np.allclose(oof.observed.values, dm.yield_kgha.values):
            rng_ = np.array([C.LEVERS[k]["high"] - C.LEVERS[k]["low"] for k in C.LEVER_NAMES], float)
            d_ = dm[["site", "year", "yield_kgha"] + list(C.LEVER_NAMES)].copy()
            d_["pred"] = oof.oof_pred.values
            ge_all, px_all = [], []
            for _, g in d_.groupby(["site", "year"], sort=False):
                obs = g.yield_kgha.values; pr_ = g.pred.values; L_ = g[list(C.LEVER_NAMES)].values / rng_
                q75 = np.quantile(obs, C.CF_TARGET_QUANTILE); med = np.median(obs)
                a = np.where((obs < med) & (q75 - obs > 300))[0]
                if len(a) == 0:
                    continue
                ge = (pr_[None, :] - pr_[a, None]) - (obs[None, :] - obs[a, None])
                px = np.abs(L_[None, :, :] - L_[a, None, :]).mean(axis=2)
                mask = np.ones_like(ge, bool); mask[np.arange(len(a)), a] = False
                ge_all.append(ge[mask]); px_all.append(px[mask])
            ge_all, px_all = np.concatenate(ge_all), np.concatenate(px_all)
            m["GainErrPairs"] = f"{len(ge_all):,}".replace(",", "{,}"); raw["GainErrPairs"] = float(len(ge_all))
            put("GainErrMAE", np.abs(ge_all).mean(), f0)
            put("GainErrMAESmall", np.abs(ge_all[px_all < 0.05]).mean(), f0)
            put("GainErrMAELarge", np.abs(ge_all[px_all >= 0.40]).mean(), f0)

    # ---- method comparison replicated on the cohort (E13) ----
    p = C.METRICS / "cohort_summary.json"
    if p.exists():
        S = json.load(open(p))
        for meth, stem in STEM.items():
            if meth not in S:
                continue
            r = S[meth]; st = "CohM" + stem
            put(st + "valmod", r["valmod"], pct); put(st + "valsim", r["valsim"], pct)
            put(st + "clo", r["clo"], pct); put(st + "chi", r["chi"], pct)
            put(st + "dN", r["dN"], f0); put(st + "prox", r["prox"], f3)
            put(st + "cost", r["cost"], f0); put(st + "nsurp", r["nsurp"], f0)
            put(st + "gap", r["gap"], f0); put(st + "gapLo", r["gap_lo"], f0); put(st + "gapHi", r["gap_hi"], f0)
            put(st + "absgap", r["absgap"], f0); put(st + "plausviol", r["plausviol"], pct)
            put(st + "rank", S["ranks"].get(meth, float("nan")), f2)
            put(st + "over", r["over_med"], f0)
            put(st + "valtol", r["valtol"], pct); put(st + "gain", r["gain"], f0)
            put(st + "missMed", r["miss_med"], f0); put(st + "failTol", r["fail_tol"], pct)
            if "diff" in r:
                put(st + "diff", 100 * r["diff"], sg1)                    # signed, for math mode
                put(st + "diffAbs", abs(100 * r["diff"]), f1)
                put(st + "diffLo", 100 * r["diff_lo"], sg1); put(st + "diffHi", 100 * r["diff_hi"], sg1)
                put(st + "P", r["p_holm"], pval)
        put("CohNSGAmissMed", S["CF-Verify-NSGA2"]["miss_med"], f0)
        put("CohValsimMinAll", S["valsim_min_all"], pct); put("CohValsimMaxAll", S["valsim_max_all"], pct)
        put("CohValsimMinGuided", S["valsim_min_guided"], pct)
        put("CohValsimMaxGuided", S["valsim_max_guided"], pct)
        put("CohValmodMinOpt", S["valmod_min_conv"], pct)
        put("CohMaxAbsDiffGuided", 100 * S["max_abs_diff_guided"], f0)
        put("CohRandomGapGuided", 100 * S["random_gap_guided"], f0)
        put("CohGapMinGuided", S["gap_min_guided"], f0); put("CohGapMaxGuided", S["gap_max_guided"], f0)
        put("CohAbsGapMinGuided", S["absgap_min_guided"], f0); put("CohAbsGapMaxGuided", S["absgap_max_guided"], f0)
        put("CohCD", S["cd"], f2)

    # ---- check against measured yields (E14) ----
    # prefixes: Fw = Broadbalk winter wheat, Fm = PRNT maize (nitrogen at planting),
    # Fs = PRNT maize, split application (sensitivity). Targets: A, B, C = the three rate-based
    # targets in order of decreasing slack (A = ample slack), Q = the benchmark rule (Q75).
    p = C.METRICS / "field_summary.json"
    if p.exists():
        S = json.load(open(p))
        LV = [("base", "Base"), ("70", "Seventy"), ("80", "Eighty"), ("90", "Ninety")]
        base_all, adv = [], []
        for name, pre in [("broadbalk", "Fw"), ("ransom", "Fm"), ("ransom_split", "Fs")]:
            if name not in S:
                continue
            D = S[name]
            m[pre + "Nplots"] = f"{D['n_plots']:,}".replace(",", "{,}"); raw[pre + "Nplots"] = float(D["n_plots"])
            m[pre + "Nunits"] = str(D["n_units"]); m[pre + "Ngroups"] = str(D["n_groups"])
            m[pre + "Nrates"] = WORDS[len(D["rates"])].lower(); m[pre + "RateMax"] = str(max(D["rates"]))
            m[pre + "YearLo"] = str(D["years"][0]); m[pre + "YearHi"] = str(D["years"][1])
            put(pre + "Rtwo", D["r2"], f2); put(pre + "RtwoBetween", D["r2_between"], f2)
            put(pre + "RtwoWithin", D["r2_within"], f2); put(pre + "RMSE", D["rmse"], f0)
            put(pre + "OffsetShare", D["err_offset_share"], pct); put(pre + "FitSD", D["fit_resid_sd"], f0)
            rate_based = sorted([t for t in D["targets"] if t != "q75"], key=lambda t: -D["T"][t]["slack"])
            tags = list(zip(rate_based, "ABC")) + [("q75", "Q")]
            if pre == "Fs":
                tags = tags[:1]
            for rule, tg in tags:
                R = D["T"][rule]; st = pre + tg
                put(st + "slack", R["slack"], f0); m[st + "n"] = str(R["n"]); raw[st + "n"] = float(R["n"])
                if R["rate"] is not None:
                    m[st + "rate"] = str(R["rate"])
                put(st + "under", R["under"], pct); put(st + "over", R["over"], pct)
                for mode, tag in [("level", "Level"), ("anchored", "Anch")]:
                    for k, w in LV:
                        r = R[mode][k]; s2 = st + tag + w
                        put(s2 + "rel", r["rel"], pct); put(s2 + "clo", r["clo"], pct); put(s2 + "chi", r["chi"], pct)
                        put(s2 + "share", r["share"], pct); put(s2 + "margin", r["margin"], f0)
                        put(s2 + "dN", r["dN"], f0)
                    for k, w in LV[1:]:
                        r = R["dec"][mode][k]; s2 = st + "Dec" + tag + w
                        put(s2 + "rel", r["rel"], pct); put(s2 + "share", r["share"], pct)
                        put(s2 + "abstain", r["abstain"], pct)
                if pre != "Fs":
                    base_all.append(R["level"]["base"]["rel"])
                    adv += [100 * (R["anchored"][k]["rel"] - R["level"][k]["rel"]) for k in ("70", "80", "90")]
            if "T_raw" in D:                       # raw (unfitted) referee, benchmark target
                R = D["T_raw"]["q75"]
                for mode, tag in [("level", "Level"), ("anchored", "Anch")]:
                    for k, w in LV:
                        put(pre + "RawQ" + tag + w + "rel", R[mode][k]["rel"], pct)
                        put(pre + "RawQ" + tag + w + "share", R[mode][k]["share"], pct)
        put("FieldBaseMin", min(base_all), pct); put("FieldBaseMax", max(base_all), pct)
        # decision-level calibration: largest certified share for the two targets nearest the plateau
        tight = []
        for name in ("broadbalk", "ransom"):
            D = S[name]
            for rule in sorted(D["targets"], key=lambda t: D["T"][t]["slack"])[:2]:
                tight += [D["T"][rule]["dec"][mo][k]["share"] for mo in ("level", "anchored") for k in ("70", "80", "90")]
        put("FieldDecTightMaxShare", max(tight), pct)
        put("FieldAnchMinAdv", min(adv), f0); put("FieldAnchMaxAdv", max(adv), f0)
        m["FieldNcomparisons"] = str(len(adv)); raw["FieldNcomparisons"] = float(len(adv))

    # ---- seed stability (E10) ----
    seeds = [C.METRICS / "cf_records.csv"] + [C.METRICS / f"cf_records_seed{k}.csv" for k in range(1, C.N_SEEDS)]
    seeds = [s for s in seeds if s.exists()]
    if len(seeds) > 1:
        vals = pd.concat([pd.read_csv(s).groupby("method").valid_sim.mean() for s in seeds],
                         axis=1, keys=range(len(seeds)))      # one uniquely named column per seed
        put("SeedValsimMaxRange", (vals.max(axis=1) - vals.min(axis=1)).max(), lambda v: f"{100*v:.0f}")   # percentage points
        ranks_same = all(list(vals[c].sort_values().index) == list(vals.iloc[:, 0].sort_values().index)
                         for c in vals.columns)
        m["SeedRankingStable"] = "yes" if ranks_same else "no"

    # ---- write ----
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    lines.append(ABSTRACT)
    out.write_text("\n".join(lines) + "\n")
    json.dump({"tex": m, "raw": raw}, open(C.METRICS / "numbers.json", "w"), indent=1)
    print("Wrote", out, f"({len(m)} macros)")


# Abstract: every number is a macro; its statements are re-tested by check_claims.py.
ABSTRACT = (
    r"\newcommand{\ABSTRACTTEXT}{"
    r"Machine-learning models predict crop yield accurately, but a prediction does not tell a "
    r"grower \emph{what to change}. Algorithmic recourse seeks the smallest feasible change of "
    r"management that reaches a target yield, but is usually judged by the model that proposes it. "
    r"We introduce CF-Verify, which generates agronomically constrained recourse "
    r"(sowing date, nitrogen, irrigation) by multi-objective evolutionary optimisation and verifies "
    r"every recommendation in process-based crop models. For \NCOHORT{} low-yielding fields drawn "
    r"from \NROWS{} simulated winter-wheat field-seasons, a predictor that never saw the advised "
    r"season ($R^2=\RtwoLOYO{}$) rated nearly all recommendations as successful (at least "
    r"\CohValmodMinOpt{} for seven of eight methods), yet only about half "
    r"(\CohValsimMinGuided{}--\CohValsimMaxGuided{} across the seven model-guided methods) reached "
    r"the target in WOFOST. "
    r"The predictor was not biased: minimal-change recourse lands on the target boundary, where "
    r"unbiased errors decide success. Plausibility constraints, extra objectives and the choice of "
    r"optimiser did not make recourse reliable. A conformal safety margin, calibrated on "
    r"out-of-season errors, let the reliability be chosen in advance (nominal 90\%: "
    r"\CohLevelNinetyvalsim{} achieved). Because \ErrOffsetShare{} of the error variance is an "
    r"offset shared by the fields of a site and season, anchoring the counterfactual on the field's observed yield "
    r"achieved \CohAnchNinetyvalsim{} with half the margin. In DSSAT and APSIM, "
    r"\DSSATbenefMinC{}--\DSSATbenefMaxC{} and \APSIMbenefMinC{}--\APSIMbenefMaxC{} of the "
    r"recommendations raised yield. Measured yields from two nitrogen-rate experiments (Broadbalk "
    r"winter wheat, \FwNgroups{} seasons; US maize trials, \FmNgroups{} site-years) confirmed these "
    r"findings for targets well below the yield plateau: without a margin \FwALevelBaserel{} and "
    r"\FmALevelBaserel{} of the advice succeeded, and anchored 90\% margins achieved "
    r"\FwAAnchNinetyrel{} and \FmAAnchNinetyrel{} for the \FwAAnchNinetyshare{} and "
    r"\FmAAnchNinetyshare{} of plots that could be advised. Near the yield plateau, advice could be "
    r"issued for few fields and its reliability fell below nominal. Recourse should be verified, "
    r"anchored on the field's observed yield, given a margin sized by the predictor's uncertainty, "
    r"and withheld when the target is out of reach.}"
)


if __name__ == "__main__":
    run()
