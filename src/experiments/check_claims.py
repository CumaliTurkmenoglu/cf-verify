"""
Re-test every QUALITATIVE claim of the manuscript against the current results and
write results/claims_report.md (PASS / FAIL / INFO with the values behind each
verdict). Numbers in the text are macros (numbers.tex) and cannot drift; this
script guards the WORDS around them ("not significantly different", "rarely
binds", "within the confidence interval", ...). A FAIL means the sentence(s) at
'where' must be rewritten to match the results -- never the other way round.
"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from .. import config as C

OUT = C.RESULTS / "claims_report.md"
GUIDED = ["CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD", "MOC", "Wachter",
          "Ours-noPlaus", "Ours-noEnv"]


def run():
    J = json.load(open(C.METRICS / "numbers.json"))
    n, T = J["raw"], J["tex"]
    g = lambda k: n.get(k)
    rec = pd.read_csv(C.METRICS / "cf_records.csv")
    by = rec.groupby("method")
    vs, vm = by.valid_sim.mean(), by.valid_model.mean()
    rows = []

    def claim(cid, text, where, ok, detail):
        rows.append((cid, "INFO" if ok is None else ("PASS" if ok else "FAIL"), text, where, detail))

    conv = [m for m in vs.index if m != "CF-Verify-NSGA3"]
    # ---------------- predictor ----------------
    cv = pd.read_csv(C.METRICS / "predictor_cv.csv")
    spread = {f: cv[cv.cv == f].R2.max() - cv[cv.cv == f].R2.min() for f in ("LOYO", "LOSO")}
    claim("P1", "The four learners are within 0.05 R2 of each other under LOYO and LOSO", "4.1",
          bool(max(spread.values()) <= 0.05), f"spread LOYO {spread['LOYO']:.3f}, LOSO {spread['LOSO']:.3f}")
    claim("P2", "Generalising to an unseen site is harder than to an unseen season", "4.1",
          bool(g("RtwoLOSO") < g("RtwoLOYO")), f"LOSO {g('RtwoLOSO'):.3f} < LOYO {g('RtwoLOYO'):.3f}")
    # ---------------- Q1 ----------------
    claim("V1", "Model-validity >=95% for every method except NSGA-III ('~100%' in highlights)",
          "Abstract; Highlights; 1; 4.2; 5; 6", bool(vm[conv].min() >= 0.95), f"min {vm[conv].min():.2f}")
    claim("V2", "Simulator-validity is roughly half of model-validity for every converged model-guided method",
          "Fig. 3 caption; 4.2", bool(all(0.3 <= vs[m] / vm[m] <= 0.7 for m in conv if m != "Random")),
          ", ".join(f"{m}: {vs[m]/vm[m]:.2f}" for m in conv if m != "Random"))
    claim("V3", "NSGA-III converges poorly (model-validity < 50%)", "4.2", bool(vm["CF-Verify-NSGA3"] < 0.5),
          f"{vm['CF-Verify-NSGA3']:.2f}")
    claim("V4", "The predictor is not systematically biased: bootstrap CI of the mean gap contains 0 for every model-guided method",
          "Abstract; 1; 4.2; 5", T.get("GapCIZeroAllGuided") == "yes", f"flag={T.get('GapCIZeroAllGuided')}")
    claim("V5", "Random's mean verification gap is as close to zero as the model-guided methods' (CI contains 0, |gap| <= 60)",
          "Supp. S2", bool(g("RandomgapLo") <= 0 <= g("RandomgapHi") and abs(g("Randomvergap")) <= 60),
          f"gap {g('Randomvergap'):.0f}, CI [{g('RandomgapLo'):.0f}, {g('RandomgapHi'):.0f}]")
    px, dnm, ovr = by.proximity.mean(), by.d_n.mean(), (rec.pred_yield - rec.y_target).groupby(rec.method).median()
    claim("V6", "Second set: Random has the highest validity@sim and the largest median predicted overshoot, with changes only "
          "slightly larger than NSGA-II's (proximity within 0.05, added N within 10 kg/ha, cost within $10)", "Supp. S2",
          bool(vs.idxmax() == "Random" and ovr.idxmax() == "Random"
               and 0 <= px["Random"] - px["CF-Verify-NSGA2"] <= 0.05 and 0 <= dnm["Random"] - dnm["CF-Verify-NSGA2"] <= 10
               and 0 <= by.cost.mean()["Random"] - by.cost.mean()["CF-Verify-NSGA2"] <= 10),
          f"valsim {vs['Random']:.2f}; overshoot {ovr['Random']:.0f} vs {ovr['CF-Verify-NSGA2']:.0f}; prox {px['Random']:.3f} vs "
          f"{px['CF-Verify-NSGA2']:.3f}; dN {dnm['Random']:.0f} vs {dnm['CF-Verify-NSGA2']:.0f}")
    claim("V7", "Failures are moderate: median miss < 10% of the mean target", "4.2",
          bool(g("NSGAmissMed") < 0.10 * rec.y_target.mean()), f"median miss {g('NSGAmissMed'):.0f} kg/ha")
    ALLM = GUIDED + ["Random"]
    claim("V8", "Realised gains scatter on both sides of the predicted gains for every method (10-90% above the 1:1 line)", "Supp. S2",
          bool(all(0.1 <= (rec[rec.method == m].sim_gain > rec[rec.method == m].pred_gain).mean() <= 0.9 for m in ALLM)),
          ", ".join(f"{m}: {(rec[rec.method == m].sim_gain > rec[rec.method == m].pred_gain).mean():.2f}" for m in ALLM))
    claim("V10", "MOEA/D is the slowest generator; NSGA-II the fastest of the three EMO generators", "4.2",
          bool(g("MOEADruntime") > g("NSGAthreeruntime") > g("NSGAruntime")),
          f"NSGA2 {g('NSGAruntime')}, NSGA3 {g('NSGAthreeruntime')}, MOEA/D {g('MOEADruntime')} s")
    # ---------------- Q2 ----------------
    fr = pd.read_csv(C.METRICS / "friedman.csv")
    claim("D1", "Friedman rejects equal performance on every metric", "4.3; Table 3",
          bool((fr.pvalue < 0.05).all()), ", ".join(f"{r.metric}: {r.pvalue:.2g}" for r in fr.itertuples()))
    rk = {f.stem.replace("ranks_", ""): pd.read_csv(f, index_col=0)["mean_rank"]
          for f in C.METRICS.glob("ranks_*.csv")}
    claim("D2", "Random ranks first on validity and realised gain, last on cost and N surplus; MOEA/D makes the largest changes",
          "Supp. S3", bool(rk["valid_sim"].idxmin() == "Random" and rk["sim_gain"].idxmin() == "Random"
                           and all(rk[k].idxmax() == "Random" for k in ("cost", "n_surplus"))
                           and rk["proximity"].idxmax() == "CF-Verify-MOEAD"), "")
    claim("D3", "Wachter has the best proximity rank; MOEA/D and NSGA-III the two best cost and N-surplus ranks", "4.3",
          bool(rk["proximity"].idxmin() == "Wachter"
               and set(rk["cost"].nsmallest(2).index) == {"CF-Verify-MOEAD", "CF-Verify-NSGA3"}
               and set(rk["n_surplus"].nsmallest(2).index) == {"CF-Verify-MOEAD", "CF-Verify-NSGA3"}),
          f"best prox {rk['proximity'].idxmin()}; cost top2 {list(rk['cost'].nsmallest(2).index)}")
    dn = by.d_n.mean()
    claim("D4", "MOEA/D and NSGA-III change the nitrogen rate least", "4.3",
          bool(set(dn.nsmallest(2).index) == {"CF-Verify-MOEAD", "CF-Verify-NSGA3"}), dict(dn.round(0)))
    rv = rk["valid_sim"]; cd = g("CDvalsim")
    claim("D5", "CD diagram: the mean ranks of all eight methods lie within one CD (the rank test separates no method)", "Supp. S3",
          bool(rv.max() - rv.min() < cd), f"span {rv.max()-rv.min():.2f} (Random {rv['Random']:.2f}), CD {cd:.2f}")
    pt = pd.read_csv(C.METRICS / "paired_tests.csv")
    pv = pt[pt.metric == "valid_sim"].set_index("vs").p_holm
    claim("D6", "McNemar: NSGA2 differs from Random but from no other model-guided method", "4.3",
          bool(pv["Random"] < 0.05 and (pv.drop("Random") >= 0.05).all()), dict(pv.round(3)))
    claim("D7", "-plaus: validity essentially unchanged (<=5 pts) and |gap| not significantly different", "4.3; 5; 6",
          bool(abs(vs["CF-Verify-NSGA2"] - vs["Ours-noPlaus"]) <= 0.05 and g("PAbsGapNoPlaus") >= 0.05),
          f"valsim {vs['CF-Verify-NSGA2']:.2f} vs {vs['Ours-noPlaus']:.2f}; |gap| p={g('PAbsGapNoPlaus'):.3f}")
    pvio = by.plaus_viol.mean()
    claim("D8", "Second set: the plausibility constraint rarely binds (<=10% outside for every method without the constraint, "
          "Random included)", "Supp. S2", bool(pvio[["Ours-noPlaus", "MOC", "Wachter", "Random"]].max() <= 0.10), dict(pvio.round(2)))
    cst, nsp = by.cost.mean(), by.n_surplus.mean()
    claim("D9", "-env leaves validity, cost and N surplus almost unchanged (<=5 pts, <=$5, <=5 kg)", "4.3; 5",
          bool(abs(vs["Ours-noEnv"] - vs["CF-Verify-NSGA2"]) <= 0.05 and abs(cst["Ours-noEnv"] - cst["CF-Verify-NSGA2"]) <= 5
               and abs(nsp["Ours-noEnv"] - nsp["CF-Verify-NSGA2"]) <= 5),
          f"valsim {vs['Ours-noEnv']:.2f}/{vs['CF-Verify-NSGA2']:.2f}, cost {cst['Ours-noEnv']:.0f}/{cst['CF-Verify-NSGA2']:.0f}")
    claim("D10", "Hypervolume: NSGA2, -plaus and NSGA-III fronts dominate MOEA/D and Random", "4.3; 5",
          bool(min(g("NSGAhv"), g("NoPlaushv"), g("NSGAthreehv")) > max(g("MOEADhv"), g("Randomhv"))),
          f"{g('NSGAhv'):.3f}, {g('NoPlaushv'):.3f}, {g('NSGAthreehv'):.3f} vs {g('MOEADhv'):.3f}, {g('Randomhv'):.3f}")
    seeds = [C.METRICS / "cf_records.csv"] + [C.METRICS / f"cf_records_seed{k}.csv" for k in range(1, C.N_SEEDS)]
    vals = pd.concat([pd.read_csv(s).groupby("method").valid_sim.mean() for s in seeds if s.exists()], axis=1)
    claim("D11", "Across seeds Random is always the most valid; the order of guided methods changes", "4.3; Table 5",
          bool((vals.idxmax() == "Random").all() and T.get("SeedRankingStable") == "no"),
          f"argmax per seed {list(vals.idxmax())}; ranking stable: {T.get('SeedRankingStable')}")
    # ---------------- predictor robustness ----------------
    pr = pd.read_csv(C.METRICS / "predictor_robustness.csv")
    gp = pr.groupby(["predictor", "method"])[["valid_model", "valid_sim", "verification_gap"]].mean()
    signs = np.sign(gp.drop("Random", level="method").verification_gap)
    claim("R1", "Every predictor: model-validity >=0.9, guided sim-validity <=0.6, gaps of both signs, Random highest",
          "4.4", bool(gp.valid_model.min() >= 0.9 and gp.drop("Random", level="method").valid_sim.max() <= 0.6
                      and (signs > 0).any() and (signs < 0).any()
                      and all(gp.xs(p_, level="predictor").valid_sim.idxmax() == "Random" for p_ in pr.predictor.unique())),
          f"min val@mod {gp.valid_model.min():.2f}; max guided val@sim {gp.drop('Random', level='method').valid_sim.max():.2f}")
    # ---------------- Q3a margins ----------------
    mg = pd.read_csv(C.METRICS / "cf_margin.csv").groupby("delta").valid_sim.mean()
    claim("M1", "Fixed margin raises validity steadily (monotone in delta)", "4.5",
          bool(mg.is_monotonic_increasing), dict(mg.round(2)))
    cal = pd.read_csv(C.METRICS / "cf_calibrated.csv")
    cg = cal[cal["mode"] == "global"].groupby("reliability").valid_sim.mean()
    cs = cal[cal["mode"] == "site"].groupby("reliability").valid_sim.mean()
    claim("M2", "Every nominal reliability lies inside the 95% CI of the achieved one", "Abstract; 4.5; 5; Fig. 10",
          T.get("CalAllCovered") == "yes", f"flag={T.get('CalAllCovered')}")
    claim("M3", "Small, consistent shortfall: achieved <= nominal at every global level, by <= 10 pts", "4.5; 5",
          bool(all(cg[r] <= r + 1e-9 for r in cg.index) and max(r - cg[r] for r in cg.index) <= 0.10), dict(cg.round(2)))
    claim("M4", "The 50% calibrated margin is essentially no margin (|margin| < 50 kg/ha)", "4.5",
          bool(abs(g("CalGlobalFiftymargin")) < 50), f"{g('CalGlobalFiftymargin'):.0f} kg/ha")
    claim("M5", "Site-conditional calibration is not better than global (mean achieved)", "4.5; 5",
          bool(cs.mean() <= cg.mean() + 1e-9), f"site {cs.mean():.3f} vs global {cg.mean():.3f}")
    claim("M6", "Calibrated margins at 70/80/90% are more reliable than every method without a margin, Random included", "4.4; Supp. S6",
          bool(min(cg[r] for r in cg.index if r >= 0.69) > vs.max()),
          f"calibrated {dict(cg.round(2))} vs best unmargined {vs.max():.2f} ({vs.idxmax()})")
    # ---------------- cohort replication (E13) and anchored recourse (E12) ----------------
    import os
    pc, pa = C.METRICS / "cohort_summary.json", C.METRICS / "anchored_summary.json"
    if pc.exists():
        K = json.load(open(pc))
        conv_c = [m_ for m_ in GUIDED if m_ != "CF-Verify-NSGA3"]
        claim("K1", "Cohort: model-validity >=95% (rounded) for every converged method", "Abstract; 1; 4.2; 5; 6",
              bool(K["valmod_min_conv"] >= 0.945), f"min {K['valmod_min_conv']:.3f}")
        claim("K2", "Cohort: 'about half' -- simulator-validity of every model-guided method between 40% and 65%",
              "Abstract; Highlights; 1; 4.2; 5; 6", bool(0.40 <= K["valsim_min_guided"] and K["valsim_max_guided"] <= 0.65),
              f"{K['valsim_min_guided']:.2f}-{K['valsim_max_guided']:.2f}")
        claim("K3", "Cohort: main-instance estimates lie at the lower end of the cohort range (NSGA2 main <= cohort)", "4.2",
              bool(vs["CF-Verify-NSGA2"] <= K["CF-Verify-NSGA2"]["valsim"]),
              f"main {vs['CF-Verify-NSGA2']:.2f} vs cohort {K['CF-Verify-NSGA2']['valsim']:.2f}")
        claim("K4", "Cohort: mean verification gap of every converged model-guided method within +-60 kg/ha", "4.2; 4.3",
              bool(all(abs(K[m_]["gap"]) <= 60 for m_ in conv_c)), ", ".join(f"{m_}: {K[m_]['gap']:+.0f}" for m_ in conv_c))
        claim("K5", "Cohort: Random is the most reliable method without a margin (significantly above NSGA-II) and has the largest "
              "median overshoot, for only slightly larger changes (added N within 10 kg/ha, cost within $10 of NSGA-II)", "4.2; 4.3; 5",
              bool(all(K["Random"]["valsim"] > K[m_]["valsim"] and K["Random"]["over_med"] > K[m_]["over_med"] for m_ in GUIDED)
                   and K["Random"]["p_holm"] < 0.05 and K["Random"]["diff_lo"] > 0
                   and 0 <= K["Random"]["dN"] - K["CF-Verify-NSGA2"]["dN"] <= 10
                   and 0 <= K["Random"]["cost"] - K["CF-Verify-NSGA2"]["cost"] <= 10),
              f"Random {K['Random']['valsim']:.3f} (diff {100*K['Random']['diff']:+.1f}), overshoot {K['Random']['over_med']:.0f}, "
              f"dN {K['Random']['dN']:.0f} vs {K['CF-Verify-NSGA2']['dN']:.0f}")
        claim("K6", "Cohort: plausibility has no effect (|diff| <= 2 points, not significant)", "1; 4.3; 5; 6",
              bool(abs(K["Ours-noPlaus"]["diff"]) <= 0.02 and K["Ours-noPlaus"]["p_holm"] >= 0.05),
              f"{100*K['Ours-noPlaus']['diff']:+.1f} points, p={K['Ours-noPlaus']['p_holm']:.3f}")
        claim("K6b", "Cohort: -env and Wachter significantly lower, MOC significantly higher, MOEA/D not significant; all within 5 points",
              "Highlights; 1; 4.3; 5",
              bool(K["Ours-noEnv"]["diff"] < 0 and K["Ours-noEnv"]["p_holm"] < 0.05 and K["Wachter"]["diff"] < 0
                   and K["Wachter"]["p_holm"] < 0.05 and K["MOC"]["diff"] > 0 and K["MOC"]["p_holm"] < 0.05
                   and K["CF-Verify-MOEAD"]["p_holm"] >= 0.05
                   and max(abs(K[m_]["diff"]) for m_ in ["Ours-noPlaus", "Ours-noEnv", "MOC", "Wachter", "CF-Verify-MOEAD"]) < 0.05),
              ", ".join(f"{m_}: {100*K[m_]['diff']:+.1f} (p={K[m_]['p_holm']:.2g})"
                        for m_ in ["Ours-noPlaus", "Ours-noEnv", "MOC", "Wachter", "CF-Verify-MOEAD"]))
        seq = ["Wachter", "Ours-noEnv", "CF-Verify-NSGA2", "MOC", "Random"]
        claim("K6c", "Cohort: reliability follows the median predicted overshoot (Wachter < -env < NSGA-II < MOC < Random on both)", "4.3; 5",
              bool(all(K[seq[i]]["over_med"] < K[seq[i+1]]["over_med"] and K[seq[i]]["valsim"] < K[seq[i+1]]["valsim"]
                       for i in range(len(seq) - 1))),
              ", ".join(f"{m_}: {K[m_]['over_med']:.0f} kg -> {K[m_]['valsim']:.3f}" for m_ in seq))
        claim("K6d", "Cohort: NSGA-III (poorly converged) is clearly lower than NSGA-II (> 5 points, significant)", "4.3",
              bool(K["CF-Verify-NSGA3"]["diff"] < -0.05 and K["CF-Verify-NSGA3"]["p_holm"] < 0.05),
              f"{100*K['CF-Verify-NSGA3']['diff']:+.1f}")
        claim("K7", "Cohort: the plausibility constraint rarely binds (<=10% outside for -plaus, MOC, Wachter and Random)", "4.3; 5",
              bool(max(K[m_]["plausviol"] for m_ in ["Ours-noPlaus", "MOC", "Wachter", "Random"]) <= 0.10),
              ", ".join(f"{m_}: {K[m_]['plausviol']:.2f}" for m_ in ["Ours-noPlaus", "MOC", "Wachter", "Random"]))
        claim("K8", "Cohort: misses are moderate (median miss of failed NSGA-II advice < 10% of the mean target; >=60% within 2%)",
              "4.2", bool(K["CF-Verify-NSGA2"]["miss_med"] < 0.10 * rec.y_target.mean() and K["CF-Verify-NSGA2"]["valtol"] >= 0.60),
              f"median miss {K['CF-Verify-NSGA2']['miss_med']:.0f} kg/ha; within 2%: {K['CF-Verify-NSGA2']['valtol']:.2f}")
    if pa.exists():
        A = json.load(open(pa))
        claim("N1", "Most of the out-of-season error variance (>=70%) is a site-season offset", "4.2; 5",
              bool(A["err_offset_share"] >= 0.70), f"{A['err_offset_share']:.2f}")
        claim("N2", "The error at the recommendation is almost the error at the factual management (r >= 0.8)", "4.2; Fig. factual",
              bool(A["corr_e0_e1"] >= 0.8), f"r={A['corr_e0_e1']:.2f}")
        if pc.exists():
            claim("N0", "Cohort: every calibrated margin at 70/80/90% (level-based or anchored) is more reliable than any "
                  "method without a margin, Random included", "4.3; 4.4",
                  bool(min(A[f"{mo}_{k}"]["valsim"] for mo in ("level", "anchored") for k in ("70", "80", "90")) > K["valsim_max_all"]),
                  f"lowest margined {min(A[f'{mo}_{k}']['valsim'] for mo in ('level', 'anchored') for k in ('70', '80', '90')):.3f} "
                  f"vs best unmargined {K['valsim_max_all']:.3f}")
        if g("GainErrMAESmall") is not None:
            claim("N2b", "The error of a predicted gain grows with the size of the change (MAE for proximity >= 0.40 at least "
                  "twice that for proximity < 0.05)", "5",
                  bool(g("GainErrMAELarge") >= 2 * g("GainErrMAESmall")),
                  f"{g('GainErrMAESmall'):.0f} -> {g('GainErrMAELarge'):.0f} kg/ha over {g('GainErrPairs'):.0f} pairs")
        claim("N3", "Success almost always where the factual yield is under-predicted (>=80%), rarely where over-predicted (<=30%)",
              "4.2; Fig. factual", bool(A["valsim_under"] >= 0.80 and A["valsim_over"] <= 0.30),
              f"{A['valsim_under']:.2f} vs {A['valsim_over']:.2f}")
        lv = {k: A[f"level_{k}"] for k in ("base", "50", "70", "80", "90")}
        an = {k: A[f"anchored_{k}"] for k in ("base", "50", "70", "80", "90")}
        claim("N4", "Anchoring alone: a small gain (0-10 pts over level-based, McNemar p<0.05) that leaves both below 70%", "4.6",
              bool(0 < an["base"]["valsim"] - lv["base"]["valsim"] <= 0.10 and A["base_mcnemar_p"] < 0.05
                   and max(an["base"]["valsim"], lv["base"]["valsim"]) < 0.70),
              f"level {lv['base']['valsim']:.3f}, anchored {an['base']['valsim']:.3f}, p={A['base_mcnemar_p']:.3g}")
        inside = all(lv[k]["clo"] <= int(k) / 100 <= lv[k]["chi"] for k in ("70", "80", "90"))
        claim("N5", "Level-based: every nominal level (70/80/90) lies inside the season-cluster CI of the achieved reliability",
              "4.6; Fig. anchored", bool(inside),
              "; ".join(f"{k}: {lv[k]['valsim']:.3f} [{lv[k]['clo']:.3f},{lv[k]['chi']:.3f}]" for k in ("70", "80", "90")))
        over = [an[k]["valsim"] - int(k) / 100 for k in ("70", "80", "90")]
        claim("N5b", "Anchored: mildly conservative -- achieved >= nominal at 70/80/90, by at most 8 points", "4.6; 5",
              bool(min(over) >= 0 and max(over) <= 0.08), ", ".join(f"{100*o:+.1f}" for o in over))
        short = max(int(k) / 100 - d[k]["valsim"] for d in (lv, an) for k in ("70", "80", "90"))
        claim("N6", "No systematic shortfall: achieved reliability at most 3 points below nominal at 70/80/90", "4.6; 5",
              bool(short <= 0.03), f"largest shortfall {100*short:.1f} points")
        claim("N7", "Level-based: achieved within 5 points of nominal at 70/80/90", "4.6; 5",
              bool(max(abs(int(k) / 100 - lv[k]["valsim"]) for k in ("70", "80", "90")) <= 0.05), "")
        claim("N8", "Anchored margin roughly half the level margin at 90% (ratio 0.35-0.65) and less nitrogen at 70/80/90", "4.6; 5; 6",
              bool(0.35 <= A["margin_ratio_90"] <= 0.65 and all(an[k]["dN"] < lv[k]["dN"] for k in ("70", "80", "90"))),
              f"ratio {A['margin_ratio_90']:.2f}; dN level/anchored at 90: {lv['90']['dN']:.0f}/{an['90']['dN']:.0f}")
        claim("N9", "Gain error much smaller than level error at the recommendations (SD ratio <= 0.6)", "4.6",
              bool(A["gain_err_sd"] <= 0.6 * A["level_err_sd"]), f"{A['gain_err_sd']:.0f} vs {A['level_err_sd']:.0f}")
        claim("N10", "Level-based recourse collapses in 2003 (lowest season at 90% is 2003; <=10% without a margin)", "4.6; 5",
              bool(lv["90"]["season_min_year"] == 2003 and lv["base"]["season_min"] <= 0.10),
              f"90%: {lv['90']['season_min']:.2f} in {lv['90']['season_min_year']}; base min {lv['base']['season_min']:.2f}")
        claim("N11", "Anchored recourse is more even over seasons at 90%: higher lowest season and smaller between-season SD", "4.6; 5",
              bool(an["90"]["season_min"] > lv["90"]["season_min"] and an["90"]["season_sd"] < lv["90"]["season_sd"]),
              f"min {an['90']['season_min']:.2f} vs {lv['90']['season_min']:.2f}; SD {an['90']['season_sd']:.3f} vs {lv['90']['season_sd']:.3f}")

        claim("N12", "The lowest season of anchored recourse at 90% is also 2003", "5",
              bool(an["90"]["season_min_year"] == 2003), f"{an['90']['season_min_year']}")
        claim("N13", "The lowest site at 90% is the same for level-based and anchored recourse, anchored higher", "4.6",
              bool(an["90"]["site_min_name"] == lv["90"]["site_min_name"] and an["90"]["site_min"] > lv["90"]["site_min"]),
              f"{lv['90']['site_min_name']}: {lv['90']['site_min']:.2f} vs {an['90']['site_min']:.2f}")
        xl = lv["90"]["dN"] - lv["base"]["dN"]; xa = an["90"]["dN"] - an["base"]["dN"]
        claim("N14", "Nitrogen spent on reliability at 90% roughly halved by anchoring (ratio <= 0.65), reliability no lower", "4.6; 5; 6",
              bool(xa <= 0.65 * xl and an["90"]["valsim"] >= lv["90"]["valsim"]), f"{xl:.1f} -> {xa:.1f} kg/ha")

    # ---------------- Q3b robust ----------------
    claim("B1", "Robust (mean and CVaR) beat nominal in the held-out season (McNemar p<0.05 for CVaR)", "Abstract; Highlights; 4.6; 5; 6",
          bool(g("RobCVaRHeld") > g("RobNominalHeld") and g("RobMeanHeld") > g("RobNominalHeld") and g("RobHeldP") < 0.05),
          f"{g('RobNominalHeld'):.2f} -> {g('RobMeanHeld'):.2f}/{g('RobCVaRHeld'):.2f}, p={g('RobHeldP'):.3g}")
    claim("B2", "Robust raises all-season reliability and worst-season yield", "4.6; Fig. 11",
          bool(g("RobCVaR") > g("RobNominal") and g("RobMean") > g("RobNominal") and g("RobCVaRWorst") > g("RobNominalWorst")
               and g("RobMeanWorst") > g("RobNominalWorst")), "")
    claim("B4", "The two robust aggregates perform alike (held-out and all-season reliability within 5 points, added N within 5 kg)",
          "4.5", bool(abs(g("RobCVaRHeld") - g("RobMeanHeld")) <= 0.05 and abs(g("RobCVaR") - g("RobMean")) <= 0.05
                      and abs(g("RobCVaRdN") - g("RobMeandN")) <= 5),
          f"held-out {g('RobMeanHeld'):.2f}/{g('RobCVaRHeld'):.2f}, all-season {g('RobMean'):.2f}/{g('RobCVaR'):.2f}")
    claim("B3", "The price is modest: robust adds < 25% N and cost over nominal", "4.6",
          bool(g("RobCVaRdN") < 1.25 * g("RobNominaldN") and g("RobCVaRCost") < 1.25 * g("RobNominalCost")),
          f"dN {g('RobNominaldN'):.0f}->{g('RobCVaRdN'):.0f}, cost {g('RobNominalCost'):.0f}->{g('RobCVaRCost'):.0f}")
    # ---------------- Q3c cross-model ----------------
    claim("X1", "All DSSAT and APSIM runs completed", "4.7", bool(g("DSSATcompleted") == 1 and g("APSIMcompleted") == 1), "")
    claim("X2", "Direction transfers: >=90% of guided recommendations beneficial in both models", "Abstract; 4.7; 5; 6",
          bool(g("DSSATbenefMinC") >= 0.9 and g("APSIMbenefMinC") >= 0.9),
          f"DSSAT {g('DSSATbenefMinC'):.2f}-{g('DSSATbenefMaxC'):.2f}, APSIM {g('APSIMbenefMinC'):.2f}-{g('APSIMbenefMaxC'):.2f}")
    claim("X3", "Magnitudes moderately to strongly correlated (all r >= 0.5)", "4.7; 5",
          bool(min(g("RxDSSAT"), g("RxAPSIM"), g("RxDA")) >= 0.5), f"{g('RxDSSAT')}, {g('RxAPSIM')}, {g('RxDA')}")
    claim("X4", "For every method the mean realised gain in both models exceeds the predicted gain", "4.7; 5",
          T.get("XAllExceed") == "yes", f"flag={T.get('XAllExceed')}")
    claim("X5", "MOEA/D has the largest mean gain in DSSAT and sows earlier far more often than any other method; "
          "recommendations that sow >= 3 d earlier gain at least 0.5 t/ha more in DSSAT than in WOFOST and APSIM, "
          "whereas with an unchanged sowing date the three models lie within 0.5 t/ha", "Supp. S7",
          bool(g("DSSATgainMOEAD") > g("DSSATgainOthersMax") and g("MOEADearlypct") > 0.5
               and g("OthersEarlyMaxpct") <= 0.15
               and g("XEarlyDSSAT") - max(g("XEarlyWOFOST"), g("XEarlyAPSIM")) >= 0.5
               and max(g("XSameDSSAT"), g("XSameWOFOST"), g("XSameAPSIM"))
               - min(g("XSameDSSAT"), g("XSameWOFOST"), g("XSameAPSIM")) <= 0.5),
          f"MOEA/D DSSAT {g('DSSATgainMOEAD')} vs others <= {g('DSSATgainOthersMax')}; earlier: MOEA/D {g('MOEADearlypct')}, "
          f"others <= {g('OthersEarlyMaxpct')}; earlier sowing D/W/A {g('XEarlyDSSAT')}/{g('XEarlyWOFOST')}/{g('XEarlyAPSIM')}; "
          f"unchanged {g('XSameDSSAT')}/{g('XSameWOFOST')}/{g('XSameAPSIM')}")
    # ---------------- levers / agronomy ----------------
    claim("A1", "Nitrogen is the dominant lever: the gain correlates strongly with the N change (r >= 0.7) and hardly with the "
          "irrigation change or the sowing shift (|r| <= 0.2)", "5",
          bool(g("RgainN") >= 0.7 and abs(g("RgainIrr")) <= 0.2 and abs(g("RgainSow")) <= 0.2),
          f"{g('RgainN')}, {g('RgainIrr')}, {g('RgainSow')}")
    sp = rec.groupby("method").d_sowing.apply(lambda s: (s.abs() >= 3).mean())
    claim("A2", "Sowing shifts mostly by MOEA/D (>50% of its recommendations), rarely by the other methods (<=15%)", "Supp. S8",
          bool(sp["CF-Verify-MOEAD"] > 0.5 and sp.drop("CF-Verify-MOEAD").max() <= 0.15), dict(sp.round(2)))
    claim("P3", "Hyperparameter tuning changed the LOYO accuracy only marginally (R2 gain <= 0.01)", "3.3",
          bool(g("RtwoTuneGain") is not None and 0 <= g("RtwoTuneGain") <= 0.01), f"{g('RtwoTuneGain')}")
    claim("A3", "Irrigation concentrated at a few sites: top-2 site means > 1.2x every other site", "4.8; 5",
          bool(g("IrrSecondMM") > 1.2 * g("IrrRestMaxMM")), f"{T.get('IrrTopSite')} {g('IrrTopMM')}, {T.get('IrrSecondSite')} {g('IrrSecondMM')}, rest <= {g('IrrRestMaxMM')}")
    claim("A4", "N response shows diminishing returns but does not saturate", "5",
          bool(g("NslopeHigh") < g("NslopeLow") and g("NslopeHigh") > 0.25 * g("NslopeLow")),
          f"{g('NslopeLow')} -> {g('NslopeHigh')} kg/kg")
    claim("A5", "A +50% N-price shock leaves the cost ordering of methods unchanged", "5", T.get("PriceOrderSame") == "yes", "")

    # ---------------- check against measured yields (E14) ----------------
    pf = C.METRICS / "field_summary.json"
    if pf.exists():
        F = json.load(open(pf)); W, M = F["broadbalk"], F["ransom"]
        LV3 = ("70", "80", "90")

        def by_slack(D):                       # targets from ample slack to the plateau
            return sorted(D["targets"], key=lambda t: -D["T"][t]["slack"])
        def rel(D, t, mode, k): return D["T"][t][mode][k]["rel"]
        def shr(D, t, mode, k): return D["T"][t][mode][k]["share"]
        aW, aM = by_slack(W)[0], by_slack(M)[0]
        claim("F1", "Field: most of the error variance is an offset of the field-season in both experiments", "4.9",
              bool(W["err_offset_share"] > 0.5 and M["err_offset_share"] > 0.5),
              f"wheat {W['err_offset_share']:.2f}, maize {M['err_offset_share']:.2f}")
        claim("F2", "Field: wheat predictor explains much (R2>=0.7); maize predictor captures the N response (within R2>=0.6) "
              "but almost none of the level between site-years (between R2<=0.15)", "4.9",
              bool(W["r2"] >= 0.7 and M["r2_within"] >= 0.6 and M["r2_between"] <= 0.15),
              f"wheat {W['r2']:.2f}; maize within {M['r2_within']:.2f}, between {M['r2_between']:.2f}")
        base = [rel(D, t, "level", "base") for D in (W, M) for t in D["targets"]]
        claim("F3", "Field: without a margin at most about half succeed (all targets <=55%); 'about half' (40-60%) at ample slack",
              "Abstract; 1; 4.9; 5; 6", bool(max(base) <= 0.55 and 0.40 <= rel(W, aW, "level", "base") <= 0.60
                                             and 0.40 <= rel(M, aM, "level", "base") <= 0.60),
              f"range {min(base):.2f}-{max(base):.2f}; ample: wheat {rel(W, aW, 'level', 'base'):.2f}, maize {rel(M, aM, 'level', 'base'):.2f}")
        mono = all(rel(D, a, "level", "base") >= rel(D, b, "level", "base") - 0.01
                   for D in (W, M) for a, b in zip(by_slack(D)[:-1], by_slack(D)[1:]))
        claim("F4", "Field: unmargined reliability falls as the target approaches the plateau (monotone in slack, 1-pt tolerance)", "4.9",
              bool(mono), {D["name"]: [round(rel(D, t, "level", "base"), 2) for t in by_slack(D)] for D in (W, M)})
        claim("F5", "Field: the sign of the factual residual decides (ample slack: >=60% if under-predicted, <=30% if over-predicted)",
              "4.9", bool(min(W["T"][aW]["under"], M["T"][aM]["under"]) >= 0.60 and max(W["T"][aW]["over"], M["T"][aM]["over"]) <= 0.30),
              f"wheat {W['T'][aW]['under']:.2f}/{W['T'][aW]['over']:.2f}, maize {M['T'][aM]['under']:.2f}/{M['T'][aM]['over']:.2f}")
        devW = {mo: [100 * (rel(W, aW, mo, k) - int(k) / 100) for k in LV3] for mo in ("level", "anchored")}
        claim("F6", "Field, wheat, ample slack: both kinds of margin deliver roughly the nominal reliability (within 10 points)",
              "1; 4.9; 5", bool(max(abs(d) for v in devW.values() for d in v) <= 10),
              {k: [round(d, 1) for d in v] for k, v in devW.items()})
        cM = M["T"][aM]["anchored"]
        claim("F7", "Field, maize, ample slack: anchored margins deliver the nominal value within their 95% CI (and within 10 points); "
              "level-based margins fail (>=15 points below nominal at every level)", "4.9; 5",
              bool(all(cM[k]["clo"] <= int(k) / 100 <= cM[k]["chi"] and abs(cM[k]["rel"] - int(k) / 100) <= 0.10 for k in LV3)
                   and all(int(k) / 100 - rel(M, aM, "level", k) >= 0.15 for k in LV3)),
              f"anchored {[round(cM[k]['rel'], 2) for k in LV3]}, level {[round(rel(M, aM, 'level', k), 2) for k in LV3]}")
        fr = pd.read_csv(C.METRICS / "field_ransom.csv")
        c9 = fr[(fr.referee == "fitted") & (fr.target_rule == aM) & (fr["mode"] == "level")
                & np.isclose(fr.reliability.fillna(-1), 0.9) & (fr.certified == 1)]
        claim("F8", "Field, maize: the level-based 90% margin exceeds the mean slack, <25% of queries are certified, "
              "and almost all certified plots (>=90%) are over-predicted (e0>0)", "4.9; 5",
              bool(M["T"][aM]["level"]["90"]["margin"] > M["T"][aM]["slack"] and shr(M, aM, "level", "90") < 0.25
                   and (c9.e0 > 0).mean() >= 0.9),
              f"margin {M['T'][aM]['level']['90']['margin']:.0f} vs slack {M['T'][aM]['slack']:.0f}; certified "
              f"{shr(M, aM, 'level', '90'):.2f}; over-predicted share {(c9.e0 > 0).mean():.2f}")
        adv = [rel(D, t, "anchored", k) - rel(D, t, "level", k) for D in (W, M) for t in D["targets"] for k in LV3]
        claim("F9", "Field: with a margin, anchored advice is more reliable than level-based in all 24 comparisons", "4.9; 5",
              bool(len(adv) == 24 and min(adv) > 0), f"advantage {100*min(adv):.0f} to {100*max(adv):.0f} points")
        near = [(D, "q75") for D in (W, M)]
        claim("F10", "Field: near the plateau (benchmark rule) calibration breaks down: anchored 90% is >=25 points below nominal, "
              "<=20% certified in either mode; reliability at 80/90% is lower than at ample slack for both modes", "Abstract; 1; 4.9; 5; 6",
              bool(all(0.9 - rel(D, t, "anchored", "90") >= 0.25 for D, t in near)
                   and all(shr(D, t, mo, "90") <= 0.20 for D, t in near for mo in ("level", "anchored"))
                   and all(rel(D, "q75", mo, k) < rel(D, by_slack(D)[0], mo, k)
                           for D in (W, M) for mo in ("level", "anchored") for k in ("80", "90"))),
              f"anchored 90%: wheat {rel(W, 'q75', 'anchored', '90'):.2f} ({shr(W, 'q75', 'anchored', '90'):.2f} certified), "
              f"maize {rel(M, 'q75', 'anchored', '90'):.2f} ({shr(M, 'q75', 'anchored', '90'):.2f})")
        share_mono = all(shr(D, a, mo, "90") >= shr(D, b, mo, "90") - 0.02 for D in (W, M) for mo in ("level", "anchored")
                         for a, b in zip(by_slack(D)[:-1], by_slack(D)[1:]))
        claim("F11", "Field: fewer queries can be certified as the slack shrinks (90% level, 2-pt tolerance)", "4.9",
              bool(share_mono), {D["name"]: [round(shr(D, t, "anchored", "90"), 2) for t in by_slack(D)] for D in (W, M)})
        Rw = W["T_raw"]["q75"]
        claim("F12", "Field: with the raw (unfitted) referee the benchmark-rule conclusions stand (all <=60%, anchored >= level)", "4.9",
              bool(all(Rw[mo][k]["rel"] <= 0.60 for mo in ("level", "anchored") for k in ("base", "70", "80", "90"))
                   and all(Rw["anchored"][k]["rel"] >= Rw["level"][k]["rel"] for k in ("base", "70", "80", "90"))),
              f"level {[round(Rw['level'][k]['rel'], 2) for k in ('base', '90')]}, anchored {[round(Rw['anchored'][k]['rel'], 2) for k in ('base', '90')]}")
        if "ransom_split" in F:
            Sp = F["ransom_split"]; aS = by_slack(Sp)[0]
            claim("F13", "Field: the split-application maize series reproduces the main series (ample slack: anchored within 5 points "
                  "of nominal; level-based >=10 points below at every level)", "4.9",
                  bool(all(abs(rel(Sp, aS, "anchored", k) - int(k) / 100) <= 0.05 for k in LV3)
                       and all(int(k) / 100 - rel(Sp, aS, "level", k) >= 0.10 for k in LV3)),
                  f"anchored {[round(rel(Sp, aS, 'anchored', k), 2) for k in LV3]}, level {[round(rel(Sp, aS, 'level', k), 2) for k in LV3]}")
        dW, dM = W["T"][aW]["dec"], M["T"][aM]["dec"]
        claim("F14", "Field: decision-level calibration at ample slack delivers the nominal reliability within 3 points for anchored "
              "advice (both experiments) and level-based advice on wheat; on maize level-based advice certifies <=20% of queries",
              "4.9; 5", bool(all(abs(d["anchored"][k]["rel"] - int(k) / 100) <= 0.03 for d in (dW, dM) for k in LV3)
                              and all(abs(dW["level"][k]["rel"] - int(k) / 100) <= 0.03 for k in LV3)
                              and all(dM["level"][k]["share"] <= 0.20 for k in LV3)),
              f"wheat anchored {[round(dW['anchored'][k]['rel'], 2) for k in LV3]}, level {[round(dW['level'][k]['rel'], 2) for k in LV3]}; "
              f"maize anchored {[round(dM['anchored'][k]['rel'], 2) for k in LV3]}, level share {[round(dM['level'][k]['share'], 2) for k in LV3]}")
        claim("F15", "Field: for the two targets nearest the plateau decision-level calibration certifies at most 10% of the queries",
              "4.9", bool(g("FieldDecTightMaxShare") <= 0.10), f"max share {g('FieldDecTightMaxShare'):.2f}")
        ca = pd.read_csv(C.METRICS / "cf_anchored.csv")
        ro = ca.groupby(["mode", ca.reliability.fillna(0)]).reached_opt.mean()
        claim("F16", "Benchmark: almost every raised threshold could be reached (>=98% in every setting)", "3.10; 4.9; 5",
              bool(ro.min() >= 0.98), f"min {ro.min():.3f}")
        claim("F17", "Abstract/Conclusions: anchored 90% margins deliver >=80% at ample slack in both experiments", "Abstract; 6",
              bool(rel(W, aW, "anchored", "90") >= 0.80 and rel(M, aM, "anchored", "90") >= 0.80),
              f"wheat {rel(W, aW, 'anchored', '90'):.2f}, maize {rel(M, aM, 'anchored', '90'):.2f}")

    lines = ["# Claims report", "",
             f"Generated from the current results (surrogate={C.PREDICTOR_MODE}, management={C.MGMT_SAMPLING}).",
             "Numbers in the manuscript are macros; this report checks the qualitative statements around them.",
             "FAIL = rewrite the sentence(s) at 'where'.",
             "Note: the section numbers in 'where' predate the trim of 2026-11-17; statements about the "
             "second set of 100 instances (rank tests, ablation figure, seeds, predictor robustness, fixed "
             "margins, cases, price/compute) now live in manuscript/supplement.tex.", "",
             "| id | status | claim | where | values |", "|---|---|---|---|---|"]
    for cid, st, text, where, det in rows:
        lines.append(f"| {cid} | **{st}** | {text} | {where} | {det} |")
    nf = sum(1 for r in rows if r[1] == "FAIL")
    lines += ["", f"**{sum(1 for r in rows if r[1] == 'PASS')} PASS, {nf} FAIL**"]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(lines[-1]); print("Wrote", OUT)
    for r in rows:
        if r[1] == "FAIL":
            print("  FAIL", r[0], r[2], "|", r[4])


if __name__ == "__main__":
    run()
