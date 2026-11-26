# Claims report

Generated from the current results (surrogate=loyo, management=practice).
Numbers in the manuscript are macros; this report checks the qualitative statements around them.
FAIL = rewrite the sentence(s) at 'where'.
Note: the section numbers in 'where' predate the trim of 2026-11-17; statements about the second set of 100 instances (rank tests, ablation figure, seeds, predictor robustness, fixed margins, cases, price/compute) now live in manuscript/supplement.tex.

| id | status | claim | where | values |
|---|---|---|---|---|
| P1 | **PASS** | The four learners are within 0.05 R2 of each other under LOYO and LOSO | 4.1 | spread LOYO 0.016, LOSO 0.041 |
| P2 | **PASS** | Generalising to an unseen site is harder than to an unseen season | 4.1 | LOSO 0.786 < LOYO 0.909 |
| V1 | **PASS** | Model-validity >=95% for every method except NSGA-III ('~100%' in highlights) | Abstract; Highlights; 1; 4.2; 5; 6 | min 0.96 |
| V2 | **PASS** | Simulator-validity is roughly half of model-validity for every converged model-guided method | Fig. 3 caption; 4.2 | CF-Verify-MOEAD: 0.43, CF-Verify-NSGA2: 0.45, MOC: 0.49, Ours-noEnv: 0.45, Ours-noPlaus: 0.46, Wachter: 0.44 |
| V3 | **PASS** | NSGA-III converges poorly (model-validity < 50%) | 4.2 | 0.46 |
| V4 | **PASS** | The predictor is not systematically biased: bootstrap CI of the mean gap contains 0 for every model-guided method | Abstract; 1; 4.2; 5 | flag=yes |
| V5 | **PASS** | Random under-promises: its mean gap is negative with a CI excluding 0 | 4.2; Fig. 4 | gap -117, CI [-221, -8] |
| V6 | **PASS** | Random has the highest validity@sim and the largest change, cost, N surplus, N added and gain | Abstract; 4.2; Fig. 3/4 captions | max valsim Random; maxima {'proximity': 'Random', 'cost': 'Random', 'n_surplus': 'Random', 'd_n': 'Random', 'sim_gain': 'Random'} |
| V7 | **PASS** | Failures are moderate: median miss < 10% of the mean target | 4.2 | median miss 246 kg/ha |
| V8 | **PASS** | Calibration scatter: model-guided points on both sides of the 1:1 line (10-90% above) | Fig. 5 caption | CF-Verify-NSGA2: 0.46, CF-Verify-NSGA3: 0.43, CF-Verify-MOEAD: 0.47, MOC: 0.48, Wachter: 0.45, Ours-noPlaus: 0.47, Ours-noEnv: 0.44 |
| V9 | **PASS** | Random's calibration points lie mostly above the line (>50% realised > predicted) | Fig. 5 caption | 0.65 |
| V10 | **PASS** | MOEA/D is the slowest generator; NSGA-II the fastest of the three EMO generators | 4.2 | NSGA2 1.48109375, NSGA3 3.503125, MOEA/D 13.96296875 s |
| D1 | **PASS** | Friedman rejects equal performance on every metric | 4.3; Table 3 | sim_gain: 4.7e-55, valid_sim: 5.9e-37, proximity: 4.7e-101, cost: 1.3e-87, n_surplus: 3.9e-83, abs_ver_gap: 4.5e-18 |
| D2 | **PASS** | Random ranks first on validity and realised gain, last on proximity, cost and N surplus | 4.3 |  |
| D3 | **PASS** | Wachter has the best proximity rank; MOEA/D and NSGA-III the two best cost and N-surplus ranks | 4.3 | best prox Wachter; cost top2 ['CF-Verify-MOEAD', 'CF-Verify-NSGA3'] |
| D4 | **PASS** | MOEA/D and NSGA-III change the nitrogen rate least | 4.3 | {'CF-Verify-MOEAD': np.float64(58.0), 'CF-Verify-NSGA2': np.float64(76.0), 'CF-Verify-NSGA3': np.float64(64.0), 'MOC': np.float64(78.0), 'Ours-noEnv': np.float64(76.0), 'Ours-noPlaus': np.float64(78.0), 'Random': np.float64(179.0), 'Wachter': np.float64(77.0)} |
| D5 | **PASS** | CD diagram: guided methods within one CD (one clique); Random separated from all by > CD | 4.3; Fig. 6 | guided span 0.32, Random gap 1.68, CD 1.05 |
| D6 | **PASS** | McNemar: NSGA2 differs from Random but from no other model-guided method | 4.3 | {'CF-Verify-MOEAD': np.float64(1.0), 'CF-Verify-NSGA3': np.float64(1.0), 'MOC': np.float64(0.75), 'Ours-noEnv': np.float64(1.0), 'Ours-noPlaus': np.float64(1.0), 'Random': np.float64(0.0), 'Wachter': np.float64(1.0)} |
| D7 | **PASS** | -plaus: validity essentially unchanged (<=5 pts) and |gap| not significantly different | 4.3; 5; 6 | valsim 0.45 vs 0.46; |gap| p=0.856 |
| D8 | **PASS** | Plausibility rarely binds for model-guided methods (<=10%) but always for Random | 4.3; 5 | {'CF-Verify-MOEAD': np.float64(0.0), 'CF-Verify-NSGA2': np.float64(0.0), 'CF-Verify-NSGA3': np.float64(0.0), 'MOC': np.float64(0.05), 'Ours-noEnv': np.float64(0.0), 'Ours-noPlaus': np.float64(0.05), 'Random': np.float64(1.0), 'Wachter': np.float64(0.06)} |
| D9 | **PASS** | -env leaves validity, cost and N surplus almost unchanged (<=5 pts, <=$5, <=5 kg) | 4.3; 5 | valsim 0.45/0.45, cost 77/77 |
| D10 | **PASS** | Hypervolume: NSGA2, -plaus and NSGA-III fronts dominate MOEA/D and Random | 4.3; 5 | 1.279, 1.290, 1.263 vs 0.297, 0.268 |
| D11 | **PASS** | Across seeds Random is always the most valid; the order of guided methods changes | 4.3; Table 5 | argmax per seed ['Random', 'Random', 'Random', 'Random', 'Random']; ranking stable: no |
| R1 | **PASS** | Every predictor: model-validity >=0.9, guided sim-validity <=0.6, gaps of both signs, Random highest | 4.4 | min val@mod 0.92; max guided val@sim 0.57 |
| M1 | **PASS** | Fixed margin raises validity steadily (monotone in delta) | 4.5 | {0.0: np.float64(0.45), 0.01: np.float64(0.54), 0.02: np.float64(0.65), 0.04: np.float64(0.81), 0.06: np.float64(0.84)} |
| M2 | **PASS** | Every nominal reliability lies inside the 95% CI of the achieved one | Abstract; 4.5; 5; Fig. 10 | flag=yes |
| M3 | **PASS** | Small, consistent shortfall: achieved <= nominal at every global level, by <= 10 pts | 4.5; 5 | {0.5: np.float64(0.44), 0.7: np.float64(0.68), 0.8: np.float64(0.79), 0.9: np.float64(0.88)} |
| M4 | **PASS** | The 50% calibrated margin is essentially no margin (|margin| < 50 kg/ha) | 4.5 | -16 kg/ha |
| M5 | **PASS** | Site-conditional calibration is not better than global (mean achieved) | 4.5; 5 | site 0.690 vs global 0.698 |
| M6 | **PASS** | At nominal 90%: reliability within 5 pts of Random's with < 70% of Random's added N | Abstract; 4.5; 5; 6 | 0.88 vs 0.91; dN 105 vs 179 |
| K1 | **PASS** | Cohort: model-validity >=95% (rounded) for every converged method | Abstract; 1; 4.2; 5; 6 | min 0.946 |
| K2 | **PASS** | Cohort: 'about half' -- simulator-validity of every model-guided method between 40% and 65% | Abstract; Highlights; 1; 4.2; 5; 6 | 0.44-0.58 |
| K3 | **PASS** | Cohort: main-instance estimates lie at the lower end of the cohort range (NSGA2 main <= cohort) | 4.2 | main 0.45 vs cohort 0.54 |
| K4 | **PASS** | Cohort: mean verification gap of every converged model-guided method within +-60 kg/ha | 4.2; 4.3 | CF-Verify-NSGA2: -11, CF-Verify-MOEAD: +20, MOC: -14, Wachter: -4, Ours-noPlaus: -18, Ours-noEnv: -4 |
| K5 | **PASS** | Cohort: Random has the highest validity@sim and adds the most nitrogen | 4.2; 4.3 | Random 0.94, dN 181 |
| K6 | **PASS** | Cohort: plausibility has no effect (|diff| <= 2 points, not significant) | 1; 4.3; 5; 6 | -0.7 points, p=0.401 |
| K6b | **PASS** | Cohort: -env and Wachter significantly lower, MOC significantly higher, MOEA/D not significant; all within 5 points | Highlights; 1; 4.3; 5 | Ours-noPlaus: -0.7 (p=0.4), Ours-noEnv: -3.8 (p=1.3e-07), MOC: +3.3 (p=0.0013), Wachter: -4.5 (p=2.8e-09), CF-Verify-MOEAD: -2.1 (p=0.26) |
| K6c | **PASS** | Cohort: reliability follows the median predicted overshoot (Wachter < -env < NSGA-II < MOC on both) | 4.3; 5 | Wachter: 12 kg -> 0.498, Ours-noEnv: 13 kg -> 0.505, CF-Verify-NSGA2: 23 kg -> 0.543, MOC: 46 kg -> 0.576 |
| K6d | **PASS** | Cohort: NSGA-III (poorly converged) is clearly lower than NSGA-II (> 5 points, significant) | 4.3 | -10.7 |
| K7 | **PASS** | Cohort: no model-guided method comes within 25 points of Random's validity@sim | 4.3 | Random 0.94 vs best guided 0.58 |
| N1 | **PASS** | Most of the out-of-season error variance (>=70%) is a site-season offset | 4.2; 5 | 0.79 |
| N2 | **PASS** | The error at the recommendation is almost the error at the factual management (r >= 0.8) | 4.2; Fig. factual | r=0.91 |
| N0 | **PASS** | Abstract: Random's cohort reliability is similar to anchored 90% (within 5 points) with >1.5x the nitrogen | Abstract | Random 0.942 / 181 kg vs anchored 0.926 / 91 kg |
| N3 | **PASS** | Success almost always where the factual yield is under-predicted (>=80%), rarely where over-predicted (<=30%) | 4.2; Fig. factual | 0.89 vs 0.21 |
| N4 | **PASS** | Anchoring alone: a small gain (0-10 pts over level-based, McNemar p<0.05) that leaves both below 70% | 4.6 | level 0.543, anchored 0.590, p=0.0222 |
| N5 | **PASS** | Level-based: every nominal level (70/80/90) lies inside the season-cluster CI of the achieved reliability | 4.6; Fig. anchored | 70: 0.730 [0.646,0.798]; 80: 0.814 [0.738,0.879]; 90: 0.909 [0.856,0.954] |
| N5b | **PASS** | Anchored: mildly conservative -- achieved >= nominal at 70/80/90, by at most 8 points | 4.6; 5 | +5.1, +5.7, +2.6 |
| N6 | **PASS** | No systematic shortfall: achieved reliability at most 3 points below nominal at 70/80/90 | 4.6; 5 | largest shortfall -0.9 points |
| N7 | **PASS** | Level-based: achieved within 5 points of nominal at 70/80/90 | 4.6; 5 |  |
| N8 | **PASS** | Anchored margin roughly half the level margin at 90% (ratio 0.35-0.65) and less nitrogen at 70/80/90 | 4.6; 5; 6 | ratio 0.48; dN level/anchored at 90: 106/91 |
| N9 | **PASS** | Gain error much smaller than level error at the recommendations (SD ratio <= 0.6) | 4.6 | 210 vs 506 |
| N10 | **PASS** | Level-based recourse collapses in 2003 (lowest season at 90% is 2003; <=10% without a margin) | 4.6; 5 | 90%: 0.55 in 2003; base min 0.00 |
| N11 | **PASS** | Anchored recourse is more even over seasons at 90%: higher lowest season and smaller between-season SD | 4.6; 5 | min 0.72 vs 0.55; SD 0.082 vs 0.121 |
| N12 | **PASS** | The lowest season of anchored recourse at 90% is also 2003 | 5 | 2003 |
| N13 | **PASS** | The lowest site at 90% is the same for level-based and anchored recourse, anchored higher | 4.6 | Zhengzhou_CN: 0.76 vs 0.81 |
| N14 | **PASS** | Nitrogen spent on reliability at 90% roughly halved by anchoring (ratio <= 0.65), reliability no lower | 4.6; 5; 6 | 28.7 -> 14.3 kg/ha |
| B1 | **PASS** | Robust (mean and CVaR) beat nominal in the held-out season (McNemar p<0.05 for CVaR) | Abstract; Highlights; 4.6; 5; 6 | 0.45 -> 0.75/0.77, p=9.43e-07 |
| B2 | **PASS** | Robust raises all-season reliability and worst-season yield | 4.6; Fig. 11 |  |
| B3 | **PASS** | The price is modest: robust adds < 25% N and cost over nominal | 4.6 | dN 76->87, cost 77->89 |
| X1 | **PASS** | All DSSAT and APSIM runs completed | 4.7 |  |
| X2 | **PASS** | Direction transfers: >=90% of guided recommendations beneficial in both models | Abstract; 4.7; 5; 6 | DSSAT 0.93-0.97, APSIM 0.92-0.97 |
| X3 | **PASS** | Magnitudes moderately to strongly correlated (all r >= 0.5) | 4.7; 5 | 0.5863052511632777, 0.8018756964931227, 0.6488713334366861 |
| X4 | **PASS** | For every method the mean realised gain in both models exceeds the predicted gain | 4.7; 5 | flag=yes |
| A1 | **PASS** | Gain correlates most with N, then irrigation, then sowing | 4.8 | 0.879926037282847, 0.3541068085771874, 0.19559376724466884 |
| A2 | **PASS** | Sowing shifts mostly by MOEA/D and Random (>50%), rarely by NSGA-II (<10%) | 4.8 | {'CF-Verify-MOEAD': np.float64(0.8), 'CF-Verify-NSGA2': np.float64(0.04), 'CF-Verify-NSGA3': np.float64(0.1), 'MOC': np.float64(0.08), 'Ours-noEnv': np.float64(0.01), 'Ours-noPlaus': np.float64(0.01), 'Random': np.float64(0.8), 'Wachter': np.float64(0.0)} |
| A3 | **PASS** | Irrigation concentrated at a few sites: top-2 site means > 1.2x every other site | 4.8; 5 | Zhengzhou 45.62238238969228, Cordoba 37.40591613968811, rest <= 29.514184970287253 |
| A4 | **PASS** | N response shows diminishing returns but does not saturate | 5 | 18.49368784009536 -> 13.923357352614879 kg/kg |
| A5 | **PASS** | A +50% N-price shock leaves the cost ordering of methods unchanged | 5 |  |
| F1 | **PASS** | Field: most of the error variance is an offset of the field-season in both experiments | 4.9 | wheat 0.68, maize 0.78 |
| F2 | **PASS** | Field: wheat predictor explains much (R2>=0.7); maize predictor captures the N response (within R2>=0.6) but almost none of the level between site-years (between R2<=0.15) | 4.9 | wheat 0.75; maize within 0.72, between 0.06 |
| F3 | **PASS** | Field: without a margin at most about half succeed (all targets <=55%); 'about half' (40-60%) at ample slack | Abstract; 1; 4.9; 5; 6 | range 0.10-0.49; ample: wheat 0.46, maize 0.49 |
| F4 | **PASS** | Field: unmargined reliability falls as the target approaches the plateau (monotone in slack, 1-pt tolerance) | 4.9 | {'Broadbalk': [0.46, 0.42, 0.26, 0.26], 'PRNT maize': [0.49, 0.32, 0.21, 0.1]} |
| F5 | **PASS** | Field: the sign of the factual residual decides (ample slack: >=60% if under-predicted, <=30% if over-predicted) | 4.9 | wheat 0.69/0.27, maize 0.84/0.24 |
| F6 | **PASS** | Field, wheat, ample slack: both kinds of margin deliver roughly the nominal reliability (within 10 points) | 1; 4.9; 5 | {'level': [-3.5, -6.3, -2.2], 'anchored': [0.4, 4.9, 3.2]} |
| F7 | **PASS** | Field, maize, ample slack: anchored margins deliver the nominal value within their 95% CI (and within 10 points); level-based margins fail (>=15 points below nominal at every level) | 4.9; 5 | anchored [0.66, 0.75, 0.83], level [0.52, 0.52, 0.27] |
| F8 | **PASS** | Field, maize: the level-based 90% margin exceeds the mean slack, <25% of queries are certified, and almost all certified plots (>=90%) are over-predicted (e0>0) | 4.9; 5 | margin 3476 vs slack 1925; certified 0.18; over-predicted share 1.00 |
| F9 | **PASS** | Field: with a margin, anchored advice is more reliable than level-based in all 24 comparisons | 4.9; 5 | advantage 4 to 57 points |
| F10 | **PASS** | Field: near the plateau (benchmark rule) calibration breaks down: anchored 90% is >=25 points below nominal, <=20% certified in either mode; reliability at 80/90% is lower than at ample slack for both modes | Abstract; 1; 4.9; 5; 6 | anchored 90%: wheat 0.56 (0.18 certified), maize 0.39 (0.07) |
| F11 | **PASS** | Field: fewer queries can be certified as the slack shrinks (90% level, 2-pt tolerance) | 4.9 | {'Broadbalk': [0.79, 0.42, 0.21, 0.18], 'PRNT maize': [0.38, 0.17, 0.1, 0.07]} |
| F12 | **PASS** | Field: with the raw (unfitted) referee the benchmark-rule conclusions stand (all <=60%, anchored >= level) | 4.9 | level [0.22, 0.33], anchored [0.34, 0.51] |
| F13 | **PASS** | Field: the split-application maize series reproduces the main series (ample slack: anchored within 5 points of nominal; level-based >=10 points below at every level) | 4.9 | anchored [0.68, 0.8, 0.88], level [0.55, 0.59, 0.51] |
| F14 | **PASS** | Field: decision-level calibration at ample slack delivers the nominal reliability within 3 points for anchored advice (both experiments) and level-based advice on wheat; on maize level-based advice certifies <=20% of queries | 4.9; 5 | wheat anchored [0.7, 0.8, 0.9], level [0.69, 0.8, 0.89]; maize anchored [0.7, 0.79, 0.89], level share [0.15, 0.15, 0.13] |
| F15 | **PASS** | Field: for the two targets nearest the plateau decision-level calibration certifies at most 10% of the queries | 4.9 | max share 0.07 |
| F16 | **PASS** | Benchmark: almost every raised threshold could be reached (>=98% in every setting) | 3.10; 4.9; 5 | min 0.982 |
| F17 | **PASS** | Abstract/Conclusions: anchored 90% margins deliver >=80% at ample slack in both experiments | Abstract; 6 | wheat 0.93, maize 0.83 |

**85 PASS, 0 FAIL**