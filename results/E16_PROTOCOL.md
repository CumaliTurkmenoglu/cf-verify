# E16: promised versus realised gain of counterfactual (CF) and best-profit advice (protocol)

Written 2026-12-23, BEFORE any E16 outcome was computed. Already known when this was written: E14 (share of
CF advice that meets its target), E13 (mean verification gap near zero for the three-lever CF advice in WOFOST)
and E15 (best-profit nitrogen advice, LightGBM: promised about +30 $/ha over the fixed rate, realised about 0).
E16 is therefore a planned follow-up on data already used, not a blind test.

Gain = outcome under the advice minus outcome under the reference management. Promised: according to the model
that gives the advice. Realised: according to the referee. Over-promise = promised - realised.
Reported in kg/ha and in $/ha net of input cost (maize 0.158 $/kg grain, 0.88 $/kg N; wheat 0.20 and 1.00;
irrigation 0.10 $/mm; sowing free). Mean, 95% cluster bootstrap (5000): years (Broadbalk), site-years (maize),
seasons (WOFOST).

**A. CF advice on the measured trials.** The E14 recommendations as stored (nothing re-run or re-tuned), fitted
referee, reference = the plot's own rate, its yield read from the same fitted response. Primary: certified advice
WITHOUT a margin, both modes (level-based, anchored), all four targets. Secondary: the 80% margin.

**B. Lever by lever in WOFOST.** First 300 instances of the E12/E13 cohort (a random sample; a reduced number
because the seasons, 19, limit the precision). LightGBM leave-one-season-out models as before.
Levers: nitrogen only, irrigation only, sowing only (1 kg, 1 mm, 1 day grids), and all three.
Two decision rules: `cf` = smallest change predicted to reach the target (no advice if none does; for all three
levers the stored CF-Verify-NSGA-II advice of E13); `best` = highest predicted profit (all three: grid of
1 day x 5 kg x 10 mm). Referee: WOFOST. Known limit: the simulated nitrogen response has no plateau in the box,
so `best` will often sit at the upper limit of nitrogen.

**C. Why does best-profit advice over-promise in the trials?** Let g_i(n) be the model's error of the profit gain
of rate n over the fixed rate in unit i. Over-promise = mean g_i(n_i) at the unit's own advised rate. Shape bias =
mean g_i(n_j) over the rates advised to the OTHER units j. Selection effect (optimiser's curse) = the difference.
Also: realised gain at the own rate minus realised gain at the others' rates = value of tailoring the rate.

**D. Other learners.** The E15 best-profit advice (base prices, both schemes per crop) with LightGBM (check: must
reproduce E15), XGBoost, random forest, MLP and a ridge regression with N, N^2 and N x context terms.
Settings are the project's defaults (predictor.py); the MLP also standardises the target; missing context values
take the training median (not needed by LightGBM). No tuning.

**Commitment.** Everything above is reported whatever the result.
