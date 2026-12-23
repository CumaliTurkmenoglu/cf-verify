# E15: pre-season nitrogen advice against agronomic baselines (protocol)

Written 2026-12-23, BEFORE any E15 outcome was computed. The data were used earlier in E14
(retrospective recourse), so their yields are not new to us; the comparison below is.

**Question.** With information available before the season only, does ML advice earn more than a
simple agronomic rate, and can calibrated abstention tell when to trust it?

**Decision.** One N rate per maize site-year (PRNT, all N at planting) or per Broadbalk field-season.
**Information.** No weather and no yield of the advised season. Maize: location, slope, previous crop,
drainage, irrigation, planting date, seed rate, productivity class, expected yield, topsoil.
Broadbalk: sowing date, cultivar, section, rotation.
**Training.** Leave-one-calendar-year-out in both (primary). Sensitivity: leave-one-site-year-out
(maize); past years only, advice for 2000 onwards (Broadbalk).
**Referee.** Quadratic plateau fitted to measured yields (as E14). Oracle = its economic optimum.
**Prices.** Maize 0.158 $/kg grain, 0.88 $/kg N (those of the published EONR). Wheat 0.20 and 1.00
$/kg (ratio 5:1). Sensitivity: N price x0.5 and x2.

**Methods**
1. `fixed`: the one rate that maximises mean profit over the training units. MAIN BASELINE.
2. `fixed_rot`: the same, separately by previous crop (needs >= 5 training units, else `fixed`).
3. `farmer`: farmer's intended rate (maize, where recorded; a range is replaced by its midpoint).
4. `yield_goal`: 0.0214 kg N per kg expected yield, minus 45 kg N/ha after soybean (maize).
5. `ml`: LightGBM with the E14 parameters; quadratic plateau through its predictions; profit optimum.
6. `rf_eonr`: random forest that predicts the economic optimum directly.
7. `ml_sel50/70/80/90`: anchored on `fixed`. Follow `ml` only if its predicted profit gain over
   `fixed` exceeds the conformal quantile of gain errors from inner grouped 8-fold CV; else `fixed`.
8. `ml_hindsight`: `ml` plus the season's weather. Diagnostic only, not usable in practice.

**Primary outcome.** Mean regret ($/ha below the oracle), paired difference from `fixed`, 95% bootstrap
interval (5000; site-years for maize, years for Broadbalk). Primary contrast: `ml_sel80` - `fixed`.
Secondary: `ml` - `fixed`; N rate; excess N above the optimum; share within 25 $/ha of the oracle;
share of units where ML is followed and how often following it paid off.
**Commitment.** All methods and both experiments are reported whatever the result; nothing is re-tuned.
