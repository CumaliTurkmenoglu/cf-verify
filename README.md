# CF-Verify: verified and uncertainty-calibrated counterfactual recourse for crop management

Code, data and results for the manuscript *Verified and Uncertainty-Calibrated
Counterfactual Recourse for Crop Management: Evidence from Crop Models and
Nitrogen Trials* (Cumali Türkmenoğlu; submitted to *Artificial Intelligence in
Agriculture*).

## Idea in one line
Instead of only *explaining* an ML yield prediction (SHAP), we generate
**actionable recourse** (change sowing date, nitrogen, irrigation to reach a
target yield) with constrained multi-objective evolutionary optimisation, and we
**verify every recommendation with a process-based crop model (WOFOST)** —
`validity@sim` and the *verification gap* — then cross-check it in two
independent crop models (DSSAT CERES-Wheat, APSIM Next Gen Wheat) and against
**measured yields** from two multi-rate nitrogen experiments. A conformal safety
margin lets the user choose the reliability of the advice, and *anchoring* the
counterfactual on the field's observed yield (abduction) halves the margin needed.

## In plain language
For readers outside the field: what the paper asks, what was done and what was found.

### The problem

Machine-learning models can predict quite well how much a field will yield. But a grower's
real question is a different one: "What should I change to get a better yield?" To answer
it, the model is asked for the smallest change that would reach a target yield, and the
result is a piece of advice such as "apply this much more fertiliser and sow a week
earlier".

The catch is that the same model usually also decides whether its advice works. That is
like letting a student mark their own exam.

### A prediction is not advice

**Prediction (what the machine-learning model does).** The model takes the facts about a
field and returns one number, the expected yield. Its inputs are of two kinds:

- things nobody can change: a summary of the season's weather (temperature, rainfall,
  sunshine and so on) and the latitude;
- things the grower can change: the sowing date, the amount of nitrogen fertiliser and the
  amount of irrigation.

Example: "With this weather, sowing on 15 October and applying 100 kg of nitrogen, the
yield will be about 5.1 tonnes per hectare." That is only a forecast. It does not say what
to do.

**Advice (a counterfactual explanation, also called recourse).** Here the question is
turned round: "I want 6.2 tonnes instead of 5.1. What do I have to change, and by how
little?"

The model does not produce this by itself. A search algorithm asks the model thousands of
"what if" questions: what if I added 20 kg of fertiliser, or 50 kg, or sowed earlier? It
leaves the weather alone and varies only the three things the grower controls. Among the
options that the model says would reach the target, it picks the smallest change.

Example output: "Add 76 kg of nitrogen; the model then expects 6.22 tonnes." This is the
advice. The word "counterfactual" comes from here: it answers what would have happened if
something had been done that was not actually done.

| | What it does | Who produces it |
|---|---|---|
| Prediction | Gives the yield for a given management | The machine-learning model |
| Advice (counterfactual) | Finds the smallest change that reaches the target yield | A search algorithm that queries the model |
| Verification | Works out what would really have happened if the advice had been followed | A crop simulation or a field experiment |

### What we did

We had the advice checked by an independent referee, of two kinds:

- three crop simulation programs (WOFOST, DSSAT and APSIM) that compute the growth of the
  crop day by day from physics and biology;
- two field experiments in which different fertiliser rates were really applied side by
  side in the same field (wheat in England, maize in the United States).

### What we found

1. **When the model says "this advice will work", it works only about half of the time.**
   The model rates almost all of its own advice as successful; the referee, about half.

2. **The reason is not that the model is bad or biased.** Asking for the smallest
   sufficient change puts the advice exactly on the edge of the target. It is like
   preparing for an exam with a pass mark of 50 by aiming at exactly 50: if your estimate
   is a little off, you fail half of the time. In the example, the model expects 6.22
   tonnes against a target of 6.2; if the crop simulation gives 6.0 tonnes for the same
   change, the target is missed.

3. **The usual refinements do not fix this.** Keeping the advice within a "realistic"
   region, adding cost and environmental objectives, or using a more sophisticated search
   algorithm did not make the advice more reliable.

4. **Two things do help.**
   - *A safety margin:* aim somewhat above the target (prepare for 60 instead of 50). We
     size the margin from the model's own past errors, so that a user can ask for advice
     that holds 90% of the time and gets advice that holds about 90% of the time.
   - *Anchoring on the observed yield* (next section), which roughly halves the margin
     that is needed.

5. **Real field data confirmed these findings and showed a limit.** If a field is already
   close to the highest yield it can reach, no amount of fertiliser may be enough. In that
   case the honest answer of the system is "I cannot promise this target".

**In one sentence:** a model's confidence in its own advice is not evidence that the
advice works; advice should be verified independently, carry a safety margin, and be
withheld when the target cannot be promised.

### What "anchoring" means

Anchoring is not something done in the field. It is a correction made in the calculation:
the estimate is tied to a fixed reference point, the yield the field actually produced.

- Without anchoring, the model is asked "how many tonnes will this field yield under this
  management?" and its whole answer is trusted. If the model over- or under-estimates that
  season in general, the error is carried straight into the advice.
- With anchoring, we use the fact that the field's actual yield this year is already
  known. We ask the model only for the difference: "by how many tonnes will the yield rise
  if I add fertiliser?" and add that rise to the actual yield.

Example: the field actually yielded 4.8 tonnes, while the model had said 5.1 for the same
conditions, so the model over-estimates this field by 0.3 tonnes. If the model says "with
76 kg more nitrogen the yield will be 6.2", the anchored estimate is 6.2 − 0.3 = 5.9
tonnes. With a target of 6.2 this advice is not enough; somewhat more is needed.

The grower does nothing extra in the field. We merely take into account a piece of
information we already have: the yield that was actually harvested.

## What is in this repository
```
src/
  config.py              sites, seasons, levers, prices, SHARED soil & initial
                         conditions, sampling design, experiment settings
  simulate.py            WOFOST (PCSE) wrapper: data generator + primary oracle
  dssat_oracle.py        DSSAT CERES-Wheat oracle   (same field spec as WOFOST)
  apsim_oracle.py        APSIM Next Gen Wheat oracle (same field spec, batch runs)
  dssat_patch.py         Windows fix for DSSATTools (symlink -> copy, short paths)
  build_dataset.py       sites x seasons x sampled management -> master table
  predictor.py           LightGBM/XGB/RF/MLP, blocked CV, Optuna, per-season
                         out-of-sample (leave-one-year-out) recourse models
  fielddata.py           loaders for the two field experiments
  counterfactual/        objectives, NSGA-II/III, MOEA/D, Wachter, Random,
                         plausibility constraint, selection, metrics
  experiments/
    run_all.py           the whole study, stage by stage (see below)
    run_*.py             E1 predictor, E2 recourse, E5 climate robustness,
                         E7 predictor robustness, E8 cross-model (DSSAT, APSIM),
                         E9 fixed and E11 calibrated (conformal) safety margins,
                         E10 optimiser seeds, E12 anchored recourse on a
                         1000-instance cohort, E13 method comparison on that
                         cohort, E14 check against measured yields
    stats.py             Friedman/Nemenyi, McNemar/Wilcoxon (Holm), bootstrap CIs
    make_*.py            figures and LaTeX tables
    generate_numbers.py  every number reported in the paper -> manuscript/numbers.tex
    check_claims.py      re-tests every qualitative claim -> results/claims_report.md
data/                    all input data (see data/README.md for sources and licences)
  processed/master.csv   the simulated benchmark (11,400 field-seasons, WOFOST)
  raw/weather/           NASA POWER daily weather of the ten sites (cache)
  raw/apsim_met/         the same weather in APSIM format
  raw/broadbalk/         Broadbalk winter-wheat yields (Rothamsted Research)
  raw/ransom_corn/       PRNT maize nitrogen trials (Ransom et al. 2021)
results/
  metrics/               every result as CSV/JSON (the numbers behind the paper)
  tables/, figures/      the LaTeX tables and vector figures of the paper
  claims_report.md       89 qualitative claims of the paper, each re-tested
manuscript/numbers.tex   every number of the paper as a LaTeX macro (generated)
```
The trained models are not stored (about 190 MB of pickles); the `predictor`
stage regenerates them deterministically.

## Reproduce
Python 3.12; the exact package versions are in `requirements.txt`.
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt      # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m src.experiments.run_all --pilot      # ~10 min smoke test -> results_pilot/
.venv/Scripts/python -m src.experiments.run_all --fresh      # full study (several hours)
.venv/Scripts/python -m src.experiments.run_all --resume     # continue after an interruption
.venv/Scripts/python -m src.experiments.run_all --only field # re-run one stage
```
`--fresh` first moves the previous `results/` contents and dataset to
`results/_archive/<timestamp>/` (nothing is deleted). Each finished stage is
recorded in `results/run_state/`; logs go to `results/run_logs/`. A pilot never
touches the real dataset or results.

To regenerate only the tables, figures and numbers from the stored metrics:
```bash
.venv/Scripts/python -m src.experiments.run_all --only figures
.venv/Scripts/python -m src.experiments.run_all --only tables
.venv/Scripts/python -m src.experiments.run_all --only numbers
.venv/Scripts/python -m src.experiments.run_all --only claims
```

External software:
* WOFOST 8.1 through PCSE (pip) and DSSAT through DSSATTools (pip, bundled binaries).
* APSIM Next Generation is needed only for the `apsim` stage. Build or install it
  and point the environment variable `APSIM_BIN` to the folder that contains
  `Models.exe` (default: `<home>/apsim_bin`). The template in `data/raw/` must be
  in the format of that binary (`Models.exe --upgrade`).

### Promised versus realised gains (E15, E16)

These two analyses compare the gain that a model promises for its own advice with the
gain that is realised on measured nitrogen trials or in WOFOST. The protocols are
`results/E15_PROTOCOL.md` and `results/E16_PROTOCOL.md`. They are run separately from
`run_all`, after the full study:

```
.venv/Scripts/python -m src.experiments.run_agronomic        # E15: nitrogen advice against simple baselines
.venv/Scripts/python -m src.experiments.audit_agronomic      # E15: checks and promised-versus-realised (post hoc)
.venv/Scripts/python -m src.experiments.run_promise A        # E16: counterfactual advice on the trials
.venv/Scripts/python -m src.experiments.run_promise B 12     # E16: lever by lever in WOFOST (12 workers)
.venv/Scripts/python -m src.experiments.run_promise CD       # E16: origin of the over-promise, other learners
.venv/Scripts/python -m src.experiments.lever_effects        # strength of the levers in the simulated data
.venv/Scripts/python -m src.experiments.make_promise_outputs # figures and tables
```

## Reproducibility notes
* One seed (`config.SEED`); optimiser seeds `config.OPT_SEEDS` (the first is the
  primary run, the others feed the seed-stability check).
* Fixed model thread counts and LightGBM deterministic mode.
* Memory: every worker needs ~0.3 GB. On a busy machine limit the workers with
  `LOKY_MAX_CPU_COUNT=12` (results do not depend on the number of workers).
* The same soil profile, initial soil water/N, CO2, sowing date, split-N
  schedule and irrigation events in WOFOST, DSSAT and APSIM (`config.SOIL`, ...).
* The weather cache in `data/raw/weather/` freezes the NASA POWER record used in
  the paper; deleting it makes the pipeline download the current record again.

## Correction of 15 December 2026
The Random baseline had an inverted dominance test in
`src/counterfactual/nsga.py` (`_nondominated`): it kept the dominated candidates
instead of the non-dominated ones, so Random recommended far too much nitrogen
and appeared more reliable than it is. The function was fixed and every
experiment that includes Random was re-run. Random's simulator-validity on the
1,000-instance cohort changed from 0.94 to 0.64 and its added nitrogen from 181
to 81 kg/ha; the records of the other seven methods are identical to the earlier
ones. Hypervolume values changed for all methods because they are normalised by
the union of all fronts; their ordering did not.

## Licence and citation
The code is released under the MIT licence (`LICENSE`). The third-party data
keep their own licences (`data/README.md`). If you use this repository, please
cite the paper (reference to be added on publication) and the data owners.
The analysis scripts were developed with coding assistance from a generative AI
tool (Claude, Anthropic) and were reviewed, tested and validated by the author.
