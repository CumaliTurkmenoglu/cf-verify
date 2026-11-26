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
  claims_report.md       85 qualitative claims of the paper, each re-tested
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

## Licence and citation
The code is released under the MIT licence (`LICENSE`). The third-party data
keep their own licences (`data/README.md`). If you use this repository, please
cite the paper (reference to be added on publication) and the data owners.
The analysis scripts were developed with coding assistance from a generative AI
tool (Claude, Anthropic) and were reviewed, tested and validated by the author.
