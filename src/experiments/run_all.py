"""
Run the whole study end-to-end, from the simulated dataset to the manuscript
numbers and the claims report.

  python -m src.experiments.run_all --fresh      # archive old results, run everything
  python -m src.experiments.run_all --resume     # continue after an interruption
  python -m src.experiments.run_all --only cf    # re-run one stage
  python -m src.experiments.run_all --pilot      # tiny end-to-end smoke test

Stages are recorded in results/run_state/; a finished stage is skipped on
--resume. All output is mirrored to results/run_logs/run_<timestamp>.log.
"""
from __future__ import annotations
import os, sys, time, shutil, datetime as dt, traceback

# Belt and braces: no code path depends on hash() any more, but fixing the seed
# here (inherited by every worker process) rules it out for good.
os.environ.setdefault("PYTHONHASHSEED", "0")
# Pilot runs are redirected to results_pilot/ and data/processed_pilot/ (see
# config.PILOT_MODE). Must be set before config is imported; workers inherit it.
if "--pilot" in sys.argv:
    os.environ["CFV_PILOT"] = "1"

from .. import config as C

STATE = C.RESULTS / "run_state"
LOGS = C.RESULTS / "run_logs"
ARCHIVE = C.RESULTS / "_archive"


def _stages(pilot):
    from .. import build_dataset as B
    from . import (run_predictor, run_cf, stats, run_margin, run_calibrated, run_robust,
                   run_anchored, make_anchored_outputs, run_cohort_methods, make_cohort_outputs,
                   run_predictor_robustness, make_robustness_outputs,
                   run_crossmodel_dssat, run_crossmodel_apsim, make_crossmodel_combined,
                   run_fieldcheck, make_field_outputs,
                   make_figures, make_tables, generate_numbers, check_claims)
    if pilot:
        ds = lambda: B.build(C.SITES[:C.PILOT["sites"]], C.YEARS[:C.PILOT["years"]], C.PILOT["lhs"],
                             C.DATA_PROC / "master_pilot.csv", n_jobs=1)
    else:
        ds = lambda: B.build(C.SITES, C.YEARS, C.N_LHS_PER_SITEYEAR, C.DATA_PROC / "master.csv")
    num_out = (C.RESULTS / "numbers_pilot.tex") if pilot else None
    return [
        ("dataset",    "E0  simulated master dataset (WOFOST)",            ds),
        ("predictor",  "E1  predictor CV, tuning, SHAP",                    lambda: run_predictor.main(pilot=pilot)),
        ("cf",         "E2  recourse + WOFOST verification (all methods)", lambda: run_cf.run(pilot=pilot)),
        ("stats",      "E3  Friedman/Nemenyi, paired tests, bootstrap CIs", stats.run),
        ("margin",     "E9  safety-margin sensitivity",                     lambda: run_margin.run(pilot=pilot)),
        ("calibrated", "E11 uncertainty-calibrated (conformal) margin",    lambda: run_calibrated.run(pilot=pilot)),
        ("anchored",   "E12 anchored recourse + calibration cohort",       lambda: (None if pilot else run_anchored.run())),
        ("anchored_out", "E12 outputs (table, figures, summary)",          make_anchored_outputs.run),
        ("cohort",     "E13 method comparison on the cohort",              lambda: (None if pilot else run_cohort_methods.run())),
        ("cohort_out", "E13 outputs (table, summary)",                     make_cohort_outputs.run),
        ("seeds",      "E10 optimiser-seed stability",                      lambda: run_cf.run_seeds(pilot=pilot)),
        ("robust",     "E5  climate-robust recourse (held-out season)",     lambda: run_robust.run(pilot=pilot)),
        ("predrobust", "E7  predictor robustness",                          lambda: (run_predictor_robustness.run(pilot=pilot),
                                                                                     make_robustness_outputs.run())),
        ("dssat",      "E8a cross-model verification: DSSAT",               lambda: run_crossmodel_dssat.run(pilot=pilot)),
        ("apsim",      "E8b cross-model verification: APSIM",               lambda: run_crossmodel_apsim.run(pilot=pilot)),
        ("xmodel_out", "E8  combined cross-model outputs",                  make_crossmodel_combined.run),
        # E14 needs the public field data in data/raw/broadbalk and data/raw/ransom_corn (see README)
        ("field",      "E14 check against measured yields (wheat, maize)", lambda: (None if pilot else [
            run_fieldcheck.run(n) for n in ("broadbalk", "ransom", "ransom_split")])),
        ("field_out",  "E14 outputs (table, figure, summary)",             lambda: (None if pilot else make_field_outputs.run())),
        ("figures",    "figures",                                           make_figures.run),
        ("tables",     "tables",                                            make_tables.run),
        ("numbers",    "manuscript numbers (numbers.tex/json)",             lambda: generate_numbers.run(out=num_out)),
        ("claims",     "claims report (results/claims_report.md)",          check_claims.run),
    ]


class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams:
            st.write(s); st.flush()
    def flush(self):
        for st in self.streams: st.flush()


def _archive():
    """Move previous outputs aside (nothing is deleted)."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = ARCHIVE / stamp
    moved = []
    for src in [C.METRICS, C.TABLES, C.FIGURES, STATE,
                C.DATA_PROC / "master.csv", C.DATA_PROC / "master_pilot.csv",
                C.RESULTS / "claims_report.md"]:
        if src.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest / src.name)); moved.append(src.name)
    for p in (C.METRICS, C.TABLES, C.FIGURES):
        p.mkdir(parents=True, exist_ok=True)
    print(f"archived previous outputs -> {dest}: {moved}" if moved else "nothing to archive")


def main(argv):
    pilot = "--pilot" in argv
    fresh = "--fresh" in argv or (pilot and "--resume" not in argv)
    only = argv[argv.index("--only") + 1] if "--only" in argv else None
    start = argv[argv.index("--from") + 1] if "--from" in argv else None

    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log = open(LOGS / f"run_{stamp}{'_pilot' if pilot else ''}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log); sys.stderr = _Tee(sys.__stderr__, log)
    print(f"run_all {' '.join(argv)}  |  surrogate={C.PREDICTOR_MODE}  management={C.MGMT_SAMPLING}  "
          f"seed={C.SEED}  pilot={pilot}")
    if fresh and not only:
        _archive()
    STATE.mkdir(parents=True, exist_ok=True)

    stages = _stages(pilot)
    names = [s[0] for s in stages]
    if only and only not in names:
        raise SystemExit(f"unknown stage {only}; choose from {names}")
    t_all = time.time()
    active = start is None
    for key, label, fn in stages:
        if start == key:
            active = True
        if only and key != only:
            continue
        if not only and not active:
            continue
        marker = STATE / f"{key}.done"
        if marker.exists() and not only and not fresh:
            print(f"[skip] {key}: already done ({marker.read_text().strip()})"); continue
        print(f"\n===== [{key}] {label} =====", flush=True)
        t0 = time.time()
        try:
            fn()
        except Exception:
            traceback.print_exc()
            print(f"\nSTAGE FAILED: {key}.  Fix the error and resume with:\n"
                  f"  python -m src.experiments.run_all --resume")
            raise SystemExit(1)
        took = time.time() - t0
        marker.write_text(f"{dt.datetime.now():%Y-%m-%d %H:%M} ({took/60:.1f} min)")
        print(f"[done] {key} in {took/60:.1f} min", flush=True)
    print(f"\nALL DONE in {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
