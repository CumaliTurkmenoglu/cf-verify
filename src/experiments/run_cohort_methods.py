"""
E13 -- Replication of the method comparison on the large cohort.

The main comparison (E2) uses 100 query instances, which every other experiment
of the study (seeds, margins, predictor robustness, cross-model verification)
shares. Proportions estimated from 100 instances are imprecise, so all eight
methods are run once more -- same surrogates, plausibility models, optimiser
settings and primary seed -- on the independent cohort of E12 (1000 instances
drawn by the same rule, disjoint from the main queries). The worker is the one
of E2 (run_cf._process_instance), so the two experiments differ only in the
instances.

Outputs: results/metrics/cf_cohort_records.csv (appended in batches; resumable).

  python -m src.experiments.run_cohort_methods
"""
from __future__ import annotations
import sys, time
import pandas as pd

from .. import config as C
from .. import predictor as P
from . import common as CM
from . import run_cf as RC
from .run_anchored import cohort, N_COHORT

BATCH = 96


def run(n=N_COHORT, out_name="cf_cohort_records.csv", n_jobs=-1):
    # Build the NSGA-III / MOEA/D reference directions once and let the workers
    # load them from disk (identical values; avoids ~0.8 GB per worker at a time).
    import os
    from ..counterfactual import nsga as N
    os.environ["CFV_REFDIR_CACHE"] = "1"
    N.ref_dirs(5, C.POP_SIZE)
    df = CM.master(False)
    q = cohort(df, n)
    models, plaus = CM.setup(df, q, n_jobs=4)
    seed = C.OPT_SEEDS[0]
    path = C.METRICS / out_name
    done = set(pd.read_csv(path).inst.unique()) if path.exists() else set()
    todo = q[~q.inst.isin(done)]
    print(f"E13 cohort method comparison: cohort={len(q)} (done {len(done)}, to do {len(todo)}); "
          f"methods={len(RC.METHODS)} seed={seed}", flush=True)
    from joblib import Parallel, delayed
    t0 = time.time()
    rows = list(todo.iterrows())
    for b0 in range(0, len(rows), BATCH):
        chunk = rows[b0:b0 + BATCH]
        res = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(RC._process_instance)(int(r.inst), r.to_dict(), P.FEATURES, models[int(r.year)],
                                          plaus[int(r.year)], C.POP_SIZE, C.N_GEN, seed)
            for _, r in chunk)
        part = pd.DataFrame([x for recs, _, _ in res for x in recs])
        part.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"  {min(b0 + BATCH, len(rows))}/{len(rows)} instances, {time.time()-t0:.0f}s", flush=True)
    out = pd.read_csv(path)
    print(f"E13 done in {time.time()-t0:.0f}s\n"
          + out.groupby("method")[["valid_model", "valid_sim", "d_n", "proximity"]].mean().round(3).to_string())
    return out


if __name__ == "__main__":
    from src.experiments import run_cohort_methods as _self
    a = sys.argv[1:]
    if "--n" in a:
        k = int(a[a.index("--n") + 1])
        _self.run(n=k, out_name=f"cf_cohort_check{k}.csv")
    else:
        _self.run()
