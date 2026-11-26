"""
E2/E4/E6 -- Counterfactual generation, model-side metrics, and process-model
verification for all methods and ablations.

For each low-yielding query instance we seek recourse to reach the
context-conditional 75th-percentile attainable yield (grounded in the
management samples simulated for that exact site-season). The surrogate that
guides the search never saw the query's season (PREDICTOR_MODE="loyo"). Each
recommended CF is re-simulated in WOFOST to obtain the REALISED yield gain.

run(seed=...) with a non-primary optimiser seed writes cf_records_seed<k>.csv
(stochastic-stability check, E10) instead of the main outputs.
"""
from __future__ import annotations
import time, json
import numpy as np, pandas as pd

from .. import config as C
from .. import predictor as P
from ..counterfactual import nsga as N, metrics as MET
from . import common as CM

# label -> (method, objective_set, use_plaus, role)
METHODS = {
    "CF-Verify-NSGA2": ("nsga2", "ours", True, "main"),
    "CF-Verify-NSGA3": ("nsga3", "ours", True, "main"),
    "CF-Verify-MOEAD": ("moead", "ours", True, "main"),
    "MOC":             ("nsga2", "moc", False, "baseline"),
    "Wachter":         ("wachter", "wachter", False, "baseline"),
    "Random":          ("random", "ours", False, "baseline"),
    "Ours-noPlaus":    ("nsga2", "ours", False, "ablation"),
    "Ours-noEnv":      ("nsga2", "ours_noenv", True, "ablation"),
}
HV_METHODS = {"CF-Verify-NSGA2", "CF-Verify-NSGA3", "CF-Verify-MOEAD",
              "Random", "Ours-noPlaus"}  # share the 5-objective space


def _norm_front(F, scale):
    return F / scale


def _process_instance(i, qrow, feat_names, model, plaus, pop, ngen, seed):
    """Worker: run all methods + verification for one query instance."""
    CM.silence_worker()
    model = P.single_thread(model)
    q = pd.Series(qrow)
    year = int(q.year)
    ctx_row = q[feat_names].values.astype(float)
    m0 = q[C.LEVER_NAMES].values.astype(float)
    pred = N.Predictor(model, feat_names, ctx_row)
    y0_pred = float(pred.predict(m0[None, :])[0])
    y0_sim = float(q.yield_kgha)
    y_target = float(q.y_target)
    recs = []; fronts = {}; sels = []
    for label, (method, oset, uplaus, role) in METHODS.items():
        # CPU time of this worker: unaffected by machine sleep and by contention
        # with the other parallel workers (wall-clock time is neither)
        t = time.process_time()
        try:
            res = N.generate(pred, m0, y_target, plaus, method=method,
                             objective_set=oset, use_plaus=uplaus,
                             pop=pop, ngen=ngen, seed=seed)
        except Exception as e:
            print(f"   [{label}] FAIL {str(e)[:100]}", flush=True); continue
        rt = time.process_time() - t
        cf = N.select_cf(pred, res, m0, y_target)
        d = MET.cf_descriptors(pred, m0, cf, y0_pred, y_target)
        sim_yield = CM.wofost(q.site, year, cf); sim_gain = sim_yield - y0_sim
        v, v_tol = CM.validity(sim_yield, y_target)
        recs.append(dict(
            inst=i, site=q.site, year=year, method=label, role=role, seed=seed,
            y0_pred=y0_pred, y0_sim=y0_sim, y_target=y_target,
            pred_gain=d["pred_gain"], sim_gain=sim_gain, pred_yield=d["pred_yield"],
            sim_yield=sim_yield, valid_model=d["valid_model"],
            valid_sim=v, valid_sim_tol=v_tol,
            verification_gap=d["pred_gain"] - sim_gain,
            sparsity=d["sparsity"], proximity=d["proximity"], cost=d["cost"],
            n_surplus=d["n_surplus"], d_sowing=d["d_sowing"], d_n=d["d_n"],
            d_irr=d["d_irr"], plaus_dist=float(plaus.distance(cf[None, :])[0]),
            plaus_viol=float(plaus.violation(cf[None, :])[0] > 0),
            diversity=MET.diversity(res.get("X")), runtime=rt))
        if label in HV_METHODS and res.get("F") is not None:
            fronts[label] = res["F"]
        sels.append(dict(inst=i, method=label, site=q.site, year=year,
                         sow=float(cf[0]), n=float(cf[1]), irr=float(cf[2]),
                         sim_yield=sim_yield))
    return recs, fronts, sels


def run(pilot=False, seed=None):
    seed = C.OPT_SEEDS[0] if seed is None else seed
    primary = seed == C.OPT_SEEDS[0]
    df = CM.master(pilot)
    nq = 12 if pilot else C.N_QUERY_INSTANCES
    pop = 24 if pilot else C.POP_SIZE
    ngen = 20 if pilot else C.N_GEN
    if primary:
        q = CM.select_queries(df, nq)
        q.to_csv(C.METRICS / "cf_queries.csv", index=False)
    q = CM.queries()
    models, plaus = CM.setup(df, q, n_jobs=1 if pilot else -1)
    print(f"Queries: {len(q)}  (pop={pop}, ngen={ngen}, methods={len(METHODS)}, seed={seed}, "
          f"surrogate={C.PREDICTOR_MODE})", flush=True)

    from joblib import Parallel, delayed
    t0 = time.time()
    results = Parallel(n_jobs=1 if pilot else -1, backend="loky", verbose=5)(
        delayed(_process_instance)(int(r.inst), r.to_dict(), P.FEATURES, models[int(r.year)],
                                   plaus[int(r.year)], pop, ngen, seed)
        for _, r in q.iterrows())

    records = []; fronts_store = {}; selcf_store = []
    for (_, r), (recs, fronts, sels) in zip(q.iterrows(), results):
        records.extend(recs); selcf_store.extend(sels)
        for lab, F in fronts.items():
            fronts_store[(int(r.inst), lab)] = F
    rec = pd.DataFrame(records)
    if not primary:
        k = C.OPT_SEEDS.index(seed) if seed in C.OPT_SEEDS else seed
        rec.to_csv(C.METRICS / f"cf_records_seed{k}.csv", index=False)
        print(f"seed {seed}: {len(rec)} records, {time.time()-t0:.0f}s")
        return rec
    rec.to_csv(C.METRICS / "cf_records.csv", index=False)
    pd.DataFrame(selcf_store).to_csv(C.METRICS / "cf_selected.csv", index=False)

    # ---- hypervolume per instance on shared 5-obj space (normalised) ----
    hv_rows = []
    insts = sorted({k[0] for k in fronts_store})
    for inst in insts:
        Fs = {lab: fronts_store[(inst, lab)] for lab in HV_METHODS
              if (inst, lab) in fronts_store}
        if not Fs:
            continue
        allF = np.vstack(list(Fs.values()))
        scale = allF.max(axis=0); scale[scale == 0] = 1.0
        for lab, F in Fs.items():
            hv = MET.hypervolume(_norm_front(F, scale), ref=np.ones(F.shape[1]) * 1.1)
            hv_rows.append(dict(inst=inst, method=lab, hypervolume=hv))
    pd.DataFrame(hv_rows).to_csv(C.METRICS / "cf_hypervolume.csv", index=False)

    # example fronts for a couple of instances (for the Pareto figure)
    ex = {}
    for inst in insts[:2]:
        for lab in HV_METHODS:
            if (inst, lab) in fronts_store:
                ex[f"{inst}|{lab}"] = fronts_store[(inst, lab)].tolist()
    json.dump(ex, open(C.METRICS / "cf_example_fronts.json", "w"))

    print(f"E2/E4/E6 done: {len(rec)} records, {time.time()-t0:.0f}s")
    return rec


def run_seeds(pilot=False):
    """E10: repeat the whole comparison with the other optimiser seeds."""
    for s in C.OPT_SEEDS[1:]:
        run(pilot=pilot, seed=s)


if __name__ == "__main__":
    import sys
    if "--seeds" in sys.argv:
        run_seeds(pilot="--pilot" in sys.argv)
    else:
        run(pilot="--pilot" in sys.argv)
