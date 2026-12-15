"""
Multi-objective counterfactual generators (pymoo) and baselines.

Methods
-------
 CF-Verify (ours): NSGA-II / NSGA-III / MOEA-D on 5 objectives
                   {yield_shortfall, sparsity, proximity, cost, n_surplus}
                   + plausibility as a HARD constraint (on-manifold recourse).
 MOC (Dandl 2020): NSGA-II on 4 objectives {yield_shortfall, sparsity,
                   proximity, plausibility-as-objective}, no econ/env terms.
 Wachter        : single-objective weighted sum (validity + proximity), CMA-ES,
                   model-only, bounds only  (naive recourse).
 Random         : random search, non-dominated filtering.

All methods edit ONLY the levers; context is frozen (actionability).
"""
from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors

from .. import config as C
from . import objectives as O

_LO = O._LO; _HI = O._HI; _RANGE = O._RANGE
_IDX = O._IDX


# ---------------------------------------------------------------------------
# Plausibility model: distance to the (context-conditional) management manifold
# ---------------------------------------------------------------------------
class Plausibility:
    def __init__(self, mgmt_train, k=10, tau_q=0.95):
        self.k = k
        self.Xn = (mgmt_train - _LO) / _RANGE
        self.nn = NearestNeighbors(n_neighbors=k).fit(self.Xn)
        d, _ = self.nn.kneighbors(self.Xn)
        self_d = d[:, 1:].mean(axis=1)          # exclude self
        self.tau = float(np.quantile(self_d, tau_q))

    def distance(self, M):
        Xn = (M - _LO) / _RANGE
        d, _ = self.nn.kneighbors(Xn)
        return d.mean(axis=1)

    def violation(self, M):                      # <=0 feasible
        return self.distance(M) - self.tau


# ---------------------------------------------------------------------------
# Predictor wrapper: builds full feature row = [context | levers]
# ---------------------------------------------------------------------------
class Predictor:
    def __init__(self, model, feature_names, context_row):
        self.model = model
        self.feature_names = list(feature_names)
        self.lever_pos = [self.feature_names.index(k) for k in C.LEVER_NAMES]
        self.base = np.asarray(context_row, float).copy()  # full row template

    def predict(self, M):
        M = np.atleast_2d(M)
        X = np.tile(self.base, (len(M), 1))
        Msnap = M.copy()
        Msnap[:, _IDX["sowing_doy"]] = np.round(Msnap[:, _IDX["sowing_doy"]])
        for j, pos in enumerate(self.lever_pos):
            X[:, pos] = Msnap[:, j]
        return self.model.predict(X)


# ---------------------------------------------------------------------------
# pymoo problem
# ---------------------------------------------------------------------------
def _make_problem(pred, m0, y_target, plaus, objective_set, plaus_mode):
    """plaus_mode in {'constraint','penalty','none'}."""
    from pymoo.core.problem import Problem

    class CFProblem(Problem):
        def __init__(self):
            n_constr = 1 if plaus_mode == "constraint" else 0
            n_obj = {"ours": 5, "moc": 4, "ours_noenv": 3}[objective_set]
            super().__init__(n_var=3, n_obj=n_obj, n_ieq_constr=n_constr,
                             xl=_LO.copy(), xu=_HI.copy())

        def _evaluate(self, X, out, *a, **kw):
            yp = pred.predict(X)
            if objective_set == "ours":
                F = O.all_objectives(X, m0, yp, y_target)
            elif objective_set == "ours_noenv":  # ablation: drop cost & N-surplus
                F = np.column_stack([
                    O.f_yield_shortfall(yp, y_target),
                    O.f_sparsity(X, m0),
                    O.f_proximity(X, m0),
                ])
            else:  # moc: validity, sparsity, proximity, plausibility(objective)
                F = np.column_stack([
                    O.f_yield_shortfall(yp, y_target),
                    O.f_sparsity(X, m0),
                    O.f_proximity(X, m0),
                    plaus.distance(X) if plaus is not None else np.zeros(len(X)),
                ])
            if plaus_mode == "penalty" and plaus is not None:
                pen = np.maximum(0.0, plaus.violation(X)) * 1e6
                F = F + pen[:, None]
            out["F"] = F
            if plaus_mode == "constraint" and plaus is not None:
                out["G"] = plaus.violation(X).reshape(-1, 1)
    return CFProblem()


_REF_CACHE = {}


def ref_dirs(n_obj, pop):
    """Riesz-energy reference directions for NSGA-III / MOEA/D (deterministic:
    fixed seed). Constructing them takes a few seconds and ~0.8 GB of transient
    memory, so large batch runs (the cohort, E13) set CFV_REFDIR_CACHE=1 to build
    them once and reuse them from disk; the directions are bit-identical either
    way (checked). The main comparison (E2) does not use the cache, so its
    reported CPU times include this set-up, as stated in the paper."""
    from pymoo.util.ref_dirs import get_reference_directions
    import os
    if os.environ.get("CFV_REFDIR_CACHE") != "1":
        return get_reference_directions("energy", n_obj, n_points=pop, seed=1)
    key = (n_obj, pop)
    if key not in _REF_CACHE:
        path = C.METRICS / "models" / f"refdirs_energy_{n_obj}_{pop}.npy"
        if path.exists():
            _REF_CACHE[key] = np.load(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            ref = get_reference_directions("energy", n_obj, n_points=pop, seed=1)
            np.save(path, ref)
            _REF_CACHE[key] = ref
    return _REF_CACHE[key]


def _algo(name, pop, n_obj):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.operators.sampling.lhs import LHS
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    if name == "nsga2":
        return NSGA2(pop_size=pop, sampling=LHS(),
                     crossover=SBX(prob=0.9, eta=15), mutation=PM(eta=20))
    ref = ref_dirs(n_obj, pop)
    if name == "nsga3":
        return NSGA3(ref_dirs=ref, pop_size=pop, sampling=LHS())
    if name == "moead":
        return MOEAD(ref, n_neighbors=min(15, pop), prob_neighbor_mating=0.7, sampling=LHS())
    raise ValueError(name)


def generate(pred, m0, y_target, plaus=None, method="nsga2",
             objective_set="ours", use_plaus=True, pop=None, ngen=None, seed=0):
    """Return dict(X, F, method) of the final non-dominated set."""
    from pymoo.optimize import minimize
    pop = pop or C.POP_SIZE
    ngen = ngen or C.N_GEN

    if method in ("nsga2", "nsga3", "moead"):
        if not use_plaus or plaus is None:
            pmode = "none"
        elif method == "moead":            # MOEA/D can't take hard constraints
            pmode = "penalty"
        else:
            pmode = "constraint"
        prob = _make_problem(pred, m0, y_target, plaus, objective_set, pmode)
        algo = _algo(method, pop, prob.n_obj)
        res = minimize(prob, algo, ("n_gen", ngen), seed=seed, verbose=False)
        X = np.atleast_2d(res.X) if res.X is not None else m0[None, :].copy()
        F = np.atleast_2d(res.F) if res.F is not None else None
        return dict(X=X, F=F, method=method, objective_set=objective_set,
                    use_plaus=use_plaus)

    if method == "wachter":
        return _wachter(pred, m0, y_target, seed, pop, ngen)
    if method == "random":
        return _random(pred, m0, y_target, seed, pop * ngen)
    raise ValueError(method)


def _wachter(pred, m0, y_target, seed, pop, ngen, lam=1.0):
    """Single-objective weighted sum via CMA-ES (model-only recourse)."""
    from pymoo.algorithms.soo.nonconvex.cmaes import CMAES
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class W(Problem):
        def __init__(self):
            super().__init__(n_var=3, n_obj=1, xl=_LO.copy(), xu=_HI.copy())
        def _evaluate(self, X, out, *a, **k):
            yp = pred.predict(X)
            val = O.f_yield_shortfall(yp, y_target)
            prox = O.f_proximity(X, m0)
            out["F"] = (val / 1000.0 + lam * prox).reshape(-1, 1)
    res = minimize(W(), CMAES(x0=m0.copy()), ("n_gen", ngen), seed=seed, verbose=False)
    X = np.atleast_2d(res.X)
    return dict(X=X, F=None, method="wachter", objective_set="wachter", use_plaus=False)


def _random(pred, m0, y_target, seed, n):
    rng = np.random.default_rng(seed)
    X = _LO + rng.random((n, 3)) * _RANGE
    yp = pred.predict(X)
    F = O.all_objectives(X, m0, yp, y_target)
    # keep non-dominated
    nd = _nondominated(F)
    return dict(X=X[nd], F=F[nd], method="random", objective_set="ours", use_plaus=False)


def _nondominated(F):
    """Indices of the non-dominated rows of F (every objective is minimised).

    Corrected on 2026-12-15: the earlier version removed the rows that DOMINATE
    row i instead of the rows that row i dominates, so Random search returned the
    most-dominated samples rather than its Pareto front."""
    n = len(F); keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]:
            continue
        # rows that row i dominates: nowhere better than i and somewhere worse
        dominated = np.all(F >= F[i], axis=1) & np.any(F > F[i], axis=1)
        keep[dominated] = False
    return np.where(keep)[0]


# ---------------------------------------------------------------------------
# Selection rule: pick ONE recommended CF from a returned set for verification
# ---------------------------------------------------------------------------
def select_cf(pred, res, m0, y_target):
    X = res["X"]
    if X is None or len(X) == 0:
        return m0.copy()
    yp = pred.predict(X)
    valid = yp >= y_target
    if valid.any():
        cand = np.where(valid)[0]
        prox = O.f_proximity(X[cand], m0)
        return X[cand][np.argmin(prox)]
    # none model-valid: choose smallest shortfall
    return X[np.argmin(O.f_yield_shortfall(yp, y_target))]
