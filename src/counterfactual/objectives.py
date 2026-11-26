"""
Objective and constraint functions for agronomic counterfactual generation.

A counterfactual edits ONLY the actionable management levers
(sowing_doy, n_total, irrig_total); the context c (weather summaries, soil,
latitude) is frozen. Objectives (all minimised):

  f1  yield shortfall : max(0, y_target - f(c, m'))              [validity]
  f2  sparsity        : #(levers changed beyond epsilon)          [L0]
  f3  proximity       : normalised Gower/L1 distance ||m'-m||     [L1]
  f4  input cost      : sum price_k * positive change in lever_k  [$]
  f5  N surplus       : max(0, N_applied - N_demand(y_pred))      [env]

Plausibility is handled as a constraint in nsga.py: the mean kNN distance to
the management observed in the surrogate's training seasons must stay below
its 95th training percentile.
"""
from __future__ import annotations
import numpy as np
from .. import config as C

LEVER_NAMES = C.LEVER_NAMES
_LO = np.array([C.LEVERS[k]["low"] for k in LEVER_NAMES], float)
_HI = np.array([C.LEVERS[k]["high"] for k in LEVER_NAMES], float)
_RANGE = _HI - _LO
_PRICE = np.array([C.LEVERS[k]["price"] for k in LEVER_NAMES], float)
_IDX = {k: i for i, k in enumerate(LEVER_NAMES)}
EPS_CHANGE = np.array([1.0, 2.0, 2.0])  # per-lever "meaningful change" threshold


def clip_bounds(M):
    return np.clip(M, _LO, _HI)


def f_yield_shortfall(y_pred, y_target):
    return np.maximum(0.0, y_target - y_pred)


def f_sparsity(M, m0):
    return (np.abs(M - m0) > EPS_CHANGE).sum(axis=1).astype(float)


def f_proximity(M, m0):
    # Gower-style: mean normalised absolute change across levers
    return (np.abs(M - m0) / _RANGE).mean(axis=1)


def f_cost(M, m0):
    dpos = np.maximum(M - m0, 0.0)
    return dpos @ _PRICE


def f_nsurplus(M, y_pred):
    n = M[:, _IDX["n_total"]]
    demand = C.N_UPTAKE_PER_TON * (y_pred / 1000.0)  # kg N/ha removed by grain
    return np.maximum(0.0, n - demand)


def all_objectives(M, m0, y_pred, y_target):
    """Return stacked objective matrix (n_samples x 5), all minimised."""
    return np.column_stack([
        f_yield_shortfall(y_pred, y_target),
        f_sparsity(M, m0),
        f_proximity(M, m0),
        f_cost(M, m0),
        f_nsurplus(M, y_pred),
    ])


OBJ_NAMES = ["yield_shortfall", "sparsity", "proximity", "cost", "n_surplus"]
